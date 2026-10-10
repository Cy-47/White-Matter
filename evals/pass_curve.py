"""Incremental full-dataset pass curves with resumable convergence checks."""

import math

import torch
from torch.utils.data import DataLoader, Subset

from evals.execution import loss_sum
from white_matter.models.decoder_utils import prepare_decoder_inputs
from white_matter.modules.documents import document_ids_from_eos
from white_matter.modules.precision import model_autocast_context


def stopping_pass(rows, *, target_ce=None, min_passes=1):
    """Find the first 1% target crossing or three changes below 0.1% PPL."""
    for index, row in enumerate(rows):
        if target_ce is not None:
            if row["lm_ce"] <= target_ce + math.log1p(0.01):
                return row["n_passes"]
        elif index >= 3 and row["n_passes"] >= min_passes:
            recent = rows[index - 3 : index + 1]
            if all(
                math.log1p(-0.001) < right["lm_ce"] - left["lm_ce"] < math.log1p(0.001)
                for left, right in zip(recent, recent[1:], strict=False)
            ):
                return row["n_passes"]
    return None


@torch.inference_mode()
def batch_curve(model, ids, passes, *, loss_backend="cce"):
    """Score selected endpoints while sharing canonical inference prefixes."""
    passes = tuple(sorted(set(passes)))
    if not passes or any(type(p) is not int or p < 1 for p in passes):
        raise ValueError("positive observation passes required")
    config = model.config
    if config.model_type != "white_matter" or config.num_pre_layers or config.num_post_layers:
        raise ValueError("pass curves require a pure WhiteMatter feedback decoder")
    if config.execution_mode not in {"cyclic", "jacobi"}:
        raise ValueError("pass curves require cyclic or Jacobi execution")
    model.eval()
    totals = {}

    @torch.compiler.disable(recursive=False)
    def observe(p, hidden):
        if p in passes:
            hidden = model.model.norm(hidden.to(model.model.norm.weight.dtype))
            value = loss_sum(hidden, ids, model.lm_head.weight, backend=loss_backend)
            if not math.isfinite(value):
                raise RuntimeError(f"nonfinite loss at pass {p}")
            totals[p] = value

    documents = None
    if config.document_separator_token_id is not None:
        documents = document_ids_from_eos(ids, config.document_separator_token_id)
    with model_autocast_context(ids.device):
        x, _, documents = prepare_decoder_inputs(model.model.embed_tokens(ids), config, document_ids=documents)
        block = model.model.decoder.block
        options = {"num_passes": passes[-1], "num_gradient_passes": 0, "document_ids": documents, "on_pass": observe}
        if config.execution_mode == "jacobi":
            block.forward_jacobi(x, **options)
        else:
            block(x, cyclic_groups=config.cyclic_groups, observe_passes=passes, **options)
    return totals


def evaluate_curve(
    model,
    loader,
    *,
    first_pass=1,
    last_pass=32,
    early_stop=True,
    min_passes=1,
    target_ce=None,
    state=None,
    save_state=None,
):
    """Verify stopping on every dataset row; save progress after each batch.

    Pass counts grow until the full-dataset condition holds or the ceiling is
    reached. Extensions score only new endpoints. A caller must bind resume
    state to its checkpoint, dataset, execution settings, and source identity.
    """
    if not 1 <= first_pass <= last_pass or min_passes < 1:
        raise ValueError("positive pass range and minimum required")
    if target_ce is not None and not math.isfinite(target_ce):
        raise ValueError("target CE must be finite")
    if loader.batch_size is None or loader.batch_size < 1 or not len(loader.dataset):
        raise ValueError("nonempty dataset and positive batch size required")
    if loader.drop_last or not isinstance(loader.sampler, torch.utils.data.SequentialSampler):
        raise ValueError("pass curves require sequential sampling of every row")
    if state is None:
        initial = max(first_pass, min_passes if target_ce is not None else min_passes + 3, 4)
        state = {
            "horizon": min(last_pass, initial) if early_stop else last_pass,
            "batch_size": loader.batch_size,
            "loss_sums": [0.0] * last_pass,
            "sequences": [0] * last_pass,
            "targets": [0] * last_pass,
        }
    size = len(loader.dataset)
    if (
        not first_pass <= state["horizon"] <= last_pass
        or state["batch_size"] != loader.batch_size
        or any(len(state[key]) != last_pass for key in ("loss_sums", "sequences", "targets"))
        or any(type(n) is not int or not 0 <= n <= size for n in state["sequences"])
        or any(not math.isfinite(n) for n in state["loss_sums"])
    ):
        raise ValueError("invalid pass-curve resume state")
    device = next(model.parameters()).device
    while True:
        horizon = state["horizon"]
        pending = [p for p in range(first_pass, horizon + 1) if state["sequences"][p - 1] < size]
        if pending:
            cursors = {state["sequences"][p - 1] for p in pending}
            if len(cursors) != 1:
                raise ValueError("unfinished endpoints must share a resume cursor")
            cursor = cursors.pop()
            remaining = DataLoader(
                Subset(loader.dataset, range(cursor, size)),
                batch_size=state["batch_size"],
                shuffle=False,
                num_workers=loader.num_workers,
                pin_memory=loader.pin_memory,
                collate_fn=loader.collate_fn,
            )
            for batch in remaining:
                ids = batch["input_ids"].to(device)
                totals = batch_curve(model, ids, pending)
                targets = ids.shape[0] * (ids.shape[1] - 1)
                for p in pending:
                    state["loss_sums"][p - 1] += totals[p]
                    state["sequences"][p - 1] += ids.shape[0]
                    state["targets"][p - 1] += targets
                if save_state is not None:
                    save_state(state)
        rows = []
        for p in range(first_pass, horizon + 1):
            targets = state["targets"][p - 1]
            if targets < 1:
                raise ValueError("evaluation contains no prediction targets")
            ce = state["loss_sums"][p - 1] / targets
            rows.append({"n_passes": p, "lm_ce": ce, "perplexity": math.exp(ce), "n_tok": targets})
        stop = stopping_pass(rows, target_ce=target_ce, min_passes=min_passes) if early_stop else None
        if stop is not None or horizon == last_pass:
            return rows if stop is None else [row for row in rows if row["n_passes"] <= stop], state, stop
        state["horizon"] = min(last_pass, horizon + max(3, math.ceil(horizon / 4)))
        if save_state is not None:
            save_state(state)


def main():
    """Score explicit pass budgets with the shared, resumable curve evaluator."""
    import argparse
    import hashlib
    import json
    from pathlib import Path

    from torch.utils.data import DataLoader

    from benchmarks._measurement import checkpoint_files, digest, source_files, write_json
    from evals.loading import load_complete_model
    from training.compile import compile_evaluation
    from training.data import TokenCacheDataset, load_cache_metadata
    from white_matter.compilation import add_compile_argument, execution_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--first-pass", type=int, default=1)
    parser.add_argument("--last-pass", type=int, default=4)
    parser.add_argument("--cyclic-groups", type=int)
    add_compile_argument(parser)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.first_pass <= args.last_pass:
        parser.error("positive batch size and ordered positive pass range required")
    if args.cyclic_groups is not None and args.cyclic_groups < 1:
        parser.error("--cyclic-groups must be positive")
    with execution_policy(args.compile):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_complete_model(args.model, dtype=torch.float32).to(device).eval()
        training_config = model.config.to_dict()
        if args.cyclic_groups is not None:
            model.config.execution_mode = "cyclic"
            model.config.cyclic_groups = args.cyclic_groups
        binding = {
            "checkpoint": checkpoint_files(args.model),
            "data_metadata_sha256": digest(args.data_dir / "cache_meta.json"),
            "source_sha256": hashlib.sha256(
                json.dumps({k: digest(v) for k, v in source_files().items()}, sort_keys=True).encode()
            ).hexdigest(),
            "config": model.config.to_dict(),
            "batch_size": args.batch_size,
            "first_pass": args.first_pass,
            "last_pass": args.last_pass,
            "compiled": args.compile,
            "loss_backend": "cce",
        }
        # Saved JSON converts integer config keys to strings.
        binding = json.loads(json.dumps(binding))
        if args.output.exists():
            result = json.loads(args.output.read_text())
            if result.get("binding") != binding:
                raise ValueError("completed pass curve differs from current checkpoint/data/source/settings")
            print(f"Already complete: {args.output}")
            return
        progress = args.output.with_suffix(".progress.json")
        state = None
        if progress.exists():
            saved = json.loads(progress.read_text())
            if saved.get("binding") != binding:
                raise ValueError("pass-curve resume differs from current checkpoint/data/source/settings")
            state = saved["state"]
        if args.compile:
            compile_evaluation(model, eager_pass_loop=True)
        splits = load_cache_metadata(args.data_dir)["splits"]
        dataset = TokenCacheDataset(
            args.data_dir,
            split="test",
            sequence_length=int(getattr(model.config, "training_sequence_length", 2048)),
            n_train=int(splits["n_train"]),
            n_val=int(splits["n_val"]),
            n_test=int(splits["n_test"]),
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=device.type == "cuda"
        )

        def save_state(value):
            write_json(progress, {"binding": binding, "state": value})

        rows, final_state, _ = evaluate_curve(
            model,
            loader,
            first_pass=args.first_pass,
            last_pass=args.last_pass,
            early_stop=False,
            state=state,
            save_state=save_state,
        )
        write_json(
            args.output,
            {
                "protocol": "heldout_pass_curve",
                "binding": binding,
                "training_model_config": training_config,
                "model_config": model.config.to_dict(),
                "batch_size": args.batch_size,
                "effective_batch_size": final_state["batch_size"],
                "sequences": len(dataset),
                "rows": rows,
            },
        )
        print(f"Completed: {args.output}")


if __name__ == "__main__":
    main()
