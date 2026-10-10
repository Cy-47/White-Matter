"""Full-test pass curves for Figure 7a, separate from Figure 7b scoring."""

from __future__ import annotations

import argparse
import json
import math
import signal
from pathlib import Path

import torch

from benchmarks._measurement import checkpoint_files, digest, source_files, write_json
from evals.execution import execution
from evals.pass_curve import evaluate_curve
from studies.protocol import (
    PAPER_SEQUENCE_LENGTH,
    PAPER_TEST_TARGETS,
    paper_test_loader,
    validate_final_checkpoint,
    validate_paper_cache,
)
from studies.schedules.matrix import arm_values, evaluation_horizon, recipe_path, validate_recipe
from training.compile import compile_evaluation
from training.precision import configure_precision
from training.recipes import load_recipe
from white_matter.compilation import add_compile_argument, execution_policy
from white_matter.models import register_models


def validate_checkpoint(config) -> tuple[int, str]:
    name = getattr(config, "recipe_name", None)
    if not isinstance(name, str) or not name.startswith("schedules_seed"):
        raise ValueError("checkpoint is not from the Figure 7a suite")
    suffix = name.removeprefix("schedules_seed")
    seed_text, separator, arm = suffix.partition("_")
    if not separator or not seed_text.isdecimal():
        raise ValueError("malformed Figure 7a checkpoint recipe name")
    seed = int(seed_text)
    arm_values(arm)
    recipe = load_recipe(recipe_path(seed, arm))
    validate_recipe(recipe, recipe_path(seed, arm))
    validate_final_checkpoint(config, recipe.model)
    return seed, arm


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure one Figure 7a held-out pass curve.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("native", "cyclic16", "tp"), required=True)
    parser.add_argument("--first-pass", type=int, default=1)
    parser.add_argument("--last-pass", type=int, help="default: paper ceiling for this arm and mode (32, 96, or 128)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--early-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--native-result", type=Path, help="TP target reference; default: eval_native.json beside output"
    )
    parser.add_argument(
        "--allow-source-order-cache",
        action="store_true",
        help="accept different test rows from the public source-order cache",
    )
    add_compile_argument(parser)
    args = parser.parse_args()
    with execution_policy(args.compile):
        _run(args, parser)


def _run(args, parser):
    if args.first_pass < 1 or (args.last_pass is not None and args.last_pass < args.first_pass):
        parser.error("pass range must be positive and increasing")
    if args.mode != "tp" and (args.last_pass or args.first_pass) > 32:
        parser.error("native and cyclic16 pass ranges must be inside 1..32")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.early_stop and args.first_pass != 1:
        parser.error("early stopping requires --first-pass 1; use --no-early-stop for a partial range")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    register_models()
    if args.allow_source_order_cache:
        cache_meta = validate_paper_cache(args.data_dir, allow_source_order=True)
    else:
        cache_meta = validate_paper_cache(args.data_dir)
    from evals.loading import load_complete_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configure_precision(device)
    model = load_complete_model(args.model, dtype=torch.float32).to(device).eval()
    seed, arm = validate_checkpoint(model.config)
    if args.last_pass is None:
        args.last_pass = evaluation_horizon(arm, args.mode)
    if args.first_pass > args.last_pass:
        parser.error("--first-pass exceeds the default observation ceiling; specify --last-pass")
    if args.compile:
        compile_evaluation(model, eager_pass_loop=True)
    loader = paper_test_loader(args.data_dir, batch_size=args.batch_size, device=device)
    target_ce = None
    native_path = args.native_result or args.output.with_name("eval_native.json")
    if args.mode == "tp" and args.early_stop:
        from studies.schedules.analyze import read_curve

        native = read_curve(native_path, seed, arm, "native")
        target_ce = min(math.log(ppl) for ppl in native.values())
    binding = {
        "checkpoint": checkpoint_files(args.model),
        "cache_metadata": digest(args.data_dir / "cache_meta.json"),
        "source": {name: digest(path) for name, path in source_files().items()},
        "mode": args.mode,
        "first_pass": args.first_pass,
        "last_pass": args.last_pass,
        "batch_size": args.batch_size,
        "compiled": args.compile,
        "early_stop": args.early_stop,
        "min_passes": model.config.num_passes,
        "target_ce": target_ce,
        "native_result": digest(native_path) if target_ce is not None else None,
    }
    if target_ce is not None:
        native_binding = json.loads(native_path.read_text()).get("binding", {})
        for key in ("checkpoint", "cache_metadata"):
            if key in native_binding and native_binding[key] != binding[key]:
                raise ValueError(f"native reference {key} differs from this evaluation")
    progress_path = args.output.with_suffix(".progress.json")
    state = None
    if progress_path.exists():
        progress = json.loads(progress_path.read_text())
        if progress["binding"] != binding:
            raise ValueError(f"checkpoint, data, settings, or source differs from {progress_path}")
        state = progress["state"]
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    def save_state(state):
        write_json(progress_path, {"binding": binding, "state": state})
        if interrupted:
            raise SystemExit(75)

    previous_handler = signal.signal(signal.SIGUSR1, request_stop)
    try:
        with execution(
            model,
            mode={"native": None, "cyclic16": "cyclic", "tp": "jacobi"}[args.mode],
            groups=16 if args.mode == "cyclic16" else None,
        ):
            rows, state, stop = evaluate_curve(
                model,
                loader,
                first_pass=args.first_pass,
                last_pass=args.last_pass,
                early_stop=args.early_stop,
                min_passes=model.config.num_passes,
                target_ce=target_ce,
                state=state,
                save_state=save_state,
            )
    finally:
        signal.signal(signal.SIGUSR1, previous_handler)
    if any(row["n_tok"] != PAPER_TEST_TARGETS for row in rows):
        raise RuntimeError(f"every endpoint must cover {PAPER_TEST_TARGETS} prediction targets")
    if (
        checkpoint_files(args.model) != binding["checkpoint"]
        or {name: digest(path) for name, path in source_files().items()} != binding["source"]
        or digest(args.data_dir / "cache_meta.json") != binding["cache_metadata"]
        or (target_ce is not None and digest(native_path) != binding["native_result"])
    ):
        raise RuntimeError("checkpoint, data metadata, or source changed during evaluation")
    for row in rows:
        print(json.dumps({"arm": arm, "mode": args.mode, **row}), flush=True)
    result = {
        "compiled": args.compile,
        "protocol": "figure7a_sequential_final",
        "seed": seed,
        "arm": arm,
        "checkpoint": str(args.model),
        "evaluation_mode": args.mode,
        "n_seq": len(loader.dataset),
        "n_tok": PAPER_TEST_TARGETS,
        "T": PAPER_SEQUENCE_LENGTH,
        "cache_build": cache_meta.get("build"),
        "binding": binding,
        "batch_size": args.batch_size,
        "effective_batch_size": state["batch_size"],
        "stopping": {
            "criterion": "within_1pct_native" if target_ce is not None else "plateau",
            "enabled": args.early_stop,
            "reached": stop is not None,
            "min_passes": model.config.num_passes,
            "reference_ce": target_ce,
            "ceiling": args.last_pass,
        },
        "rows": rows,
    }
    write_json(args.output, result)


if __name__ == "__main__":
    main()
