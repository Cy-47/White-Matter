"""Full-dataset stopping, endpoint reuse, and interrupted curve recovery."""

import copy
import math

import pytest
import torch
from torch.utils.data import DataLoader

from evals.pass_curve import evaluate_curve, stopping_pass


def _rows(perplexities):
    return [{"n_passes": p, "lm_ce": math.log(value)} for p, value in enumerate(perplexities, 1)]


def test_stopping_uses_relative_ppl_changes_and_training_minimum():
    rows = _rows([20, 10, 10.005, 10.01, 10.005, 10.005, 10.005])
    assert stopping_pass(rows) == 5
    assert stopping_pass(rows, min_passes=7) == 7
    assert stopping_pass(_rows([10, 10.02, 10, 10.02])) is None
    assert stopping_pass(_rows([10, 10.005, 10.01, 10.015])) == 4
    assert stopping_pass(_rows([11, 10.11, 10.09]), target_ce=math.log(10)) == 3


def test_full_dataset_extensions_and_interruption_reuse_endpoints(monkeypatch):
    from evals import pass_curve

    model = torch.nn.Linear(1, 1)
    dataset = [{"input_ids": torch.tensor([p, p + 1, p + 2])} for p in range(9)]
    loader = DataLoader(dataset, batch_size=4)
    observed = []

    def score_batch(model, ids, passes):
        observed.append((tuple(ids[:, 0].tolist()), tuple(passes)))
        return {p: (1 + 1 / min(p, 5)) * len(ids) * 2 for p in passes}

    monkeypatch.setattr(pass_curve, "batch_curve", score_batch)
    saved = None

    def interrupt(state):
        nonlocal saved
        saved = copy.deepcopy(state)
        raise InterruptedError

    with pytest.raises(InterruptedError):
        evaluate_curve(model, loader, last_pass=12, save_state=interrupt)
    rows, state, stop = evaluate_curve(model, loader, last_pass=12, state=saved)
    assert stop == 8
    assert all(row["n_tok"] == 18 for row in rows)
    assert rows[-1]["lm_ce"] == pytest.approx(1.2)
    # Every sequence is scored once per endpoint, including the saved batch.
    pairs = [(sequence, p) for sequences, passes in observed for sequence in sequences for p in passes]
    assert len(pairs) == len(set(pairs))
    assert state["sequences"][: state["horizon"]] == [9] * state["horizon"]


def test_oom_preserves_batch_size_and_completed_progress(monkeypatch):
    from evals import pass_curve

    model = torch.nn.Linear(1, 1)
    loader = DataLoader([{"input_ids": torch.tensor([p, 1, 2])} for p in range(10)], batch_size=4)
    failed = False

    def score_batch(model, ids, passes):
        nonlocal failed
        if ids[0, 0] == 4 and not failed:
            failed = True
            raise torch.cuda.OutOfMemoryError
        return {p: len(ids) * 2.0 for p in passes}

    monkeypatch.setattr(pass_curve, "batch_curve", score_batch)
    saved = {}

    def save_state(state):
        import copy

        saved.update(copy.deepcopy(state))

    with pytest.raises(torch.cuda.OutOfMemoryError):
        evaluate_curve(model, loader, last_pass=6, save_state=save_state)
    assert saved["batch_size"] == 4
    assert saved["sequences"][:4] == [4] * 4
    rows, state, stop = evaluate_curve(model, loader, last_pass=6, state=saved)
    assert stop == 4
    assert state["batch_size"] == 4
    assert all(row["n_tok"] == 20 and row["lm_ce"] == 1 for row in rows)
    state["batch_size"] = 2
    with pytest.raises(ValueError, match="resume state"):
        evaluate_curve(model, loader, last_pass=6, state=state)


def test_target_ce_uses_complete_dataset_and_reports_ceiling(monkeypatch):
    from evals import pass_curve

    model = torch.nn.Linear(1, 1)
    loader = DataLoader([{"input_ids": torch.tensor([0, 1])}], batch_size=128)
    monkeypatch.setattr(pass_curve, "batch_curve", lambda model, ids, passes: dict.fromkeys(passes, 2.0))
    rows, state, stop = evaluate_curve(model, loader, last_pass=9, target_ce=1)
    assert stop is None
    assert len(rows) == state["horizon"] == 9
    with pytest.raises(ValueError, match="sequential"):
        evaluate_curve(model, DataLoader(loader.dataset, batch_size=1, shuffle=True))


def test_curve_observer_matches_fixed_scores_on_packed_cpu_inputs():
    from transformers import AutoModelForCausalLM

    from evals.execution import evaluate, execution
    from evals.pass_curve import batch_curve
    from white_matter.models.white_matter.configuration_white_matter import WhiteMatterConfig

    config = WhiteMatterConfig(
        vocab_size=101,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        eos_token_id=100,
        document_separator_token_id=100,
        num_kv_channels=2,
        num_passes=2,
        cyclic_groups=2,
        router_layer_stride=1,
        router_prior="shifted_identity:0.25",
    )
    model = AutoModelForCausalLM.from_config(config).eval()
    ids = torch.tensor([[1, 2, 100, 3, 4], [5, 100, 6, 7, 8]])
    loader = DataLoader([{"input_ids": row} for row in ids], batch_size=2)
    for mode in ("cyclic", "jacobi"):
        with execution(model, mode=mode):
            actual = batch_curve(model, ids, [1, 2, 3], loss_backend="torch")
            for p in actual:
                expected, count = evaluate(model, loader, num_passes=p)
                assert count == 8
                assert actual[p] == pytest.approx(expected, abs=1e-5)


def test_adaptive_aggregation_uses_common_observed_passes(tmp_path, monkeypatch):
    import json

    from studies.protocol import PAPER_TEST_TARGETS
    from studies.schedules import analyze

    monkeypatch.setattr(analyze, "NO_GRAD", (1,))
    monkeypatch.setattr(analyze, "GRAD", (2,))
    monkeypatch.setattr(analyze, "MODES", ("c4",))
    arm = "ng1_g2_c4"
    for seed in (1337, 1338):
        curves = {
            "native": [12, 11, 10, 10.005, 10.01, 10.005]
            if seed == 1337
            else [12, 11, 10.02, 10, 10.005, 10.01, 10.005],
            "cyclic16": [10] * 4,
            "tp": [11, 11, 10] if seed == 1337 else [11] * 5 + [10],
        }
        directory = tmp_path / f"seed{seed}" / arm
        directory.mkdir(parents=True)
        for mode, perplexities in curves.items():
            result = {
                "protocol": "figure7a_sequential_final",
                "seed": seed,
                "arm": arm,
                "evaluation_mode": mode,
                "n_tok": PAPER_TEST_TARGETS,
                "rows": [{**row, "perplexity": math.exp(row["lm_ce"])} for row in _rows(perplexities)],
                "stopping": {
                    "enabled": True,
                    "reached": True,
                    "min_passes": 3,
                    "ceiling": 32,
                    "criterion": "within_1pct_native" if mode == "tp" else "plateau",
                    "reference_ce": math.log(10) if mode == "tp" else None,
                },
            }
            (directory / f"eval_{mode}.json").write_text(json.dumps(result))
    per_seed, mean = analyze.collect(tmp_path)
    assert [row["jacobi_passes_within_1pct"] for row in per_seed] == [3, 6]
    assert mean[0]["jacobi_max_evaluated_pass"] == 3
    assert mean[0]["jacobi_passes_within_1pct_censored"] is True
    assert mean[0]["cyclic16_pass32_perplexity"] is None
    assert mean[0]["cyclic16_final_pass"] == 4
    path = tmp_path / "seed1337" / arm / "eval_native.json"
    result = json.loads(path.read_text())
    result["stopping"]["reached"] = False
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="stopping condition"):
        analyze.collect(tmp_path)
