"""Aggregate the Figure 7a pass curves across the two training seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from evals.pass_curve import stopping_pass
from studies.protocol import PAPER_TEST_TARGETS
from studies.schedules.matrix import GRAD, MODES, NO_GRAD, SEEDS, arm_values, evaluation_horizon


def read_curve(path: Path, seed: int, arm: str, mode: str) -> dict[int, float]:
    result = json.loads(path.read_text())
    if (
        result.get("protocol") != "figure7a_sequential_final"
        or result.get("seed") != seed
        or result.get("arm") != arm
        or result.get("evaluation_mode") != mode
        or result.get("n_tok") != PAPER_TEST_TARGETS
    ):
        raise ValueError(f"invalid Figure 7a result: {path}")
    curve = {int(row["n_passes"]): float(row["perplexity"]) for row in result["rows"]}
    count = len(result["rows"])
    minimum = evaluation_horizon(arm, mode)
    stopping = result.get("stopping", {})
    adaptive = stopping.get("enabled") is True
    if (
        count == 0
        or set(curve) != set(range(1, count + 1))
        or (not adaptive and (count < minimum or (mode != "tp" and count != 32)))
    ):
        raise ValueError(
            f"Figure 7a {mode} curve requires consecutive passes from 1 through {minimum}"
            f"{' or beyond' if mode == 'tp' else ''}: {path}"
        )
    if any(not math.isfinite(value) or value <= 0 for value in curve.values()):
        raise ValueError(f"invalid perplexity in {path}")
    if adaptive:
        no_grad, grad, _ = arm_values(arm)
        target = stopping.get("reference_ce")
        if (
            stopping.get("criterion") != ("within_1pct_native" if mode == "tp" else "plateau")
            or stopping.get("min_passes") != no_grad + grad
            or type(stopping.get("ceiling")) is not int
            or count > stopping["ceiling"]
            or (mode == "tp" and (target is None or not math.isfinite(target)))
            or (mode != "tp" and target is not None)
        ):
            raise ValueError(f"invalid stopping settings: {path}")
        rows = [{"n_passes": p, "lm_ce": math.log(ppl)} for p, ppl in sorted(curve.items())]
        stop = stopping_pass(rows, target_ce=target, min_passes=no_grad + grad)
        if (
            stopping.get("reached") != (stop is not None)
            or (stop is not None and stop != count)
            or (stop is None and count != stopping["ceiling"])
        ):
            raise ValueError(f"curve does not satisfy its stopping condition: {path}")
    return curve


def curve_metrics(native, cyclic16, tp) -> dict:
    """Derive metrics after any seed averaging, with earliest-pass tie breaking."""
    best_pass = min(sorted(native), key=native.get)
    best = native[best_pass]
    crossing = next((n for n in sorted(tp) if tp[n] <= best * 1.01), None)
    return {
        "native_best_perplexity": best,
        "native_best_pass": best_pass,
        "cyclic16_pass32_perplexity": cyclic16.get(32),
        "cyclic16_final_perplexity": cyclic16[max(cyclic16)],
        "cyclic16_final_pass": max(cyclic16),
        "jacobi_passes_within_1pct": crossing,
        "jacobi_passes_within_1pct_censored": crossing is None,
        "jacobi_max_evaluated_pass": max(tp),
    }


def collect(root: Path) -> tuple[list[dict], list[dict]]:
    per_seed, averaged = [], []
    for no_grad in NO_GRAD:
        for grad in GRAD:
            for mode in MODES:
                arm = f"ng{no_grad}_g{grad}_{mode}"
                identity = {"arm": arm, "no_gradient_passes": no_grad, "gradient_passes": grad, "schedule": mode}
                curves = []
                for seed in SEEDS:
                    directory = root / f"seed{seed}" / arm
                    native = read_curve(directory / "eval_native.json", seed, arm, "native")
                    cyclic16 = (
                        native
                        if mode == "c16"
                        else read_curve(
                            directory / "eval_cyclic16.json",
                            seed,
                            arm,
                            "cyclic16",
                        )
                    )
                    tp_path = directory / "eval_tp.json"
                    tp = native if mode == "tp" and not tp_path.exists() else read_curve(tp_path, seed, arm, "tp")
                    curves.append((native, cyclic16, tp))
                    per_seed.append(dict(seed=seed, **identity, **curve_metrics(native, cyclic16, tp)))
                adaptive = any(
                    json.loads(path.read_text()).get("stopping", {}).get("enabled") is True
                    for seed in SEEDS
                    for path in (root / f"seed{seed}" / arm).glob("eval_*.json")
                    if ".progress." not in path.name
                )
                if not adaptive and any(set(curve[2]) != set(curves[0][2]) for curve in curves[1:]):
                    raise ValueError(f"Figure 7a Jacobi pass horizons differ across seeds: {arm}")
                means = [
                    {
                        p: sum(curve[index][p] for curve in curves) / len(curves)
                        for p in sorted(set.intersection(*(set(curve[index]) for curve in curves)))
                    }
                    for index in range(3)
                ]
                averaged.append(dict(**identity, **curve_metrics(*means)))
    return per_seed, averaged


def _write_csv(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Figure 7a held-out pass curves.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--per-seed-output", type=Path, required=True)
    parser.add_argument("--averaged-output", type=Path, required=True)
    args = parser.parse_args()
    rows, averaged = collect(args.results_dir)
    _write_csv(args.per_seed_output, rows)
    _write_csv(args.averaged_output, averaged)


if __name__ == "__main__":
    main()
