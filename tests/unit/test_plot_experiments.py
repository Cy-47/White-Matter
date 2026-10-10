"""The documented plotting script works without checkout imports on PYTHONPATH."""

import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("adaptive", [False, True])
def test_schedule_plot_runs_as_standalone_script(tmp_path, adaptive):
    pytest.importorskip("matplotlib")
    source, output = tmp_path / "schedules.csv", tmp_path / "schedules.svg"
    with source.open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "no_gradient_passes",
                "gradient_passes",
                "schedule",
                "native_best_perplexity",
                "cyclic16_pass32_perplexity",
                "jacobi_passes_within_1pct",
                "jacobi_max_evaluated_pass",
                "cyclic16_final_perplexity",
                "cyclic16_final_pass",
            ]
        )
        for no_grad in (0, 1, 2, 4):
            for grad in (1, 2):
                for mode in ("tp", "c4", "c8", "c16"):
                    crossing = {"tp": 8, "c4": 36, "c8": 105, "c16": ""}[mode]
                    writer.writerow(
                        [
                            no_grad,
                            grad,
                            mode,
                            12,
                            "" if adaptive else 11,
                            crossing,
                            128 if mode == "c8" else 96,
                            11 if adaptive else "",
                            7 if adaptive else "",
                        ]
                    )
    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["MPLCONFIGDIR"] = str(tmp_path / "matplotlib")
    script = Path(__file__).resolve().parents[2] / "scripts" / "plot_experiments.py"
    subprocess.run(
        [sys.executable, str(script), "schedules", "--input", str(source), "--output", str(output)],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    svg = output.read_text()
    assert "ng=0, grad=1" in svg
    assert "ng=0, grad=2" in svg
    assert "&gt;96" in svg
    assert "105" in svg
    assert "36" in svg
    if adaptive:
        assert "cyclic16 final perplexity" in svg
        assert "p7" in svg
        assert "96.00" not in svg
