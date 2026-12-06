"""Validate time-based checkpoint options and explicit step overrides."""

import pytest

from training.train import parse_args


@pytest.mark.parametrize(
    ("options", "steps", "seconds"),
    [
        ([], 0, 2700),
        (["--save-every", "100"], 100, 0),
        (["--save-every", "0"], 0, 0),
        (["--save-every-seconds", "1800"], 0, 1800),
    ],
)
def test_checkpoint_cadence_options(options, steps, seconds):
    args = parse_args(["--recipe", "recipe.yaml", "--data-dir", "data", "--output-dir", "output", *options])
    assert (args.save_every, args.save_every_seconds) == (steps, seconds)


@pytest.mark.parametrize("value", ["-1", "nan", "inf"])
def test_checkpoint_interval_rejects_invalid_seconds(value):
    with pytest.raises(SystemExit):
        parse_args(
            ["--recipe", "recipe.yaml", "--data-dir", "data", "--output-dir", "output", "--save-every-seconds", value]
        )
