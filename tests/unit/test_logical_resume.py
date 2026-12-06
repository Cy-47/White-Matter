"""Logical migration deterministically restores RNGs across physical world sizes."""

import random

import numpy as np
import pytest
import torch

from training.checkpoint import (
    RANKED_RNG_STATE_FORMAT,
    capture_local_rng_state,
    load_training_checkpoint,
    restore_rng_states,
    save_training_checkpoint,
)


@pytest.fixture
def cpu_rngs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    numpy_state, python_state = np.random.get_state(), random.getstate()  # noqa: NPY002 - preserve global RNG.
    with torch.random.fork_rng(devices=[]):
        yield
    np.random.set_state(numpy_state)  # noqa: NPY002 - restore global RNG.
    random.setstate(python_state)


@pytest.mark.usefixtures("cpu_rngs")
@pytest.mark.parametrize(("saved_world", "current_world"), [(4, 8), (8, 4)])
def test_checkpoint_resume_across_physical_worlds(tmp_path, saved_world, current_world):
    rng = np.random.default_rng(31)
    ranked = []
    for rank in range(saved_world):
        random.seed(rank)
        np.random.seed(rank)  # noqa: NPY002 - exercise global RNG restoration.
        torch.manual_seed(rank)
        ranked.append(capture_local_rng_state(np.random.default_rng(rank)))
    path = tmp_path / "ckpt_full.pt"
    save_training_checkpoint(
        path,
        step=3,
        model=torch.nn.Linear(1, 1),
        opt_state={},
        rng=rng,
        n_skipped=0,
        rolling={},
        cfg_name="test",
        seed=31,
        rng_states_by_rank=ranked,
    )
    checkpoint = load_training_checkpoint(path)
    for rank in range(current_world):
        expected_rank = rank % saved_world
        restore_rng_states(checkpoint, rng, rank=rank, world_size=current_world, allow_world_size_change=True)
        actual = (rng.random(), np.random.random(), random.random(), torch.rand(3))  # noqa: NPY002 - test global RNG.
        restore_rng_states(checkpoint, rng, rank=expected_rank, world_size=saved_world)
        expected = (rng.random(), np.random.random(), random.random(), torch.rand(3))  # noqa: NPY002 - test global RNG.
        assert actual[:3] == expected[:3]
        torch.testing.assert_close(actual[3], expected[3], rtol=0, atol=0)


@pytest.mark.usefixtures("cpu_rngs")
def test_rng_topology_change_requires_explicit_opt_in():
    state = capture_local_rng_state(np.random.default_rng(31))
    checkpoint = {"rng_state_format": RANKED_RNG_STATE_FORMAT, "rng_states_by_rank": [state]}
    with pytest.raises(ValueError, match="does not match"):
        restore_rng_states(checkpoint, np.random.default_rng(), world_size=2)
    checkpoint["rng_states_by_rank"] = []
    with pytest.raises(ValueError, match="non-empty"):
        restore_rng_states(checkpoint, np.random.default_rng(), world_size=2, allow_world_size_change=True)
