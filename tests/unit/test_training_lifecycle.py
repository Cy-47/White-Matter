"""Interrupted and skipped updates preserve checkpoint and process status."""

import importlib
import signal
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModelForCausalLM

from training import engine, train
from training.recipes import load_recipe
from white_matter.compilation import execution_policy

ENTRYPOINTS = ["training.train", "studies.rank.train", "studies.schedules.train", "studies.train_new"]
ENTRYPOINTS += [
    f"studies.{study}.train"
    for study in ("vanilla_batch_scaling", "vanilla_layer_scaling")
    if Path("studies", study, "train.py").exists()
]


@pytest.mark.parametrize("module_name", ENTRYPOINTS)
@pytest.mark.parametrize("status", [0, 75])
def test_cli_preserves_exit_status(monkeypatch, status, module_name):
    from training import recipes

    entrypoint = importlib.import_module(module_name)
    recipe = object()
    stem = "layers24" if "layer_scaling" in module_name else "batch12"
    args = SimpleNamespace(recipe=Path(stem + ".yaml"), data_dir=Path("cache"))
    monkeypatch.setattr(train, "parse_args", lambda: args)
    if hasattr(entrypoint, "parse_args"):
        monkeypatch.setattr(entrypoint, "parse_args", lambda: args)
    monkeypatch.setattr(train, "load_recipe", lambda path: recipe)
    monkeypatch.setattr(recipes, "load_recipe", lambda path: recipe)
    for name in ("validate_recipe", "validate_paper_cache", "validate_cache"):
        if hasattr(entrypoint, name):
            monkeypatch.setattr(entrypoint, name, lambda *args: None)
    if hasattr(entrypoint, "load_analysis_recipe"):
        monkeypatch.setattr(entrypoint, "load_analysis_recipe", lambda path: recipe)
    if hasattr(entrypoint, "matched_recipe"):
        monkeypatch.setattr(entrypoint, "matched_recipe", lambda value: (args.recipe, recipe))
    if module_name == "studies.rank.train":
        from studies.rank import depth_causal

        monkeypatch.setattr(depth_causal, "register_model", lambda: None)
    trainer = Mock(return_value=status)
    monkeypatch.setattr(engine, "train", trainer)
    with pytest.raises(SystemExit) as stopped:
        entrypoint.main()
    assert stopped.value.code == status
    trainer.assert_called_once_with(recipe, args)


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("cadence", ["steps", "seconds"])
def test_skipped_update_still_saves_and_honors_stop(tmp_path, monkeypatch, stop, cadence):
    from training import data, precision

    base = load_recipe("recipes/paper/vanilla_16l.yaml")
    recipe = replace(base, steps=3, global_batch_size=1, data=replace(base.data, sequence_length=8))
    model = Mock()
    model.to.return_value = model
    model.config = recipe.model
    optimizer = Mock(param_groups=[])
    optimizers = SimpleNamespace(adamw=optimizer, muon=None)
    handlers = {}
    checkpoints = []
    monkeypatch.setattr(AutoModelForCausalLM, "from_config", lambda config: model)
    monkeypatch.setattr(engine, "setup_distributed", lambda: (0, 1, 0, "cpu", True))
    monkeypatch.setattr(engine, "initialize_all_reduce", lambda device: None)
    monkeypatch.setattr(engine, "prepare_training_forward", lambda *args: None)
    monkeypatch.setattr(engine, "build_optimizers", lambda *args, **kwargs: optimizers)
    monkeypatch.setattr(engine, "set_learning_rate", lambda *args, **kwargs: 0.001)
    monkeypatch.setattr(engine, "save_training_checkpoint", lambda path, **kwargs: checkpoints.append(kwargs))
    monkeypatch.setattr(engine, "gather_rng_states_for_rank0", lambda *args, **kwargs: [{}])
    monkeypatch.setattr(engine.signal, "signal", lambda signum, handler: handlers.setdefault(signum, handler))
    monkeypatch.setattr(precision, "configure_precision", lambda device: None)
    monkeypatch.setattr(precision, "describe_precision_policy", lambda *args: "CPU lifecycle test")
    monkeypatch.setattr(data, "load_cache_metadata", lambda path: {"splits": {"n_train": 8, "n_val": 0, "n_test": 0}})
    monkeypatch.setattr(data, "TokenCacheDataset", lambda *args, **kwargs: list(range(8)))
    monkeypatch.setattr(engine, "DataLoader", lambda *args, **kwargs: [{"input_ids": torch.zeros(1, 8)}] * 8)
    monkeypatch.setattr(engine, "step_optimizers", Mock())

    def gradients(*args, **kwargs):
        if stop:
            handlers[signal.SIGTERM](signal.SIGTERM, None)
        return 0.0, torch.tensor(float("nan"))

    monkeypatch.setattr(engine, "training_gradients", gradients)
    args = Namespace(
        data_dir=tmp_path / "cache",
        output_dir=tmp_path / "output",
        resume_from_checkpoint=None,
        log_every=1,
        save_every=int(cadence == "steps"),
        save_every_seconds=1e-12 if cadence == "seconds" else 0,
    )
    with execution_policy(False, reason="CPU training lifecycle regression"):
        status = engine.train(recipe, args)
    assert status == (75 if stop else 0)
    assert [checkpoint["step"] for checkpoint in checkpoints] == ([1] if stop else [1, 2, 3])
    assert checkpoints[-1]["n_skipped"] == (1 if stop else 3)
    engine.step_optimizers.assert_not_called()
    assert model.save_pretrained.call_count == (1 if stop else 4)


def test_streaming_cleanup_and_logical_resume_wiring(tmp_path, monkeypatch):
    from training import precision, streaming

    base = load_recipe("recipes/paper/vanilla_16l.yaml")
    custom_tokenizer = str(tmp_path / "custom-tokenizer")
    recipe = replace(
        base,
        steps=2,
        global_batch_size=2,
        gradient_accumulation_steps=2,
        data=replace(base.data, tokenizer=custom_tokenizer, sequence_length=8),
    )
    model = Mock()
    model.to.return_value = model
    model.config = recipe.model
    optimizer = Mock(param_groups=[])
    optimizers = SimpleNamespace(adamw=optimizer, muon=None)
    restore_calls = []
    loader_kwargs = {}
    closed = []
    signal_calls = []

    class FakeLoader:
        def __init__(self, **kwargs):
            loader_kwargs.update(kwargs)
            self.stream = SimpleNamespace(state={"consumed_rows": 2})

        def __iter__(self):
            return self

        def __next__(self):
            return {"input_ids": torch.zeros(1, 8, dtype=torch.long)}

        def close(self):
            closed.append(True)

    ckpt_path = tmp_path / "output" / "ckpt_full.pt"
    ckpt_path.parent.mkdir(parents=True)
    ckpt_path.write_bytes(b"placeholder")

    monkeypatch.setattr(AutoModelForCausalLM, "from_config", lambda config: model)
    monkeypatch.setattr(engine, "setup_distributed", lambda: (0, 1, 0, "cpu", True))
    monkeypatch.setattr(engine, "initialize_all_reduce", lambda device: None)
    monkeypatch.setattr(engine, "prepare_training_forward", lambda *args: None)
    monkeypatch.setattr(engine, "build_optimizers", lambda *args, **kwargs: optimizers)
    monkeypatch.setattr(engine, "set_learning_rate", lambda *args, **kwargs: 0.001)
    monkeypatch.setattr(
        engine,
        "load_training_checkpoint",
        lambda path: {
            "step": 1,
            "model": {},
            "opt": {},
            "stream_state": {"consumed_rows": 2},
        },
    )
    monkeypatch.setattr(
        engine,
        "restore_rng_states",
        lambda *args, **kwargs: restore_calls.append(kwargs),
    )
    monkeypatch.setattr(streaming, "LogicalStreamingBatches", FakeLoader)
    monkeypatch.setattr(precision, "configure_precision", lambda device: None)
    monkeypatch.setattr(precision, "describe_precision_policy", lambda *args: "CPU test")

    def fake_signal(signum, handler):
        signal_calls.append((signum, handler))
        return f"prev-{signum}"

    monkeypatch.setattr(engine.signal, "signal", fake_signal)

    def fail_gradients(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(engine, "training_gradients", fail_gradients)
    args = Namespace(
        data_dir=None,
        stream_revision="rev123",
        tokenizer_revision="tok123",
        logical_world_size=1,
        output_dir=tmp_path / "output",
        resume_from_checkpoint=None,
        log_every=1,
        save_every=0,
        save_every_seconds=0.0,
    )
    with execution_policy(False, reason="CPU streaming cleanup test"), pytest.raises(RuntimeError, match="boom"):
        engine.train(recipe, args)
    assert restore_calls == [{"rank": 0, "world_size": 1, "cuda_device": 0, "allow_world_size_change": True}]
    assert loader_kwargs["tokenizer"] == custom_tokenizer
    assert closed == [True]
    assert (signal.SIGUSR1, f"prev-{signal.SIGUSR1}") in signal_calls
    assert (signal.SIGTERM, f"prev-{signal.SIGTERM}") in signal_calls
