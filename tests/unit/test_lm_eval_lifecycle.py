"""Task checkpoints retain one model and reject incompatible resumed scores."""

import argparse
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("lm_eval")
from evals import lm_eval as evaluator


def test_task_results_reuse_model_and_resume(monkeypatch, tmp_path):
    calls = []
    config = SimpleNamespace(
        model_type="vanilla", _attn_implementation="sdpa", to_dict=lambda: {"id2label": {0: "label"}}
    )
    model = SimpleNamespace(config=config)
    model.to = lambda device: model
    monkeypatch.setattr(evaluator.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(evaluator, "load_complete_model", lambda *a, **k: calls.append("load") or model)
    monkeypatch.setattr(evaluator, "compile_evaluation", lambda m: calls.append("compile"))
    monkeypatch.setattr(evaluator.AutoTokenizer, "from_pretrained", lambda _: SimpleNamespace(pad_token_id=0))
    harness = SimpleNamespace(max_length=1024)

    def make_harness(**kwargs):
        assert kwargs["batch_size"] == 128
        return harness

    monkeypatch.setattr(evaluator, "WhiteMatterHarnessLM", make_harness)
    monkeypatch.setattr(evaluator, "harness_provenance", lambda: {"version": "test"})

    def evaluate(**kwargs):
        assert kwargs["model"] is harness
        calls.append(kwargs["tasks"][0])
        return {"results": {kwargs["tasks"][0]: {"acc": 0.5}}}

    monkeypatch.setattr("lm_eval.simple_evaluate", evaluate)
    args = SimpleNamespace(
        sample_range=None,
        tasks=["one", "two"],
        limit=None,
        model="mock-hub-model",
        prefill_mode=None,
        compile=True,
        tokenizer="test-tokenizer",
        batch_size=128,
        max_length=1024,
        include_path=None,
        num_fewshot=0,
        log_samples=False,
        output_dir=tmp_path,
        output=None,
    )
    evaluator._run(args, argparse.ArgumentParser())
    assert calls == ["load", "compile", "one", "two"]
    assert not list(tmp_path.glob("*.pending"))
    calls.clear()
    evaluator._run(args, argparse.ArgumentParser())
    assert calls == ["load", "compile"]
    path = tmp_path / "lm_eval_two_bs128.json"
    saved = json.loads(path.read_text())
    assert saved["batch_size"] == 128
    saved["model"] = "other-model"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="model differs"):
        evaluator._run(args, argparse.ArgumentParser())


def test_generation_stance_bypasses_nested_compilation_and_restores_it():
    import torch

    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    class Backbone(torch.nn.Module):
        def forward(self, x):
            return x.sin() + x.cos()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Backbone()

        def forward(self, x):
            return self.model(x) * 2

    model = Model()
    model.compile(backend=backend, dynamic=False)
    model.model.compile(backend=backend, dynamic=False)
    model(torch.ones(2))
    compiled = len(graphs)
    assert compiled > 0
    with torch.compiler.set_stance("force_eager"):
        actual = model(torch.ones(3))
        assert len(graphs) == compiled
    torch.testing.assert_close(actual, (torch.ones(3).sin() + torch.ones(3).cos()) * 2)
    model(torch.ones(4))
    assert len(graphs) > compiled


def test_generation_cache_policy_is_checked_only_for_generation(tmp_path):
    saved = {
        "compiled": True,
        "generation_cache": "dynamic",
        "log_samples": False,
        "task_configs": {"task": {"output_type": "loglikelihood"}},
        "results": {"task": {"acc": 0.5}},
    }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(saved))
    expected = {"compiled": True, "generation_cache": "static", "log_samples": False}
    evaluator._validate_completed(path, expected)
    saved["task_configs"]["task"]["output_type"] = "generate_until"
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="generation_cache differs"):
        evaluator._validate_completed(path, expected)
