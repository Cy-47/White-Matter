"""Fixed decode graphs preserve padded, document-aware HF generation."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, CompileConfig

from evals.static_generation import StaticGeneration
from white_matter.models import register_models

register_models()


@pytest.mark.parametrize("family", ["vanilla", "white_matter"])
@pytest.mark.parametrize("prefill_chunk_size", [None, 3])
def test_static_decode_hf_parity_and_reuse(family, prefill_chunk_size):
    torch.manual_seed(71)
    config = AutoConfig.for_model(
        family,
        vocab_size=31,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=32,
        eos_token_id=30,
        pad_token_id=30,
        document_separator_token_id=30,
        **(
            {
                "num_kv_channels": 2,
                "num_passes": 2,
                "cyclic_groups": 2,
                "use_dummy_token": True,
                "execution_mode": "cyclic",
                "prefill_mode": "cyclic",
            }
            if family == "white_matter"
            else {}
        ),
    )
    config._attn_implementation = "sdpa"
    model = AutoModelForCausalLM.from_config(config).eval()
    graphs = []

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    model.compile(backend="eager")
    model.model.compile(backend="eager")
    original_wrappers = (model._compiled_call_impl, model.model._compiled_call_impl)
    runner = StaticGeneration(model, batch_size=128, capacity=16, backend=backend)
    compile_config = CompileConfig()
    compile_config._compile_all_devices = True
    for batch, width in [(128, 6), (128, 8), (24, 5)]:
        ids = torch.randint(1, 29, (batch, width))
        mask = torch.ones_like(ids)
        mask[::2, :2] = 0
        ids[mask == 0] = 30
        ids[1::4, 3] = 30  # Genuine EOS/document boundary, distinct from padding.
        options = {
            "attention_mask": mask,
            "max_new_tokens": 5,
            "do_sample": False,
            "pad_token_id": 30,
            "eos_token_id": None,
            "use_cache": True,
            "num_passes": getattr(config, "num_passes", 1),
            "prefill_chunk_size": prefill_chunk_size,
        }
        actual = runner.generate(ids, **options, compile_config=compile_config)
        assert runner.decode_calls > 0  # HF used the compiled-call hook.
        assert "get_compiled_call" not in model.__dict__
        assert "_prefill" not in model.__dict__
        assert "_valid_auto_compile_criteria" not in model.__dict__
        assert original_wrappers == (model._compiled_call_impl, model.model._compiled_call_impl)
        with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
            expected = model.generate(ids, **options, cache_implementation="dynamic")
        assert torch.equal(actual, expected)
        assert len(graphs) == 1


def test_generation_hooks_restore_after_failure():
    class Model:
        training = False
        config = type("Config", (), {"model_type": "vanilla", "_attn_implementation": "sdpa"})()

        def _prefill(self):
            return None

        def get_compiled_call(self, config):
            return None

    model = Model()
    runner = StaticGeneration(model, batch_size=128, capacity=1024)
    with pytest.raises(RuntimeError, match="test"), runner._hooks():
        raise RuntimeError("test")
    assert "get_compiled_call" not in model.__dict__
    assert "_prefill" not in model.__dict__
    assert "_valid_auto_compile_criteria" not in model.__dict__
