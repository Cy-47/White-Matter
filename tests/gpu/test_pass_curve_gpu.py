"""Compiled B128 pass observers retain fixed-pass packed-document scores."""

import pytest
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from evals.execution import evaluate
from evals.pass_curve import batch_curve
from training.compile import compile_evaluation
from training.precision import configure_precision
from white_matter.models.white_matter.configuration_white_matter import WhiteMatterConfig

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.mark.parametrize("mode", ["cyclic", "jacobi"])
def test_compiled_curve_matches_independent_fixed_passes(mode):
    pytest.importorskip("cut_cross_entropy")
    pytest.importorskip("flash_attn")
    pytest.importorskip("tilelang")
    configure_precision("cuda")
    torch.manual_seed(1541)
    config = WhiteMatterConfig(
        vocab_size=257,
        hidden_size=256,
        intermediate_size=384,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        eos_token_id=256,
        document_separator_token_id=256,
        num_kv_channels=2,
        num_passes=3,
        execution_mode=mode,
        cyclic_groups=16,
        router_layer_stride=2,
        router_prior="cyclic:0.25",
        residual_dtype="fp32",
    )
    config._attn_implementation = "flash_attention_2"
    model = AutoModelForCausalLM.from_config(config).cuda().eval()
    compile_evaluation(model, eager_pass_loop=True)
    for batch_size in (128, 8):
        ids = torch.randint(0, 256, (batch_size, 96), device="cuda")
        ids[:, [7, 23, 71]] = 256
        ids[::2, 39] = 256
        actual = batch_curve(model, ids, [1, 3, 6])
        loader = DataLoader([{"input_ids": row} for row in ids], batch_size=batch_size)
        for p in actual:
            expected, count = evaluate(model, loader, num_passes=p, loss_backend="cce")
            delta_ce = abs(actual[p] - expected) / count
            print(f"{mode} batch={batch_size} pass={p} delta_ce={delta_ce:.9g}", flush=True)
            assert delta_ce < (1e-5 if mode == "cyclic" else 2e-4)
