"""Compiled schedule switching, gradient agreement and production-engine resume."""

import copy
import json
from argparse import Namespace
from dataclasses import replace

import numpy as np
import pytest
import torch

from tests.numerics import assert_gradient_maps_close
from training.checkpoint import load_training_checkpoint
from training.optim import build_optimizers
from training.precision import configure_precision
from training.recipes import DataRecipe, load_recipe
from training.schedules import PassChoice, PassMixture, PassSampler
from training.step import prepare_training_forward, training_gradients
from white_matter import WhiteMatterConfig, WhiteMatterForCausalLM
from white_matter.compilation import execution_policy

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def recipe(groups, pairs):
    base = load_recipe("recipes/paper/white_matter_k8.yaml")
    choices = tuple(PassChoice(n, g) for n, g in pairs)
    config = WhiteMatterConfig(
        vocab_size=257,
        hidden_size=192,
        intermediate_size=384,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=96,
        num_kv_channels=2,
        cyclic_groups=groups,
        num_passes=max(c.num_passes for c in choices),
        use_dummy_token=False,
        include_top_output=True,
        eos_token_id=256,
        document_separator_token_id=256,
    )
    config._attn_implementation = "flash_attention_2"
    return replace(
        base,
        model=config,
        global_batch_size=2,
        steps=8,
        data=DataRecipe(base.data.tokenizer, 128, 256),
        gradient_passes=None,
        no_gradient_passes=None,
        pass_mixture=PassMixture(choices, block_size=len(choices)),
    )


def optimizers(model, r):
    o = r.optimizer
    return build_optimizers(
        model,
        base_lr=o.learning_rate,
        weight_decay=o.weight_decay,
        adam_beta1=o.adam_beta1,
        adam_beta2=o.adam_beta2,
        muon_momentum=o.muon_momentum,
        muon_ns_steps=o.muon_ns_steps,
        device="cuda",
    )


@pytest.mark.parametrize("groups", [4, 8, 16])
@pytest.mark.parametrize("pairs", [((0, 1), (1, 1), (0, 2), (1, 2)), ((1, 1), (2, 1), (1, 2), (2, 2))])
def test_compiled_mixture_switching_preserves_gradients(groups, pairs):
    torch.compiler.reset()
    configure_precision("cuda")
    torch.manual_seed(71)
    r = recipe(groups, pairs)
    model = WhiteMatterForCausalLM(r.model).cuda().train()
    reference = copy.deepcopy(model)
    opts = optimizers(model, r)
    ref_opts = optimizers(reference, r)
    runner = prepare_training_forward(model, r, 2)
    ref_runner = prepare_training_forward(reference, r, 2, compiled=False)
    ids = torch.randint(0, 256, (2, 128), device="cuda")
    ids[:, [7, 44]] = 256
    # Exercise both the first-choice audit and steady token-id forward paths.
    for audit in (True, False):
        for choice in r.pass_mixture.choices:
            with execution_policy(False, reason="mixture eager gradient reference"):
                expected, _ = training_gradients(
                    reference, ref_runner, ref_opts, [ids], r, pass_choice=choice, check_gradients=audit
                )
            actual, _ = training_gradients(model, runner, opts, [ids], r, pass_choice=choice, check_gradients=audit)
            assert actual == pytest.approx(expected, rel=2e-3, abs=2e-3)
            assert_gradient_maps_close(
                {n: p.grad for n, p in model.named_parameters()},
                {n: p.grad for n, p in reference.named_parameters()},
                rtol=5e-2,
                atol=2e-4,
                aggregate_rtol=3e-2,
                cosine=0.9995,
            )
    with torch.compiler.set_stance("fail_on_recompile"):
        for _ in range(2):
            for choice in r.pass_mixture.choices:
                training_gradients(model, runner, opts, [ids], r, pass_choice=choice)


def test_engine_mixture_resume_matches_uninterrupted(tmp_path, monkeypatch):
    from training import engine

    torch.compiler.reset()
    r = recipe(4, ((0, 1), (1, 1), (0, 2), (1, 2)))
    cache = tmp_path / "cache"
    cache.mkdir()
    tokens = np.random.default_rng(73).integers(0, 256, (20, 128), dtype=np.int32)
    tokens[:, [7, 44]] = 256
    np.save(cache / "tokenized.npy", tokens)
    (cache / "cache_meta.json").write_text(
        json.dumps({"n_total": 20, "splits": {"n_train": 16, "n_val": 2, "n_test": 2}})
    )

    def args(output):
        return Namespace(data_dir=cache, output_dir=output, resume_from_checkpoint=None, log_every=1, save_every=3)

    engine.train(copy.deepcopy(r), args(tmp_path / "full"))
    original_save = engine.save_training_checkpoint

    def pause(path, **kwargs):
        original_save(path, **kwargs)
        if kwargs["step"] == 3:
            raise RuntimeError("test checkpoint interruption")

    monkeypatch.setattr(engine, "save_training_checkpoint", pause)
    torch.compiler.reset()
    with pytest.raises(RuntimeError, match="test checkpoint interruption"):
        engine.train(copy.deepcopy(r), args(tmp_path / "resumed"))
    monkeypatch.setattr(engine, "save_training_checkpoint", original_save)
    torch.compiler.reset()
    checkpoint = load_training_checkpoint(tmp_path / "resumed/ckpt_full.pt")
    original_gradients = engine.training_gradients
    restored = False

    def verify_restored(model, runner, optimizers, *arguments, **kwargs):
        nonlocal restored
        if not restored:
            for name, value in checkpoint["model"].items():
                torch.testing.assert_close(model.state_dict()[name], value.to(model.device), rtol=0, atol=0)
            for optimizer, key in ((optimizers.adamw, "opt"), (optimizers.muon, "opt_muon")):
                from torch.utils._pytree import tree_flatten

                actual, a_structure = tree_flatten(optimizer.state_dict()["state"])
                saved, s_structure = tree_flatten(checkpoint[key]["state"])
                assert a_structure == s_structure
                for a, b in zip(actual, saved, strict=True):
                    if isinstance(a, torch.Tensor):
                        torch.testing.assert_close(a, b.to(a.device), rtol=0, atol=0)
                    else:
                        assert a == b
            restored = True
        return original_gradients(model, runner, optimizers, *arguments, **kwargs)

    monkeypatch.setattr(engine, "training_gradients", verify_restored)
    engine.train(copy.deepcopy(r), args(tmp_path / "resumed"))
    assert restored
    expected = load_training_checkpoint(tmp_path / "full/ckpt_full.pt")
    actual = load_training_checkpoint(tmp_path / "resumed/ckpt_full.pt")
    from torch.utils._pytree import tree_flatten

    for key in ("model", "opt", "opt_muon"):
        left, ls = tree_flatten(expected[key])
        right, rs = tree_flatten(actual[key])
        assert ls == rs
        for a, b in zip(left, right, strict=True):
            if isinstance(a, torch.Tensor):
                # FA2 backward reductions can vary across runs. Check the
                # GPU trajectory within FP32 roundoff; restored state is exact above.
                print(f"resume {key}: max_abs={float((a - b).abs().max()):.3e}", flush=True)
                torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-8)
            else:
                assert a == b
    trajectories = []
    for arm in ("full", "resumed"):
        rows = [json.loads(line) for line in (tmp_path / arm / "metrics.jsonl").read_text().splitlines()]
        assert len(rows) == r.steps
        trajectories.append([row["loss"] for row in rows])
        for row in rows:
            choice = PassSampler(r).at(row["step"])
            assert (row["n_no_grad"], row["n_grad"]) == (choice.no_gradient_passes, choice.gradient_passes)

    assert trajectories[0] == pytest.approx(trajectories[1], rel=1e-7, abs=1e-8)
