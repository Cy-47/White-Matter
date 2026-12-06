"""Mixture validation, rank-independent sampling and exact trajectory resume."""

import copy
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from training.checkpoint import load_training_checkpoint, restore_rng_states, save_training_checkpoint
from training.optim import build_optimizers, step_optimizers
from training.recipes import load_recipe
from training.schedules import PassChoice, PassMixture, PassSampler
from training.step import prepare_training_forward, training_gradients
from white_matter import WhiteMatterConfig, WhiteMatterForCausalLM
from white_matter.compilation import execution_policy


def mixture_recipe():
    base = load_recipe("recipes/paper/white_matter_k8.yaml")
    mixture = PassMixture((PassChoice(0, 1, 60), PassChoice(1, 1, 20), PassChoice(0, 2, 10), PassChoice(1, 2, 10)))
    return replace(base, no_gradient_passes=None, gradient_passes=None, pass_mixture=mixture)


def test_sampling_preserves_rng_counts_and_random_access():
    recipe = mixture_recipe()
    torch.manual_seed(37)
    before = torch.get_rng_state().clone()
    random_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    sampler = PassSampler(recipe)
    expected = [sampler.at(step) for step in range(200)]
    for block in (expected[:100], expected[100:]):
        assert Counter(block) == {choice: choice.count for choice in recipe.pass_mixture.choices}
    assert expected[:100] != expected[100:]
    for step in (199, 17, 100, 99, 101, 0):
        assert PassSampler(recipe).at(step) == expected[step]
    assert torch.equal(before, torch.get_rng_state())
    assert random.getstate() == random_state
    after = np.random.get_state()  # noqa: NPY002
    assert after[0] == numpy_state[0]
    assert np.array_equal(after[1], numpy_state[1])
    assert after[2:] == numpy_state[2:]
    other_groups = replace(recipe, model=copy.deepcopy(recipe.model))
    other_groups.model.cyclic_groups = 4
    assert [PassSampler(other_groups).at(i) for i in range(200)] == expected


@pytest.mark.parametrize(
    ("choices", "size"),
    [((PassChoice(0, 1, 99),), 100), ((), 100), ((PassChoice(0, 1, 50), PassChoice(0, 1, 50)), 100)],
)
def test_invalid_mixture_rejected(choices, size):
    with pytest.raises(ValueError, match="pass_mixture"):
        PassMixture(choices, size)


def test_fixed_recipe_and_mixture_validation():
    recipe = mixture_recipe()
    with pytest.raises(ValueError, match="mutually exclusive"):
        replace(recipe, gradient_passes=1)
    with pytest.raises(ValueError, match="maximum"):
        replace(recipe, model=WhiteMatterConfig(num_passes=2))
    fixed = load_recipe("recipes/paper/white_matter_k8.yaml")
    assert PassSampler(fixed).at(100) == PassChoice(1, 2)


def test_nested_unknown_mixture_key_rejected(tmp_path):
    import yaml

    raw = yaml.safe_load(Path("recipes/paper/white_matter_k8.yaml").read_text())
    raw.pop("gradient_passes")
    raw.pop("no_gradient_passes")
    raw["pass_mixture"] = {"choices": [{"no_gradient_passes": 1, "gradient_passes": 2, "count": 100, "typo": 1}]}
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="unknown pass choice"):
        load_recipe(path)


def test_mixture_resume_preserves_loss_weights_and_optimizer(tmp_path):
    torch.manual_seed(81)
    base = mixture_recipe()
    cfg = WhiteMatterConfig(
        vocab_size=101,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        eos_token_id=100,
        document_separator_token_id=100,
        num_kv_channels=2,
        cyclic_groups=2,
        num_passes=3,
        use_dummy_token=False,
        include_top_output=True,
    )
    recipe = replace(
        base,
        model=cfg,
        data=replace(base.data, eos_token_id=100, sequence_length=8),
        gradient_accumulation_steps=2,
        pass_mixture=PassMixture(tuple(PassChoice(n, g) for n, g in ((0, 1), (1, 1), (0, 2), (1, 2))), block_size=4),
    )
    inputs = torch.randint(0, 100, (12, 1, 8))
    inputs[:, :, 3] = 100
    model = WhiteMatterForCausalLM(cfg).train()
    rng = np.random.default_rng(82)

    def setup(model):
        o = recipe.optimizer
        opts = build_optimizers(
            model,
            base_lr=o.learning_rate,
            weight_decay=o.weight_decay,
            adam_beta1=o.adam_beta1,
            adam_beta2=o.adam_beta2,
            muon_momentum=o.muon_momentum,
            muon_ns_steps=o.muon_ns_steps,
            device="cpu",
            compiled=False,
        )
        runner = prepare_training_forward(model, recipe, 1, compiled=False)
        return opts, runner, PassSampler(recipe)

    def update(model, setup, step):
        opts, runner, sampler = setup
        loss, _ = training_gradients(
            model, runner, opts, inputs[2 * step : 2 * step + 2], recipe, pass_choice=sampler.at(step)
        )
        step_optimizers(opts)
        return loss

    with execution_policy(False, reason="CPU mixture resume reference"):
        state = setup(model)
        for step in range(3):
            update(model, state, step)
        path = tmp_path / "checkpoint.pt"
        save_training_checkpoint(
            path,
            step=3,
            model=model,
            opt_state=state[0].adamw.state_dict(),
            opt_muon_state=state[0].muon.state_dict(),
            rng=rng,
            n_skipped=0,
            rolling={},
            cfg_name="mixture",
            seed=81,
        )
        losses = [update(model, state, step) for step in range(3, 6)]
        checkpoint = load_training_checkpoint(path)
        restored = WhiteMatterForCausalLM(copy.deepcopy(cfg)).train()
        restored.load_state_dict(checkpoint["model"])
        resumed = setup(restored)
        resumed[0].adamw.load_state_dict(checkpoint["opt"])
        resumed[0].muon.load_state_dict(checkpoint["opt_muon"])
        restore_rng_states(checkpoint, rng)
        assert [update(restored, resumed, step) for step in range(3, 6)] == losses
        for name, value in model.state_dict().items():
            torch.testing.assert_close(restored.state_dict()[name], value, rtol=0, atol=0)
        from torch.utils._pytree import tree_flatten

        for optimizer in ("adamw", "muon"):
            a, sa = tree_flatten(getattr(state[0], optimizer).state_dict())
            b, sb = tree_flatten(getattr(resumed[0], optimizer).state_dict())
            assert sa == sb
            for av, bv in zip(a, b, strict=True):
                if isinstance(av, torch.Tensor):
                    torch.testing.assert_close(av, bv, rtol=0, atol=0)
                else:
                    assert av == bv


def test_counter_weights_measured_components(monkeypatch):
    from benchmarks import flops

    original = flops.measure
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen = []

    def measured(recipe, **kwargs):
        choice = kwargs.get("pass_choice")
        if choice is None:
            return original(recipe, **kwargs)
        seen.append(choice)
        operations = {"matmul": 100 * choice.gradient_passes, "attention": 10 * choice.num_passes}
        total = sum(operations.values())
        return {
            "train": {"per_op": operations, "flops": total, "tokens": 8, "flops_per_token": total / 8},
            "prefill": {"flops": 77},
            "decode": {"flops": 19},
        }

    monkeypatch.setattr(flops, "measure", measured)
    recipe = mixture_recipe()
    result = measured(recipe, length=8)
    assert seen == list(recipe.pass_mixture.choices)
    expected = sum(c.count * (100 * c.gradient_passes + 10 * c.num_passes) for c in recipe.pass_mixture.choices) / 100
    assert result["train"]["flops"] == expected
    assert result["train"]["flops_per_token"] == expected / 8
    assert result["prefill"]["flops"] == 77
    assert result["decode"]["flops"] == 19
