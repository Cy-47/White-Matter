"""Throughput measures shuffled mixture blocks independently of training order."""

from collections import Counter
from dataclasses import replace

from benchmarks.training import benchmark_pass_sampler
from training.recipes import load_recipe
from training.schedules import PassChoice, PassMixture, PassSampler


def test_training_order_does_not_change_benchmark_workload():
    base = load_recipe("recipes/paper/white_matter_k8.yaml")
    choices = (PassChoice(0, 1, 60), PassChoice(1, 2, 40))
    shuffled = replace(
        base,
        steps=1000,
        no_gradient_passes=None,
        gradient_passes=None,
        pass_mixture=PassMixture(choices),
    )
    curriculum = replace(shuffled, pass_mixture=replace(shuffled.pass_mixture, order="low_to_high"))
    expected = benchmark_pass_sampler(shuffled)
    actual = benchmark_pass_sampler(curriculum)
    for start in (0, 200, 600):
        block = [actual.at(i) for i in range(start, start + 100)]
        assert block == [expected.at(i) for i in range(start, start + 100)]
        assert Counter(block) == {choice: choice.count for choice in choices}
    assert curriculum.pass_mixture.order == "low_to_high"
    assert PassSampler(curriculum).at(0) == choices[0]


def test_fixed_benchmark_workload_preserves_passes():
    recipe = load_recipe("recipes/paper/white_matter_k8.yaml")
    sampler = benchmark_pass_sampler(recipe)
    assert sampler.at(0) == sampler.at(200) == PassChoice(1, 2)
