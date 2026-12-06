"""Pass choices and deterministic, rank-independent mixture sampling."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PassChoice:
    no_gradient_passes: int
    gradient_passes: int
    count: int = 1

    def __post_init__(self):
        for name, minimum in (("no_gradient_passes", 0), ("gradient_passes", 1), ("count", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    @property
    def num_passes(self):
        return self.no_gradient_passes + self.gradient_passes


@dataclass(frozen=True)
class PassMixture:
    choices: tuple[PassChoice, ...]
    block_size: int = 100
    order: str = "shuffled"

    def __post_init__(self):
        if type(self.block_size) is not int or self.block_size < 1:
            raise ValueError("pass_mixture.block_size must be a positive integer")
        if self.order not in {"shuffled", "low_to_high"}:
            raise ValueError("unsupported pass_mixture.order")
        if (
            not isinstance(self.choices, tuple)
            or not self.choices
            or any(not isinstance(c, PassChoice) for c in self.choices)
        ):
            raise ValueError("pass_mixture requires pass choices")
        pairs = {(c.no_gradient_passes, c.gradient_passes) for c in self.choices}
        if len(pairs) != len(self.choices):
            raise ValueError("pass_mixture contains duplicate pass pairs")
        if sum(c.count for c in self.choices) != self.block_size:
            raise ValueError("pass_mixture counts must sum to block_size")


class PassSampler:
    """Cache one shuffled block; reconstruct any step without consuming model RNG."""

    def __init__(self, recipe):
        self.mixture = recipe.pass_mixture
        self.seed = recipe.seed
        self.fixed = None
        if self.mixture is None:
            iterative = recipe.model.execution_mode in {"cyclic", "jacobi"}
            self.fixed = PassChoice(
                recipe.no_gradient_passes if iterative else 0, recipe.gradient_passes if iterative else 1
            )
        self._block_index = None
        self._block = None
        self._curriculum = None
        if self.mixture is not None and self.mixture.order == "low_to_high":
            if recipe.steps % self.mixture.block_size:
                raise ValueError("low_to_high requires complete mixture blocks")
            self._curriculum = np.concatenate(
                [self._shuffled_block(i) for i in range(recipe.steps // self.mixture.block_size)]
            )
            totals = np.array([c.num_passes for c in self.mixture.choices])
            # Preserve the shuffled order among equal-total gradient/no-gradient pairs.
            self._curriculum = self._curriculum[np.argsort(totals[self._curriculum], kind="stable")]

    def _shuffled_block(self, block_index):
        indices = np.repeat(np.arange(len(self.mixture.choices)), [c.count for c in self.mixture.choices])
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, block_index, 0x574D, 1])))
        rng.shuffle(indices)
        return indices

    def at(self, step):
        if type(step) is not int or step < 0:
            raise ValueError("schedule step must be a nonnegative integer")
        if self.fixed is not None:
            return self.fixed
        if self._curriculum is not None:
            if step >= len(self._curriculum):
                raise ValueError("curriculum step exceeds the training horizon")
            return self.mixture.choices[int(self._curriculum[step])]
        block_index, offset = divmod(step, self.mixture.block_size)
        if block_index != self._block_index:
            self._block = self._shuffled_block(block_index)
            self._block_index = block_index
        return self.mixture.choices[int(self._block[offset])]
