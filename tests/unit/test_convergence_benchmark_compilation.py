"""Capture the timing driver and all schedule specializations on CPU."""

from types import SimpleNamespace

import pytest
import torch

from studies.prefill_convergence import benchmark
from studies.prefill_convergence.contiguous import _forward
from studies.prefill_convergence.protocol import MODES
from tests.unit.test_experiment_protocols import tiny_model
from white_matter.compilation import execution_policy


@pytest.fixture
def captured_graphs(monkeypatch):
    torch.compiler.reset()
    graphs = []
    compile = torch.compile

    def backend(graph, inputs):
        graphs.append(graph)
        return graph.forward

    def capture(fn, **kwargs):
        kwargs.pop("options")
        return compile(fn, backend=backend, **kwargs)

    monkeypatch.setattr(torch, "compile", capture)
    yield graphs
    torch.compiler.reset()


@torch.inference_mode()
def test_contiguous_trial_captures_without_changing_compiler_stance(monkeypatch, captured_graphs):
    model = tiny_model()
    x = torch.randn(1, 4, 16)
    positions = torch.arange(4)[None]

    def reference_attention(block, x, **kwargs):
        kwargs["backend"] = "reference"
        return _forward(block, x, **kwargs)

    monkeypatch.setattr(benchmark, "contiguous_forward", reference_attention)
    expected = _forward(
        model.model.decoder.block,
        x,
        num_passes=2,
        chunks=2,
        backend="reference",
        on_pass=None,
        output_final_state=False,
    )
    with execution_policy():
        trial = benchmark._compile_trial(model, x, positions)
        actual = trial("contiguous2", 2)
    torch.testing.assert_close(actual, expected)
    assert captured_graphs


@torch.inference_mode()
def test_all_timing_cases_fit_the_compilation_budget(monkeypatch, captured_graphs):
    # Small tensor kernels isolate the driver's dispatch and specialization budget.
    class Block:
        def forward_jacobi(self, x, *, num_passes, **kwargs):
            return x + num_passes

        def __call__(self, x, *, num_passes, cyclic_groups, **kwargs):
            return x + num_passes + cyclic_groups

    class Decoder:
        block = Block()

        def __call__(self, x, **kwargs):
            return x + 1

    def contiguous(block, x, *, num_passes, chunks, **kwargs):
        return x + num_passes + chunks

    model = SimpleNamespace(model=SimpleNamespace(decoder=Decoder()), allocate_inference_cache=lambda length: None)
    monkeypatch.setattr(benchmark, "contiguous_forward", contiguous)
    x = torch.zeros(1, 4, 16)
    cases = {"ar": None, **dict.fromkeys(MODES, 2)}
    with execution_policy():
        trial = benchmark._compile_trial(model, x, torch.arange(4)[None])
        for mode, passes in cases.items():
            expected = 1 if mode == "ar" else 2 + (MODES[mode] or 0)
            torch.testing.assert_close(trial(mode, passes), x + expected)
        count = len(captured_graphs)
        for mode, passes in cases.items():
            trial(mode, passes)
    assert count == len(cases)
    assert len(captured_graphs) == count


@torch.inference_mode()
def test_cyclic_timing_executes_one_full_sweep_per_pass(monkeypatch):
    """Count MLPs when captured graphs run, beyond Python tracing counters."""
    import re

    original = tiny_model()
    config = original.config
    config.include_top_output = False
    config.use_dummy_token = True
    model = type(original)(config).eval()
    block = model.model.decoder.block
    x = torch.randn(1, 6, config.hidden_size)
    calls = [0] * len(block.layers)
    compile = torch.compile

    def backend(graph, inputs):
        layers = []
        for node in graph.graph.nodes:
            if node.op != "call_function" or "linear" not in str(node.target) or len(node.args) < 2:
                continue
            name = getattr(node.args[1], "name", "")
            if "down_proj" in name:
                match = re.search(r"layers_modules_(\d+)", name)
                assert match, name
                layers.append(int(match.group(1)))

        def execute(*args):
            for layer in layers:
                calls[layer] += 1
            return graph.forward(*args)

        return execute

    def capture(fn, **kwargs):
        kwargs.pop("options")
        return compile(fn, backend=backend, **kwargs)

    torch.compiler.reset()
    monkeypatch.setattr(torch, "compile", capture)
    try:
        with execution_policy():
            trial = benchmark._compile_trial(model, x, torch.arange(6)[None])
            actual = trial("cyclic2", 3)
            # Each of two groups executes both layers once on all three passes.
            assert calls == [6, 6]
            calls[:] = [0, 0]
            repeated = trial("cyclic2", 3)
            assert calls == [6, 6]
        torch.testing.assert_close(repeated, actual)
    finally:
        torch.compiler.reset()


@torch.inference_mode()
def test_default_terminal_observation_and_canonical_state_are_preserved():
    original = tiny_model()
    config = original.config
    config.include_top_output = False
    config.use_dummy_token = True
    block = type(original)(config).eval().model.decoder.block
    x = torch.randn(1, 6, config.hidden_size)
    calls = [0] * len(block.layers)

    def count(index):
        def hook(module, args, output):
            calls[index] += 1

        return hook

    handles = [layer.register_forward_hook(count(i)) for i, layer in enumerate(block.layers)]
    try:
        observed = []
        terminal = block(
            x,
            num_passes=3,
            cyclic_groups=2,
            num_gradient_passes=0,
            on_pass=lambda p, h: observed.append(h.clone()),
            output_final_state=True,
        )
        # Default quality mode retains its two independent terminal branches.
        assert calls == [10, 6]
        assert len(observed) == 3
        calls[:] = [0, 0]
        canonical = block(
            x,
            num_passes=3,
            cyclic_groups=2,
            num_gradient_passes=0,
            on_pass=lambda p, h: None,
            observe_canonical=True,
            output_final_state=True,
        )
        assert calls == [6, 6]
        torch.testing.assert_close(canonical, terminal)
        for passes, hidden in enumerate(observed, 1):
            reference = block(x, num_passes=passes, cyclic_groups=2, num_gradient_passes=0)[0]
            torch.testing.assert_close(hidden, reference)
        with pytest.raises(ValueError, match="observe_canonical"):
            block(x, num_passes=3, observe_canonical=True)
    finally:
        for handle in handles:
            handle.remove()
