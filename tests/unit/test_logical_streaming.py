"""Changing physical ranks preserves source rows and locally clipped batches."""

from contextlib import nullcontext
from types import SimpleNamespace

import torch

from training import step
from training.streaming import LogicalStreamingBatches, logical_microbatch_indices


def test_logical_rows_match_original_four_rank_batches(monkeypatch):
    rows = torch.arange(324).reshape(324, 1)
    seen = []
    for rank in range(8):
        loader = LogicalStreamingBatches.__new__(LogicalStreamingBatches)
        loader.rank, loader.world, loader.device = rank, 8, "cpu"
        loader.logical_world, loader.microbatches = 4, 36
        loader.rounds, loader.round = 5, 0
        loader.batch_size, loader.sequence_length = 9, 1
        loader.stream = SimpleNamespace(take=lambda count: rows.numpy())
        monkeypatch.setattr(torch.distributed, "broadcast", lambda *a, **k: None)
        for round_index in range(5):
            batch = next(loader)
            index = round_index * 8 + rank
            if index >= 36:
                assert batch is None
            else:
                expected = rows[(index // 4) * 36 : (index // 4 + 1) * 36][index % 4 :: 4]
                torch.testing.assert_close(batch["input_ids"], expected)
                seen.extend(batch["input_ids"].flatten().tolist())
    assert sorted(seen) == list(range(324))


def test_logical_gradients_preserve_clipping_and_mean(monkeypatch):
    monkeypatch.setattr(step, "attention_kernel_context", lambda *a: nullcontext())
    monkeypatch.setattr(step, "model_autocast_context", lambda *a: nullcontext())
    monkeypatch.setattr(step, "residual_activation_dtype", lambda *a: torch.float32)
    recipe = SimpleNamespace(
        model=SimpleNamespace(residual_dtype="fp32"),
        gradient_accumulation_steps=9,
        optimizer=SimpleNamespace(max_gradient_norm=1.0),
        loss_backend="torch",
    )
    choice = SimpleNamespace(gradient_passes=1, num_passes=1)
    vectors = torch.stack((torch.linspace(-4, 5, 324), torch.sin(torch.arange(324.0) * 0.3)), dim=1)

    def run(indices, scale):
        model = torch.nn.Linear(2, 1, bias=False)
        model.get_input_embeddings = lambda: model
        torch.nn.init.constant_(model.weight, 0.2)

        class Forward:
            external_ce = False

            def __call__(self, *args, token_ids, **kwargs):
                return model(token_ids).mean()

        loss, _ = step.training_gradients(
            model,
            Forward(),
            SimpleNamespace(parameters=list(model.parameters())),
            indices,
            recipe,
            pass_choice=choice,
            local_accumulation_steps=len(indices),
            accumulation_scale=scale,
        )
        return model.weight.grad.clone(), loss

    groups = [vectors[logical_microbatch_indices(i, 9, 4)] for i in range(36)]
    expected_grad, expected_loss = run(groups, 1 / 36)
    rank_results = [run([groups[i] if i < 36 else None for i in range(rank, 40, 8)], 8 / 36) for rank in range(8)]
    # Simulate the existing physical-rank AVG collective after local accumulation.
    actual_grad = torch.stack([x[0] for x in rank_results]).mean(0)
    actual_loss = sum(x[1] for x in rank_results) / 8
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-7, rtol=1e-6)
    assert abs(actual_loss - expected_loss) < 1e-7
