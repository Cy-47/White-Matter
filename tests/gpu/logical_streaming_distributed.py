"""Eight-rank production reduction versus 36 independently clipped microbatches."""

from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from training.distributed import initialize_all_reduce, setup_distributed
from training.step import training_gradients
from training.streaming import LogicalStreamingBatches, logical_microbatch_indices


def main():
    rank, world, _, device, _ = setup_distributed()
    assert world == 8
    initialize_all_reduce(device)
    recipe = SimpleNamespace(
        model=SimpleNamespace(residual_dtype="bf16"),
        gradient_accumulation_steps=9,
        optimizer=SimpleNamespace(max_gradient_norm=1.0),
        loss_backend="torch",
    )
    choice = SimpleNamespace(gradient_passes=1, num_passes=1)
    rows = np.arange(324, dtype=np.int64).reshape(324, 1)
    loader = LogicalStreamingBatches.__new__(LogicalStreamingBatches)
    loader.rank, loader.world, loader.device = rank, world, device
    loader.logical_world, loader.microbatches = 4, 36
    loader.rounds, loader.round = 5, 0
    loader.batch_size, loader.sequence_length = 9, 1
    loader.stream = SimpleNamespace(take=lambda count: rows) if rank == 0 else None

    def model_and_runner():
        model = torch.nn.Linear(2, 1, bias=False).to(device)
        model.get_input_embeddings = lambda: model
        torch.nn.init.constant_(model.weight, 0.2)

        class Forward:
            external_ce = False

            def __call__(self, *args, token_ids, **kwargs):
                ids = token_ids.float().flatten()
                vectors = torch.stack((ids / 36 - 4, torch.sin(ids * 0.3)), dim=1)
                return model(vectors).mean()

        return model, Forward()

    actual_model, runner = model_and_runner()
    batches = []
    for _ in range(5):
        batch = next(loader)
        batches.append(None if batch is None else batch["input_ids"])
    actual_loss, _ = training_gradients(
        actual_model,
        runner,
        SimpleNamespace(parameters=list(actual_model.parameters())),
        batches,
        recipe,
        world=world,
        pass_choice=choice,
        local_accumulation_steps=5,
        accumulation_scale=8 / 36,
    )
    expected_model, reference = model_and_runner()
    all_rows = torch.from_numpy(rows).to(device)
    expected_loss, _ = training_gradients(
        expected_model,
        reference,
        SimpleNamespace(parameters=list(expected_model.parameters())),
        [all_rows[logical_microbatch_indices(i, 9, 4)] for i in range(36)],
        recipe,
        pass_choice=choice,
        local_accumulation_steps=36,
        accumulation_scale=1 / 36,
    )
    torch.testing.assert_close(actual_model.weight.grad, expected_model.weight.grad, rtol=2e-6, atol=2e-7)
    assert abs(actual_loss - expected_loss) < 1e-8
    if rank == 0:
        print(
            {
                "status": "PASS",
                "world": world,
                "global_batch": 324,
                "logical_microbatches": 36,
                "microbatch_size": 9,
                "max_grad_error": (actual_model.weight.grad - expected_model.weight.grad).abs().max().item(),
                "loss_error": abs(actual_loss - expected_loss),
            },
            flush=True,
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
