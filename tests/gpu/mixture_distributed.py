"""Two-rank schedule agreement and accumulated-gradient smoke check via torchrun."""

from dataclasses import replace

import torch
import torch.distributed as dist

from tests.gpu.test_pass_mixtures_gpu import optimizers, recipe
from training.distributed import initialize_all_reduce, setup_distributed
from training.optim import step_optimizers
from training.precision import configure_precision
from training.schedules import PassSampler
from training.step import prepare_training_forward, training_gradients


def main():
    rank, world, _, device, _ = setup_distributed()
    if world != 2:
        raise ValueError("run with torchrun --nproc-per-node=2")
    initialize_all_reduce(device)
    configure_precision(device)
    r = replace(recipe(4, ((0, 1), (1, 1), (0, 2), (1, 2))), global_batch_size=4, gradient_accumulation_steps=2)
    sampler = PassSampler(r)
    sequence = torch.tensor(
        [(sampler.at(i).no_gradient_passes, sampler.at(i).gradient_passes) for i in range(200)], device=device
    )
    gathered = [torch.empty_like(sequence) for _ in range(world)]
    dist.all_gather(gathered, sequence)
    assert torch.equal(gathered[0], gathered[1])
    torch.manual_seed(79)
    from white_matter import WhiteMatterForCausalLM

    model = WhiteMatterForCausalLM(r.model).to(device).train()
    opts = optimizers(model, r)
    runner = prepare_training_forward(model, r, 1)
    generator = torch.Generator(device=device).manual_seed(80 + rank)
    batches = [torch.randint(0, 256, (1, 128), generator=generator, device=device) for _ in range(2)]
    for i in range(4):
        loss, norm = training_gradients(
            model, runner, opts, batches, r, world=world, check_gradients=True, pass_choice=sampler.at(i)
        )
        assert torch.isfinite(norm)
        assert loss > 0
        step_optimizers(opts)
    # Reduced gradients and identical initial weights must produce identical ranks.
    for parameter in model.parameters():
        reference = parameter.detach().clone()
        dist.broadcast(reference, src=0)
        torch.testing.assert_close(parameter, reference, rtol=0, atol=0)
    if rank == 0:
        print("PASS: two ranks, four schedules, accumulation=2, identical final weights", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
