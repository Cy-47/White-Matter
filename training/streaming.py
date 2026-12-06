"""Source-order FineWeb batches with bounded prefetch and checkpointed packing."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from scripts.prepare_fineweb_edu import DEFAULT_DATASET, DEFAULT_MODEL, iter_packed_chunks


def load_tokenizer(source: str | Path, *, revision: str | None = None):
    """Load a local tokenizer directory or a Hugging Face tokenizer ID."""
    from transformers import AutoTokenizer

    path = Path(source).expanduser()
    if path.exists():
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(str(source), revision=revision)
    if tokenizer.eos_token_id is None:
        raise ValueError(f"tokenizer {source!r} has no eos_token_id; EOS packing requires one")
    return tokenizer


class PackedStream:
    """Prefetch one tokenized chunk; checkpoint only the consumed stream position."""

    def __init__(self, dataset, tokenizer, sequence_length, state=None):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.state = (
            deepcopy(state)
            if state is not None
            else {
                "source": dataset.state_dict(),
                "buf": [],
                "rows": np.empty((0, sequence_length), dtype=np.int32),
                "offset": 0,
                "epoch": 0,
                "consumed_rows": 0,
            }
        )
        self.initial_source = deepcopy(dataset.state_dict())
        self.epoch = self.state["epoch"]
        dataset.load_state_dict(self.state["source"])
        self.chunks = iter_packed_chunks(dataset, tokenizer, seq_len=sequence_length, buf=self.state["buf"])
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.future = self.pool.submit(self._next_chunk)

    def _next_chunk(self):
        try:
            rows, buf, _ = next(self.chunks)
        except StopIteration:
            self.epoch += 1
            self.dataset.load_state_dict(self.initial_source)
            self.chunks = iter_packed_chunks(self.dataset, self.tokenizer, seq_len=self.sequence_length)
            try:
                rows, buf, _ = next(self.chunks)
            except StopIteration:
                raise RuntimeError("source dataset contains no usable documents") from None
        return rows, buf, deepcopy(self.dataset.state_dict()), self.epoch

    def take(self, count):
        parts = []
        remaining = count
        while remaining:
            available = len(self.state["rows"]) - self.state["offset"]
            if not available:
                chunk = self.future.result()
                rows, buf, source, epoch = chunk
                self.state.update(rows=rows, offset=0, buf=buf, source=source, epoch=epoch)
                self.future = self.pool.submit(self._next_chunk)
                continue
            size = min(available, remaining)
            offset = self.state["offset"]
            parts.append(self.state["rows"][offset : offset + size])
            self.state["offset"] += size
            self.state["consumed_rows"] += size
            remaining -= size
        return np.concatenate(parts)

    def state_dict(self):
        # Prefetched data has its own source cursor and is deliberately excluded.
        return {**self.state, "rows": self.state["rows"][self.state["offset"] :].copy(), "offset": 0}

    def close(self):
        # Close the Parquet reader before Python tears down its Arrow modules.
        self.pool.submit(self.chunks.close).result()
        self.pool.shutdown(wait=True, cancel_futures=True)


class StreamingBatches:
    """Tokenize once on rank zero and retain DistributedSampler's strided rows."""

    def __init__(
        self,
        *,
        revision,
        tokenizer: str | Path = DEFAULT_MODEL,
        tokenizer_revision=None,
        sequence_length,
        batch_size,
        rank,
        world,
        device,
        state=None,
    ):
        self.rank, self.world, self.device = rank, world, device
        self.batch_size, self.sequence_length = batch_size, sequence_length
        self.stream = None
        if rank == 0:
            from datasets import load_dataset

            dataset = load_dataset(DEFAULT_DATASET, split="train", revision=revision, streaming=True)
            tok = load_tokenizer(tokenizer, revision=tokenizer_revision)
            self.stream = PackedStream(dataset, tok, sequence_length, state)

    def __iter__(self):
        return self

    def __next__(self):
        shape = (self.batch_size * self.world, self.sequence_length)
        if self.stream is not None:
            rows = self.stream.take(shape[0])
            batch = torch.from_numpy(rows.astype(np.int64)).to(self.device)
        else:
            batch = torch.empty(shape, dtype=torch.long, device=self.device)
        if self.world > 1:
            dist.broadcast(batch, src=0)
        return {"input_ids": batch[self.rank :: self.world].contiguous()}

    def state_dict(self):
        return self.stream.state_dict() if self.stream is not None else None

    def close(self):
        if self.stream is not None:
            self.stream.close()


def logical_microbatch_indices(index, batch_size, logical_world):
    """Rows belonging to one original strided data-parallel microbatch."""
    original_round, original_rank = divmod(index, logical_world)
    start = original_round * batch_size * logical_world + original_rank
    return slice(start, start + batch_size * logical_world, logical_world)


class LogicalStreamingBatches(StreamingBatches):
    """Redistribute unchanged logical microbatches across physical GPU ranks.

    Only the complete update is read from the stream. Inactive ranks in its last
    round return None and still participate in the update's gradient reduction.
    """

    def __init__(self, *, logical_world, accumulation_steps, **kwargs):
        super().__init__(**kwargs)
        self.logical_world = logical_world
        self.microbatches = logical_world * accumulation_steps
        self.rounds = (self.microbatches + self.world - 1) // self.world
        self.round = 0
        self.update = None
        if self.world > self.microbatches:
            raise ValueError("each physical rank must receive a logical microbatch")

    def __next__(self):
        if self.round == 0:
            shape = (self.microbatches * self.batch_size, self.sequence_length)
            if self.stream is not None:
                rows = self.stream.take(shape[0])
                self.update = torch.from_numpy(rows.astype(np.int64)).to(self.device)
            else:
                self.update = torch.empty(shape, dtype=torch.long, device=self.device)
            if self.world > 1:
                dist.broadcast(self.update, src=0)
        index = self.round * self.world + self.rank
        self.round = (self.round + 1) % self.rounds
        if index >= self.microbatches:
            return None
        indices = logical_microbatch_indices(index, self.batch_size, self.logical_world)
        return {"input_ids": self.update[indices].contiguous()}
