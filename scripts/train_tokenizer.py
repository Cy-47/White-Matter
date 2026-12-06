"""Train the paper's byte-level BPE on sampled FineWeb-Edu cache windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

EOS = "<|endoftext|>"
WINDOWS = 128
ROWS_PER_WINDOW = 8192
DOCUMENT_BATCH_SIZE = 1024
MIN_FREQUENCY = 2
MAX_TOKEN_LENGTH = 128


def training_batches(rows, decoder, starts, rows_per_window):
    """Yield whole documents in window order, carrying batches across windows."""
    marker = EOS.encode()
    batch = []
    for start in starts:
        ids = np.asarray(rows[start : start + rows_per_window].reshape(-1), dtype=np.uint32)
        for document in decoder.decode(ids).split(marker)[1:-1]:
            batch.append(document.decode("utf-8"))
            if len(batch) == DOCUMENT_BATCH_SIZE:
                yield batch
                batch = []
    if batch:
        yield batch


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(
    source_cache: Path,
    source_tokenizer: Path,
    output: Path,
    *,
    vocab_size: int = 32768,
    windows: int = WINDOWS,
    rows_per_window: int = ROWS_PER_WINDOW,
) -> None:
    if vocab_size < 257 or min(windows, rows_per_window) < 1:
        raise ValueError("vocabulary must fit 256 bytes and EOS, and window dimensions must be positive")
    if output.exists():
        raise FileExistsError(f"tokenizer output already exists: {output}")

    import gigatoken
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    metadata = json.loads((source_cache / "cache_meta.json").read_text(encoding="utf-8"))
    n_train = metadata["splits"]["n_train"]
    rows = np.load(source_cache / "tokenized.npy", mmap_mode="r")
    if rows.ndim != 2 or not np.issubdtype(rows.dtype, np.integer) or not rows_per_window <= n_train <= len(rows):
        raise ValueError("expected a matrix of cached token IDs with enough training rows for a window")
    starts = np.linspace(0, n_train - rows_per_window, windows, dtype=np.int64)

    tokenizer_file = source_tokenizer / "tokenizer.json" if source_tokenizer.is_dir() else source_tokenizer
    expected_sha256 = (metadata.get("tokenizer") or {}).get("tokenizer_sha256")
    if expected_sha256 is not None:
        actual_sha256 = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
        if actual_sha256 != expected_sha256:
            raise ValueError("source tokenizer SHA-256 does not match the packed cache")
    source_text = tokenizer_file.read_text(encoding="utf-8")
    source = Tokenizer.from_str(source_text)
    eos_id = source.token_to_id(EOS)
    if eos_id is None or metadata.get("eos_id", eos_id) != eos_id:
        raise ValueError("source tokenizer EOS does not match the packed cache")
    decoder = gigatoken.Tokenizer.from_json(source_text)

    tokenizer = Tokenizer(models.BPE())
    tokenizer.normalizer = source.normalizer
    tokenizer.pre_tokenizer = source.pre_tokenizer
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=MIN_FREQUENCY,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[EOS],
        max_token_length=MAX_TOKEN_LENGTH,
        show_progress=False,
    )
    tokenizer.train_from_iterator(training_batches(rows, decoder, starts, rows_per_window), trainer=trainer)
    if tokenizer.get_vocab_size() != vocab_size or tokenizer.token_to_id(EOS) != 0:
        raise ValueError("training did not reach the requested vocabulary size with EOS at ID 0")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        directory = Path(temporary) / output.name
        directory.mkdir()
        tokenizer.save(str(directory / "tokenizer.json"))
        write_json(
            directory / "tokenizer_config.json",
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": EOS,
                "bos_token": None,
                "pad_token": None,
                "model_max_length": 1_000_000_000,
                "clean_up_tokenization_spaces": False,
            },
        )
        write_json(directory / "special_tokens_map.json", {"eos_token": EOS})
        directory.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, required=True, help="Directory of the original packed cache")
    parser.add_argument(
        "--source-tokenizer", type=Path, required=True, help="Original tokenizer directory or tokenizer.json"
    )
    parser.add_argument("--output", type=Path, required=True, help="New tokenizer directory")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--windows", type=int, default=WINDOWS)
    parser.add_argument("--rows-per-window", type=int, default=ROWS_PER_WINDOW)
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
