import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import train_tokenizer


def test_training_batches_keep_whole_documents_and_span_windows(monkeypatch):
    monkeypatch.setattr(train_tokenizer, "DOCUMENT_BATCH_SIZE", 2)
    marker = train_tokenizer.EOS.encode()
    decoded = {
        0: marker.join((b"cut prefix", b"one", b"cut suffix")),
        2: marker.join((b"cut prefix", b"two", "три".encode(), b"cut suffix")),
    }
    rows = np.arange(4).reshape(-1, 1)
    decoder = SimpleNamespace(decode=lambda ids: decoded[int(ids[0])])
    batches = train_tokenizer.training_batches(rows, decoder, (0, 2), 1)

    assert list(batches) == [["one", "two"], ["три"]]


def test_train_accepts_tokenizer_dir_and_saves_loadable_tokenizer(tmp_path):
    pytest.importorskip("gigatoken")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")

    raw = tokenizers.Tokenizer(tokenizers.models.BPE())
    raw.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = tokenizers.decoders.ByteLevel()
    corpus = ["alpha beta gamma delta", "hello world hello world", "foo bar baz qux"] * 4
    raw.train_from_iterator(
        corpus,
        tokenizers.trainers.BpeTrainer(
            vocab_size=280,
            initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=[train_tokenizer.EOS],
        ),
    )
    source_dir = tmp_path / "source_tok"
    source_dir.mkdir()
    raw.save(str(source_dir / "tokenizer.json"))

    eos_id = raw.token_to_id(train_tokenizer.EOS)
    ids = [eos_id]
    for doc in corpus:
        ids.extend(raw.encode(doc).ids)
        ids.append(eos_id)
    row_len = 16
    n_rows = len(ids) // row_len
    arr = np.asarray(ids[: n_rows * row_len], dtype=np.int32).reshape(n_rows, row_len)
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    np.save(cache_dir / "tokenized.npy", arr)
    (cache_dir / "cache_meta.json").write_text(
        json.dumps({"eos_id": eos_id, "splits": {"n_train": n_rows}}), encoding="utf-8"
    )

    output = tmp_path / "trained_tok"
    train_tokenizer.train(cache_dir, source_dir, output, vocab_size=264, windows=1, rows_per_window=n_rows)

    assert not (output / "training.json").exists()
    loaded = transformers.AutoTokenizer.from_pretrained(str(output), local_files_only=True)
    assert loaded.eos_token_id == 0
    assert loaded.eos_token == train_tokenizer.EOS
    assert len(loaded.get_vocab()) == 264
