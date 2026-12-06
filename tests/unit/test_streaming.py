"""Streaming must match cache packing and resume at the next unconsumed row."""

from copy import deepcopy

import numpy as np
import pytest

from scripts import prepare_fineweb_edu as prepare
from scripts._packing import Packer
from training.streaming import PackedStream, load_tokenizer


class Source:
    def __init__(self, documents):
        self.documents, self.position = documents, 0

    def __iter__(self):
        while self.position < len(self.documents):
            document = self.documents[self.position]
            self.position += 1
            yield {"text": document}

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


class Tokenizer:
    eos_token_id = 999

    def __call__(self, texts, **kwargs):
        return {"input_ids": [[ord(c) for c in text] for text in texts]}


@pytest.mark.parametrize("consumed", [1, 17, 53])
def test_cache_parity_and_prefetched_resume(monkeypatch, consumed):
    monkeypatch.setattr(prepare, "TEXT_BATCH_SIZE", 3)
    monkeypatch.setattr(prepare, "SEQUENCE_LENGTH", 16)
    documents = [None, "", "short"] + [f"  document {i}: " + "ab" * (53 + i) + "  " for i in range(35)]
    tokenizer = Tokenizer()
    # Independent reference for filtering, EOS insertion and continuous packing.
    packer = Packer(16, tokenizer.eos_token_id)
    for text in documents:
        if text and len(text.strip()) >= 100:
            packer.add_doc([ord(c) for c in text.strip()])
    expected = packer.take_rows()
    stream = PackedStream(Source(documents), tokenizer, 16)
    try:
        np.testing.assert_array_equal(stream.take(consumed), expected[:consumed])
        # Let prefetch advance beyond consumption before serializing the cursor.
        stream.future.result()
        state = deepcopy(stream.state_dict())
        continuation = stream.take(70)
        np.testing.assert_array_equal(continuation, expected[consumed : consumed + 70])
    finally:
        stream.close()
    resumed = PackedStream(Source(documents), tokenizer, 16, state)
    try:
        np.testing.assert_array_equal(resumed.take(70), continuation)
    finally:
        resumed.close()


def test_cache_builder_matches_stream(monkeypatch):
    monkeypatch.setattr(prepare, "TEXT_BATCH_SIZE", 3)
    documents = ["abc " * (100 + i) for i in range(80)]
    cache = np.empty((10, 2048), dtype=np.int32)
    written, _ = prepare.write_rows(Source(documents), Tokenizer(), cache, n_target=10)
    assert written == 10
    stream = PackedStream(Source(documents), Tokenizer(), 2048)
    try:
        np.testing.assert_array_equal(stream.take(10), cache)
        all_rows = np.concatenate([chunk[0] for chunk in prepare.iter_packed_chunks(Source(documents), Tokenizer())])
        np.testing.assert_array_equal(stream.take(len(all_rows) - 10), all_rows[10:])
        np.testing.assert_array_equal(stream.take(10), all_rows[:10])
        assert stream.state_dict()["epoch"] == 1
    finally:
        stream.close()


def test_load_tokenizer_supports_local_dir_and_hf_id(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from transformers import AutoTokenizer

    calls = []

    def fake_from_pretrained(source, **kwargs):
        calls.append((source, kwargs))
        return SimpleNamespace(eos_token_id=0)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", fake_from_pretrained)
    local_dir = tmp_path / "tok-32k"
    local_dir.mkdir()
    tok_local = load_tokenizer(str(local_dir), revision="ignored-for-local")
    assert tok_local.eos_token_id == 0
    tok_hf = load_tokenizer("org/custom-tokenizer", revision="rev42")
    assert tok_hf.eos_token_id == 0
    assert calls == [
        (str(local_dir), {"local_files_only": True}),
        ("org/custom-tokenizer", {"revision": "rev42"}),
    ]
