"""Exercise real tokenizer backends without downloading model artifacts."""

import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import prepare_fineweb_edu as builder


def test_missing_gigatoken_fails_explicitly(monkeypatch):
    monkeypatch.setitem(sys.modules, "gigatoken", None)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda _, **kwargs: SimpleNamespace(eos_token_id=99))
        ),
    )
    with pytest.raises(ImportError, match="pip install.*gigatoken"):
        builder.load_tokenizer("gigatoken")


def test_real_backends_preserve_tokens_and_packed_rows(monkeypatch):
    pytest.importorskip("gigatoken")
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    texts = [
        "Hello world! A short document.",
        "def f(x):\n    return x + 1\n",
        "中文 العربية café 🙂 e\u0301",
        "literal <|endoftext|> and <|im_start|> tokens",
        "  spaces\tand\nnewlines  ",
        "",
    ]
    raw = tokenizers.Tokenizer(tokenizers.models.BPE())
    raw.pre_tokenizer = tokenizers.pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = tokenizers.decoders.ByteLevel()
    raw.train_from_iterator(
        texts,
        tokenizers.trainers.BpeTrainer(
            vocab_size=320,
            initial_alphabet=tokenizers.pre_tokenizers.ByteLevel.alphabet(),
            special_tokens=["<|endoftext|>", "<|im_start|>"],
        ),
    )
    hf = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|endoftext|>")
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda _, **kwargs: hf)
    fast = builder.load_tokenizer("gigatoken")
    kwargs = {"add_special_tokens": False, "return_attention_mask": False}
    assert fast(texts, **kwargs)["input_ids"] == hf(texts, **kwargs)["input_ids"]
    assert fast.eos_token_id == hf.eos_token_id
    monkeypatch.setattr(builder, "SEQUENCE_LENGTH", 8)
    monkeypatch.setattr(builder, "TEXT_BATCH_SIZE", 2)
    monkeypatch.setattr(builder, "MIN_TEXT_CHARS", 0)
    rows = []
    for tokenizer in (hf, fast):
        out = np.zeros((100, 8), dtype=np.int32)
        written, _ = builder.write_rows([{"text": text} for text in texts], tokenizer, out, n_target=100)
        rows.append(out[:written])
    assert len(rows[0]) > 0
    np.testing.assert_array_equal(*rows)
    assert builder.tokenizer_metadata("gigatoken")["versions"]["gigatoken"]


@pytest.mark.parametrize("installed", [False, True])
def test_auto_selects_available_backend(monkeypatch, installed):
    monkeypatch.setitem(sys.modules, "gigatoken", SimpleNamespace() if installed else None)
    if installed:
        assert builder.resolve_tokenizer_backend("auto") == "gigatoken"
    else:
        with pytest.warns(RuntimeWarning, match="falling back.*Hugging Face"):
            assert builder.resolve_tokenizer_backend("auto") == "hf"
    assert builder.resolve_tokenizer_backend("hf") == "hf"
    assert builder.resolve_tokenizer_backend("gigatoken") == "gigatoken"


def test_auto_does_not_hide_broken_installation(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def broken_import(name, *args, **kwargs):
        if name == "gigatoken":
            raise ModuleNotFoundError("missing dependency", name="awkward")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing dependency"):
        builder.resolve_tokenizer_backend("auto")


@pytest.mark.parametrize("revision", [None, "pinned-tokenizer-commit"])
def test_hf_tokenizer_forwards_revision(monkeypatch, revision):
    calls = []
    tokenizer = SimpleNamespace(eos_token_id=0)

    def from_pretrained(model, **kwargs):
        calls.append((model, kwargs))
        return tokenizer

    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=from_pretrained))
    )
    assert builder.load_tokenizer("hf", revision=revision) is tokenizer
    assert calls == [(builder.DEFAULT_MODEL, {"revision": revision})]


def test_saved_tokenizer_builds_uint16_source_order_cache(tmp_path, monkeypatch):
    tokenizers = pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    raw = tokenizers.Tokenizer(tokenizers.models.WordLevel({"<eos>": 0, "<unk>": 1, "a": 2, "b": 3}, unk_token="<unk>"))
    raw.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<eos>", unk_token="<unk>")
    tokenizer_path = tmp_path / "tokenizer"
    tokenizer.save_pretrained(tokenizer_path)

    documents = [{"text": "a b a"}, {"text": "b a b b"}, {"text": "a b b a"}]
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=lambda *args, **kwargs: iter(documents)))
    for name, value in {
        "SEQUENCE_LENGTH": 4,
        "TEXT_BATCH_SIZE": 2,
        "MIN_TEXT_CHARS": 1,
        "N_TRAIN": 1,
        "N_VAL": 1,
        "N_TEST": 1,
    }.items():
        monkeypatch.setattr(builder, name, value)
    output = tmp_path / "cache"
    builder.main(["--tokenizer", str(tokenizer_path), "--output", str(output)])

    rows = np.load(output / "tokenized.npy")
    assert rows.dtype == np.uint16
    np.testing.assert_array_equal(rows, [[2, 3, 2, 0], [3, 2, 3, 3], [0, 2, 3, 3]])
    meta = json.loads((output / "cache_meta.json").read_text())
    assert meta["eos_id"] == 0
    assert meta["dtype"] == "uint16"
    assert meta["splits"] == {"n_train": 1, "n_val": 1, "n_test": 1}
    assert meta["tokenizer"]["backend"] == "hf"
    assert meta["tokenizer"]["vocab_size"] == 4
    assert meta["tokenizer"]["eos_id"] == 0
    assert (
        meta["tokenizer"]["tokenizer_sha256"]
        == hashlib.sha256((tokenizer_path / "tokenizer.json").read_bytes()).hexdigest()
    )
