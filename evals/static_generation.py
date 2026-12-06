"""HF generation with eager prefill and a fixed-shape compiled token decoder."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast

from white_matter.models.cache import DecoderCache
from white_matter.modules.precision import cast_residual, model_autocast_context


def supports_static_generation(config) -> bool:
    return config._attn_implementation == "sdpa" and (
        config.model_type == "vanilla"
        or (config.model_type == "white_matter" and not config.num_pre_layers and not config.num_post_layers)
    )


class _GenerationCache(DecoderCache):
    """HF metadata stays eager while the adapter compiles only token tensors."""


class StaticGeneration:
    """Reuse KV storage and a compiled one-token graph across HF generation batches.

    Python cache counters and document metadata stay outside the compiled graph.
    HF retains ownership of sampling, finished rows and stopping criteria.
    """

    def __init__(self, model, *, batch_size: int, capacity: int, backend: Any = "inductor"):
        if model.training or batch_size < 1 or capacity < 2:
            raise ValueError("static generation requires an eval model and positive workspace sizes")
        family = model.config.model_type
        if family not in {"vanilla", "white_matter"}:
            raise ValueError("static generation supports vanilla and WhiteMatter")
        if family == "white_matter" and (model.config.num_pre_layers or model.config.num_post_layers):
            raise ValueError("static WhiteMatter generation requires a pure feedback decoder")
        if model.config._attn_implementation != "sdpa":
            raise ValueError("static generation currently requires the SDPA attention backend")
        self.model, self.batch_size, self.capacity = model, batch_size, capacity
        self.backend = backend
        self.storage = None
        self.active_cache = None
        self.compiled_decode = None
        self.decode_calls = 0

    @contextmanager
    def _hooks(self):
        model = self.model
        missing = object()
        saved = {
            name: model.__dict__.get(name, missing)
            for name in ("get_compiled_call", "_prefill", "_valid_auto_compile_criteria")
        }
        original_prefill = model._prefill
        prefilling = False

        def prefill(*args, **kwargs):
            nonlocal prefilling
            prefilling = True
            try:
                with torch.compiler.set_stance("force_eager"):
                    return original_prefill(*args, **kwargs)
            finally:
                prefilling = False

        # HF also checks this criterion inside chunked prefill.
        model._valid_auto_compile_criteria = lambda model_kwargs, generation_config: (
            not prefilling
            and isinstance(model_kwargs.get("past_key_values"), _GenerationCache)
            and not generation_config.disable_compile
        )
        model._prefill = prefill
        model.get_compiled_call = lambda compile_config: self.decode
        try:
            yield
        finally:
            for name, value in saved.items():
                if value is missing:
                    delattr(model, name)
                else:
                    setattr(model, name, value)

    @torch.inference_mode()
    def generate(self, input_ids, **kwargs):
        if (
            kwargs.get("output_attentions")
            or kwargs.get("output_hidden_states")
            or kwargs.get("return_dict_in_generate")
        ):
            raise ValueError("static generation supports token output without intermediate states")
        if input_ids.shape[0] > self.batch_size:
            raise ValueError("generation batch exceeds the compiled workspace")
        if kwargs.get("past_key_values") is not None or kwargs.get("disable_compile", False):
            raise ValueError("static generation owns its cache and compiled decode hook")
        if input_ids.shape[1] + kwargs["max_new_tokens"] > self.capacity:
            raise ValueError("prompt and generation exceed the static cache capacity")
        if kwargs.get("num_beams", 1) != 1 or kwargs.get("num_return_sequences", 1) != 1:
            raise ValueError("static generation supports one continuation per prompt")
        kwargs.update(
            past_key_values=_GenerationCache(self.model.model.decoder.cache_prefix_slots), cache_implementation="static"
        )
        with self._hooks():
            return self.model.generate(input_ids, **kwargs)

    def _load_prefix(self, cache):
        batch = cache.position.shape[0]
        if self.storage is None:
            self.storage = DecoderCache(cache.prefix_slots, self.capacity)
            for target, source in zip(self.storage.layers, cache.layers, strict=True):
                target.lazy_initialization(
                    source.keys[:1, :, :1].expand(self.batch_size, -1, -1, -1),
                    source.values[:1, :, :1].expand(self.batch_size, -1, -1, -1),
                )
            device = cache.position.device
            self.tokens = torch.zeros((self.batch_size, 1), dtype=torch.long, device=device)
            self.positions = torch.zeros_like(self.tokens)
            extra = int(self.model.config.use_dummy_token) if self.model.config.model_type == "white_matter" else 0
            self.mask = torch.empty(
                (self.batch_size, 1, 1, self.capacity + extra), dtype=next(self.model.parameters()).dtype, device=device
            )
            options = {"emulate_precision_casts": True, "reorder_for_locality": False, "triton.cudagraphs": True}
            self.compiled_decode = torch.compile(
                self._token_forward,
                fullgraph=True,
                dynamic=False,
                backend=self.backend,
                **({"options": options} if self.backend == "inductor" else {}),
            )
        for target, source in zip(self.storage.layers, cache.layers, strict=True):
            length = source.keys.shape[-2]
            target.keys.zero_()
            target.values.zero_()
            target.keys[:batch, :, :length].copy_(source.keys)
            target.values[:batch, :, :length].copy_(source.values)
            target.cumulative_length.fill_(length)
        cache.layers = self.storage.layers
        cache.capacity = self.capacity
        self.active_cache = cache

    def _token_forward(self, tokens, positions, mask):
        model, cache = self.model, self.storage
        decoder = model.model.decoder
        with model_autocast_context(tokens.device):
            hidden = cast_residual(model.model.embed_tokens(tokens), residual_dtype=model.config.residual_dtype)
            if model.config.model_type == "vanilla":
                rope = decoder.rotary_emb(hidden, positions)
                for layer in decoder.layers:
                    hidden = layer(
                        hidden,
                        position_embeddings=rope,
                        attention_mask=mask,
                        past_key_values=cache,
                        cached_attention=True,
                    )
            else:
                feedback = cache.layers[0]
                shape = (model.config.num_kv_channels, model.config.num_key_value_heads)
                state = tuple(t.unflatten(1, shape) for t in (feedback.keys, feedback.values))
                hidden, key, value = decoder.block._run_token_layers(
                    hidden,
                    state,
                    decoder.block.rotary_emb(hidden, positions + int(model.config.use_dummy_token)),
                    mask,
                    static_cache=True,
                )
                cache.update(key.transpose(0, 1).flatten(1, 2), value.transpose(0, 1).flatten(1, 2), 0)
            hidden = model.model.norm(hidden.to(model.model.norm.weight.dtype))
            return model.lm_head(hidden)

    @torch.inference_mode()
    def decode(self, input_ids, past_key_values, attention_mask=None, position_ids=None, return_dict=True, **kwargs):
        del kwargs
        cache = past_key_values
        if input_ids.ndim != 2 or input_ids.shape[1] != 1 or not 0 < cache.seen_tokens < self.capacity:
            raise ValueError("compiled decode requires one token after a nonempty prefill")
        if self.active_cache is not cache:
            self._load_prefix(cache)
        batch, seen = input_ids.shape[0], cache.seen_tokens
        documents, positions, valid = cache.append_document_metadata(
            input_ids.unsqueeze(-1),
            input_ids,
            attention_mask,
            None,
            self.model.config.document_separator_token_id,
        )
        if position_ids is not None:
            positions = position_ids.expand(batch, -1)
        feedback = self.model.config.model_type == "white_matter"
        end = seen if feedback else seen + 1
        keep = (cache.document_ids[:, :end] == documents) & (documents >= 0)
        extra = int(self.model.config.use_dummy_token) if feedback else 0
        self.mask.fill_(float("-inf"))
        if extra:
            self.mask[:, :, :, 0] = 0
        self.mask[:batch, 0, 0, extra : extra + end].masked_fill_(keep, 0)
        # Tail-workspace rows have no visible effect on returned logits.
        self.mask[batch:, :, :, 0] = 0
        self.tokens.zero_()
        self.positions.zero_()
        self.tokens[:batch].copy_(input_ids)
        self.positions[:batch].copy_(positions)
        logits = self.compiled_decode(self.tokens, self.positions, self.mask)[:batch]
        cache.advance(positions, valid)
        self.decode_calls += 1
        result = CausalLMOutputWithPast(logits=logits, past_key_values=cache)
        return result if return_dict else result.to_tuple()
