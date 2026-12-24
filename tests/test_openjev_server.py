#!/usr/bin/env python3
"""Unit tests for VoidInput openjev-server.py (#2.1 MLX speedup, sorting, and async cancellation)."""

from __future__ import annotations

import asyncio
import contextlib
import importlib.util
import json
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

import numpy as np


SERVER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "openjev-server.py"
SPEC = importlib.util.spec_from_file_location("openjev_server_mod", SERVER_PATH)
assert SPEC is not None and SPEC.loader is not None
OJ = importlib.util.module_from_spec(SPEC)
sys.modules["openjev_server_mod"] = OJ
SPEC.loader.exec_module(OJ)


class FakeArray:
    """Minimal MLX-like array wrapper backed by NumPy with array-only slicing/casting."""

    def __init__(self, data: Any, dtype: Any = None) -> None:
        if isinstance(data, FakeArray):
            arr = data._data.copy()
        else:
            arr = np.asarray(data)
        if dtype is not None:
            arr = arr.astype(dtype, copy=False)
        elif arr.dtype == np.float64:
            arr = arr.astype(np.float32)
        elif arr.dtype == np.int64:
            arr = arr.astype(np.int32)
        self._data: np.ndarray = arr

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> Any:
        return self._data.dtype

    def astype(self, dtype: Any) -> "FakeArray":
        return FakeArray(self._data.astype(dtype))

    def tolist(self) -> Any:
        return self._data.tolist()

    def item(self) -> Any:
        return self._data.item()

    def __getitem__(self, key: Any) -> "FakeArray":
        def unwrap(k: Any) -> Any:
            if isinstance(k, tuple):
                return tuple(unwrap(x) for x in k)
            if isinstance(k, FakeArray):
                return k._data
            return k

        return FakeArray(self._data[unwrap(key)])

    def __sub__(self, other: Any) -> "FakeArray":
        o = other._data if isinstance(other, FakeArray) else other
        return FakeArray(self._data - o)

    def __add__(self, other: Any) -> "FakeArray":
        o = other._data if isinstance(other, FakeArray) else other
        return FakeArray(self._data + o)

    def __mul__(self, other: Any) -> "FakeArray":
        o = other._data if isinstance(other, FakeArray) else other
        return FakeArray(self._data * o)


class FakeMx:
    array = FakeArray
    float32 = np.float32
    int32 = np.int32

    def __init__(self) -> None:
        self.eval_calls: List[int] = []

    def eval(self, *args: Any) -> None:
        for arg in args:
            if not isinstance(arg, FakeArray):
                raise TypeError(f"mx.eval expected FakeArray, got {type(arg).__name__}")
        self.eval_calls.append(len(args))

    def logsumexp(self, arr: FakeArray, axis: int = -1) -> FakeArray:
        x = arr._data.astype(np.float64)
        m = np.max(x, axis=axis, keepdims=True)
        res = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
        return FakeArray(np.squeeze(res, axis=axis).astype(np.float32))

    def take_along_axis(self, arr: FakeArray, indices: FakeArray, axis: int = -1) -> FakeArray:
        return FakeArray(np.take_along_axis(arr._data, indices._data, axis=axis))

    def sum(self, arr: FakeArray, axis: int = -1) -> FakeArray:
        return FakeArray(np.sum(arr._data, axis=axis, dtype=np.float32))

    def repeat(self, arr: FakeArray, repeats: int, axis: int = 0) -> FakeArray:
        return FakeArray(np.repeat(arr._data, repeats, axis=axis))


class FakeKVCache:
    """Faithful simulation of mlx_lm.models.cache.KVCache with step pre-allocation."""

    step = 16

    def __init__(self) -> None:
        self.keys: Optional[FakeArray] = None
        self.values: Optional[FakeArray] = None
        self.offset: int = 0

    @property
    def state(self) -> Tuple[Optional[FakeArray], Optional[FakeArray]]:
        if self.offset == 0 or self.keys is None or self.values is None:
            return None, None
        if self.offset == self.keys.shape[2]:
            return self.keys, self.values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        if n < 0:
            raise ValueError(f"trim_prompt_cache must never receive negative n={n}")
        actual = min(self.offset, n)
        self.offset -= actual
        return actual

    def update_and_fetch(self, keys: FakeArray, values: FakeArray) -> Tuple[FakeArray, FakeArray]:
        prev = self.offset
        k_np = keys._data
        v_np = values._data
        B, H, T, D = k_np.shape
        if self.keys is None or (prev + T) > self.keys.shape[2]:
            new_steps = (self.step + prev + T - 1) // self.step
            alloc = new_steps * self.step
            new_k = np.zeros((B, H, alloc, D), dtype=np.float32)
            new_v = np.zeros((B, H, alloc, D), dtype=np.float32)
            if self.keys is not None and prev > 0:
                new_k[:, :, :prev, :] = self.keys._data[:, :, :prev, :]
                new_v[:, :, :prev, :] = self.values._data[:, :, :prev, :]
            self.keys = FakeArray(new_k)
            self.values = FakeArray(new_v)
        # Copy-on-write buffer mutation to simulate MLX immutable slice update safely
        k_buf = self.keys._data.copy()
        v_buf = self.values._data.copy()
        k_buf[:, :, prev : prev + T, :] = k_np
        v_buf[:, :, prev : prev + T, :] = v_np
        self.keys = FakeArray(k_buf)
        self.values = FakeArray(v_buf)
        self.offset = prev + T
        return self.keys[:, :, : self.offset, :], self.values[:, :, : self.offset, :]


class FakeRotatingKVCache:
    """Non-KVCache cache class (trimmable while offset < max_size)."""

    def __init__(self, max_size: int = 128) -> None:
        self.max_size = max_size
        self.keys: Optional[FakeArray] = None
        self.values: Optional[FakeArray] = None
        self.offset: int = 0
        self._inner = FakeKVCache()

    @property
    def state(self) -> Tuple[Optional[FakeArray], Optional[FakeArray]]:
        return self._inner.state

    def is_trimmable(self) -> bool:
        return self.offset < self.max_size

    def trim(self, n: int) -> int:
        if not self.is_trimmable():
            raise RuntimeError(
                f"Cannot trim non-trimmable RotatingKVCache (offset={self.offset}, max_size={self.max_size})"
            )
        if n < 0:
            raise ValueError(f"negative trim n={n}")
        actual = self._inner.trim(n)
        self.offset = self._inner.offset
        return actual

    def update_and_fetch(self, keys: FakeArray, values: FakeArray) -> Tuple[FakeArray, FakeArray]:
        res = self._inner.update_and_fetch(keys, values)
        self.offset = self._inner.offset
        self.keys = self._inner.keys
        self.values = self._inner.values
        return res


class FakeArraysCache:
    """Non-trimmable cache (like Mamba / linear-attention ArraysCache)."""

    def __init__(self) -> None:
        self.cache: List[Optional[FakeArray]] = [None]

    @property
    def state(self) -> List[Optional[FakeArray]]:
        return self.cache

    def is_trimmable(self) -> bool:
        return False


class FakeEmbedTokens:
    def __init__(self, weights: np.ndarray) -> None:
        self.weights = weights  # [V, D]

    def __call__(self, ids: np.ndarray) -> np.ndarray:
        return self.weights[ids]

    def as_linear(self, hidden: FakeArray) -> FakeArray:
        return FakeArray(hidden._data @ self.weights.T)


class FakeInnerTransformer:
    """Causal 2-layer-equivalent self-attention + RoPE + MLP with exact KV cache semantics."""

    def __init__(self, vocab_size: int = 128, dim: int = 16, n_heads: int = 2, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.embed_weights = (rng.standard_normal((vocab_size, dim)) * 0.4).astype(np.float32)
        self.embed_tokens = FakeEmbedTokens(self.embed_weights)
        self.wq = (rng.standard_normal((dim, dim)) * 0.3).astype(np.float32)
        self.wk = (rng.standard_normal((dim, dim)) * 0.3).astype(np.float32)
        self.wv = (rng.standard_normal((dim, dim)) * 0.3).astype(np.float32)
        self.wo = (rng.standard_normal((dim, dim)) * 0.3).astype(np.float32)
        self.w1 = (rng.standard_normal((dim, dim * 2)) * 0.25).astype(np.float32)
        self.w2 = (rng.standard_normal((dim * 2, dim)) * 0.25).astype(np.float32)
        self.calls: List[Tuple[int, int]] = []  # (B, T)

    def _apply_rope(self, x: np.ndarray, offset: int) -> np.ndarray:
        # x: [B, H, T, Dh]
        _, _, T, Dh = x.shape
        out = x.copy()
        half = Dh // 2
        positions = np.arange(offset, offset + T, dtype=np.float32)[:, None]
        freqs = 1.0 / (10000.0 ** (np.arange(0, half, dtype=np.float32)[None, :] / max(1, half)))
        angles = positions * freqs
        cos = np.cos(angles)[None, None, :, :]
        sin = np.sin(angles)[None, None, :, :]
        x1 = x[..., :half]
        x2 = x[..., half : half * 2]
        out[..., :half] = x1 * cos - x2 * sin
        out[..., half : half * 2] = x1 * sin + x2 * cos
        return out

    def __call__(self, arr: FakeArray, cache: Any = None) -> FakeArray:
        ids = arr._data.astype(np.int32)
        B, T = ids.shape
        self.calls.append((B, T))
        x = self.embed_tokens(ids)  # [B, T, D]
        q = (x @ self.wq).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = (x @ self.wk).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = (x @ self.wv).reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)

        offset = int(cache[0].offset) if (cache and hasattr(cache[0], "offset")) else 0
        q = self._apply_rope(q, offset)
        k = self._apply_rope(k, offset)

        if cache is not None and hasattr(cache[0], "update_and_fetch"):
            k_full_arr, v_full_arr = cache[0].update_and_fetch(FakeArray(k), FakeArray(v))
            k_full = k_full_arr._data
            v_full = v_full_arr._data
        else:
            if cache is not None and hasattr(cache[0], "cache"):
                cache[0].cache[0] = FakeArray(x[:, -1:, :])
            k_full, v_full = k, v

        L_total = k_full.shape[2]
        past = L_total - T
        scores = (q @ k_full.transpose(0, 1, 3, 2)) / np.sqrt(float(self.head_dim))
        # Strict causal mask: position `past + i` attends to `<= past + i`
        row_idx = np.arange(T)[:, None] + past
        col_idx = np.arange(L_total)[None, :]
        mask = np.where(col_idx <= row_idx, 0.0, -1e9).astype(np.float32)
        scores = scores + mask[None, None, :, :]
        m = np.max(scores, axis=-1, keepdims=True)
        attn = np.exp(scores - m)
        attn = attn / np.sum(attn, axis=-1, keepdims=True)
        ctx = (attn @ v_full).transpose(0, 2, 1, 3).reshape(B, T, self.dim)
        h = x + (ctx @ self.wo)
        ff = np.maximum(0.0, h @ self.w1) @ self.w2
        return FakeArray((h + ff).astype(np.float32))


class FakeModelArgs:
    def __init__(
        self,
        tie_word_embeddings: bool = True,
        final_logit_softcapping: Optional[float] = None,
        model_type: Optional[str] = "qwen3",
        logit_scale: Optional[float] = None,
        logits_scaling: Optional[float] = None,
    ) -> None:
        self.tie_word_embeddings = tie_word_embeddings
        self.final_logit_softcapping = final_logit_softcapping
        self.model_type = model_type
        self.logit_scale = logit_scale
        self.logits_scaling = logits_scaling


class FakeQwen3Model:
    """Realistic Qwen3 / Gemma2 fake model supporting tie_word_embeddings=True/False and softcapping."""

    def __init__(
        self,
        tie_word_embeddings: bool = True,
        final_logit_softcapping: Optional[float] = None,
        model_type: Optional[str] = "qwen3",
        logit_scale: Optional[float] = None,
        logits_scaling: Optional[float] = None,
        vocab_size: int = 128,
        seed: int = 7,
    ) -> None:
        self.args = FakeModelArgs(
            tie_word_embeddings=tie_word_embeddings,
            final_logit_softcapping=final_logit_softcapping,
            model_type=model_type,
            logit_scale=logit_scale,
            logits_scaling=logits_scaling,
        )
        self.model = FakeInnerTransformer(vocab_size=vocab_size, seed=seed)
        rng = np.random.default_rng(seed + 99)
        self._lm_head_w = (rng.standard_normal((self.model.dim, vocab_size)) * 0.35).astype(np.float32)
        self.lm_head_calls: List[int] = []  # number of projected positions per call
        self.full_model_calls: int = 0
        if not tie_word_embeddings:
            self.lm_head = self._lm_head_fn
        else:
            # Wrap as_linear so we can count exact projected positions
            orig_as_linear = self.model.embed_tokens.as_linear

            def tracked_as_linear(hidden: FakeArray) -> FakeArray:
                self.lm_head_calls.append(int(np.prod(hidden.shape[:-1])))
                return orig_as_linear(hidden)

            self.model.embed_tokens.as_linear = tracked_as_linear  # type: ignore[method-assign]

    def _lm_head_fn(self, hidden: FakeArray) -> FakeArray:
        self.lm_head_calls.append(int(np.prod(hidden.shape[:-1])))
        return FakeArray(hidden._data @ self._lm_head_w)

    def __call__(self, arr: FakeArray, cache: Any = None) -> FakeArray:
        self.full_model_calls += 1
        h = self.model(arr, cache=cache)
        if self.args.tie_word_embeddings:
            logits = self.model.embed_tokens.as_linear(h)
        else:
            logits = self._lm_head_fn(h)
        cap = self.args.final_logit_softcapping
        if cap is not None:
            logits = FakeArray((np.tanh(logits._data / cap) * cap).astype(np.float32))
        logit_scale = getattr(self, "logit_scale", getattr(self.args, "logit_scale", None))
        if logit_scale is not None:
            logits = FakeArray((logits._data * logit_scale).astype(np.float32))
        logits_scaling = getattr(self, "logits_scaling", getattr(self.args, "logits_scaling", None))
        if logits_scaling is not None:
            logits = FakeArray((logits._data / logits_scaling).astype(np.float32))
        return logits


class FakeTokenizer:
    """Deterministic char/byte-level tokenizer with controllable pad_token_id and strict prefixes."""

    def __init__(self, pad_token_id: Optional[int] = 15) -> None:
        self.pad_token_id = pad_token_id
        self._vocab: Dict[str, int] = {"<bos>": 1, "A": 2, "B": 3, "C": 4, "Yes": 5, "No": 6}
        self._next_id = 20

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        out: List[int] = [1] if add_special_tokens else []
        if text in ("Yes", "No", "A", "B", "C", "D", "E", "F", "G", "H"):
            tid = self._vocab.setdefault(text, self._next_id)
            if tid == self._next_id:
                self._next_id += 1
            return out + [tid]
        # Deterministic per-character token IDs so strict-prefix strings share exact prefix tokens
        for ch in text:
            tid = 20 + (ord(ch) % 95)
            out.append(tid)
        return out


@contextlib.contextmanager
def patched_fake_mlx(
    model: FakeQwen3Model,
    tokenizer: FakeTokenizer,
    cache_factory: Any = None,
    trim_counter: Optional[List[int]] = None,
):
    mx = FakeMx()
    if cache_factory is None:
        cache_factory = lambda _m: [FakeKVCache()]

    def can_trim_prompt_cache(cache: Any) -> bool:
        return bool(cache) and all(
            hasattr(c, "is_trimmable") and c.is_trimmable() for c in cache
        )

    def trim_prompt_cache(cache: Any, num_tokens: int) -> int:
        if trim_counter is not None:
            trim_counter.append(num_tokens)
        if num_tokens < 0:
            raise ValueError(f"Negative trim requested: {num_tokens}")
        if not can_trim_prompt_cache(cache):
            raise RuntimeError("trim_prompt_cache must not be called on non-trimmable cache")
        return min(c.trim(num_tokens) for c in cache)

    mlx_mod = types.ModuleType("mlx")
    mlx_core_mod = types.ModuleType("mlx.core")
    for attr in ("array", "float32", "int32", "eval", "logsumexp", "take_along_axis", "sum", "repeat"):
        setattr(mlx_core_mod, attr, getattr(mx, attr))
    mlx_mod.core = mlx_core_mod  # type: ignore[attr-defined]

    mlx_lm_mod = types.ModuleType("mlx_lm")
    mlx_lm_mod.load = lambda _src: (model, tokenizer)  # type: ignore[attr-defined]
    mlx_lm_models_mod = types.ModuleType("mlx_lm.models")
    mlx_lm_cache_mod = types.ModuleType("mlx_lm.models.cache")
    mlx_lm_cache_mod.KVCache = FakeKVCache  # type: ignore[attr-defined]
    mlx_lm_cache_mod.make_prompt_cache = cache_factory  # type: ignore[attr-defined]
    mlx_lm_cache_mod.can_trim_prompt_cache = can_trim_prompt_cache  # type: ignore[attr-defined]
    mlx_lm_cache_mod.trim_prompt_cache = trim_prompt_cache  # type: ignore[attr-defined]

    saved = {
        k: sys.modules.get(k)
        for k in ("mlx", "mlx.core", "mlx_lm", "mlx_lm.models", "mlx_lm.models.cache")
    }
    sys.modules["mlx"] = mlx_mod
    sys.modules["mlx.core"] = mlx_core_mod
    sys.modules["mlx_lm"] = mlx_lm_mod
    sys.modules["mlx_lm.models"] = mlx_lm_models_mod
    sys.modules["mlx_lm.models.cache"] = mlx_lm_cache_mod
    try:
        yield mx
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def reference_serial_logprob(model: FakeQwen3Model, mx: FakeMx, toks: List[int], start_pos: int) -> float:
    """Naive B=1 full-model log-likelihood sum without KV cache or batching."""
    if len(toks) <= 1 or start_pos >= len(toks):
        return 0.0
    logits = model(mx.array([toks[:-1]], dtype=mx.int32), cache=None)._data[0].astype(np.float64)
    total = 0.0
    for pos in range(max(1, start_pos), len(toks)):
        row = logits[pos - 1]
        m = float(np.max(row))
        lse = m + float(np.log(np.sum(np.exp(row - m))))
        total += float(row[toks[pos]]) - lse
    return total


class TestMlxOpenJevEngine(unittest.TestCase):
    def test_lcp_clamp_handles_strict_prefix_options(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True)
        tok = FakeTokenizer(pad_token_id=12)
        with patched_fake_mlx(model, tok) as mx:
            engine = OJ.MlxOpenJevEngine("fake/qwen3", "qwen3-fake")
            q = OJ.QuestionSpec(type="choice", options=["的", "的话", "的啊"], prefix="今天", suffix="")
            toks, lcp = engine._prepare_logprob_candidates("Context: 测试", q.options, q)
            min_len = min(len(t) for t in toks)
            self.assertLessEqual(lcp, min_len - 1)
            self.assertTrue(all(len(t[lcp:]) >= 1 for t in toks))

            # Compare against naive full-sequence logprob difference from lcp onwards
            captured: Dict[str, List[float]] = {}
            orig_fmt = engine._format_choice_result

            def cap_fmt(opts: List[str], rs: List[float], temp: float) -> Dict[str, Any]:
                captured["raw"] = list(rs)
                return orig_fmt(opts, rs, temp)

            engine._format_choice_result = cap_fmt  # type: ignore[method-assign]
            res = engine.score_choice_logprob("Context: 测试", q, 1.0)
            self.assertEqual(set(res["probabilities"].keys()), set(q.options))
            for opt_toks, got in zip(toks, captured["raw"]):
                ref = reference_serial_logprob(model, mx, opt_toks, lcp)
                self.assertLess(abs(got - ref), 1e-5)

    def test_batched_parity_tie_true_and_false_with_cache_reuse_and_sorting(self) -> None:
        for tie in (True, False):
            with self.subTest(tie_word_embeddings=tie):
                model = FakeQwen3Model(tie_word_embeddings=tie, seed=13 if tie else 29)
                tok = FakeTokenizer(pad_token_id=15)
                trim_calls: List[int] = []
                with patched_fake_mlx(model, tok, trim_counter=trim_calls) as mx:
                    engine = OJ.MlxOpenJevEngine("fake/qwen3", "qwen3-fake")
                    self.assertTrue(engine._can_slice_last_logit())

                    # Multi-question request intentionally ordered out-of-prefix-order to verify sorting
                    req = OJ.SystemOneRequest(
                        state="Page(docs): VoidInput\nContext: 我们正在优化缓存",
                        questions={
                            "q_long_b": OJ.QuestionSpec(
                                type="choice",
                                options=["一", "优化缓存方案", "优", "优劣对比测试"],
                                prefix="现在开始讨论",
                                suffix="的问题",
                            ),
                            "q_short_single": OJ.QuestionSpec(
                                type="choice",
                                options=["在", "再", "载"],
                                prefix="我们",
                                suffix="",
                            ),
                            "q_long_a": OJ.QuestionSpec(
                                type="choice",
                                options=["方法", "方案", "方式", "方"],
                                prefix="现在开始讨论优化",
                                suffix="的问题",
                            ),
                            "q_one_opt": OJ.QuestionSpec(
                                type="choice",
                                options=["确定"],
                                prefix="已经",
                                suffix="",
                            ),
                        },
                    )

                    # Spy on score_choice_logprob call order & raw scores
                    exec_order: List[str] = []
                    raw_by_prefix: Dict[Tuple[int, ...], List[float]] = {}
                    orig_score = engine.score_choice_logprob
                    orig_fmt = engine._format_choice_result

                    def spy_score(state: str, q: OJ.QuestionSpec, temp: float, **kw: Any) -> Dict[str, Any]:
                        if len(q.options) <= 1:
                            return orig_score(state, q, temp, **kw)
                        prep = kw.get("prepared")
                        toks, lcp = prep if prep is not None else engine._prepare_logprob_candidates(state, q.options, q)
                        exec_order.append(q.prefix or "")
                        cap: Dict[str, List[float]] = {}

                        def cap_fmt(opts: List[str], rs: List[float], t: float) -> Dict[str, Any]:
                            cap["raw"] = list(rs)
                            return orig_fmt(opts, rs, t)

                        engine._format_choice_result = cap_fmt  # type: ignore[method-assign]
                        try:
                            out = orig_score(state, q, temp, **kw)
                        finally:
                            engine._format_choice_result = orig_fmt  # type: ignore[method-assign]
                        raw_by_prefix[(tuple(toks[0][:lcp]), tuple(q.options))] = cap["raw"]
                        return out

                    engine.score_choice_logprob = spy_score  # type: ignore[method-assign]
                    evals_before = len(mx.eval_calls)
                    full_before = model.full_model_calls
                    res = engine.evaluate(req)
                    evals_after = len(mx.eval_calls)

                    # Output preserves original question key order
                    self.assertEqual(list(res["answers"].keys()), list(req.questions.keys()))
                    self.assertEqual(res["answers"]["q_one_opt"]["answer"], "确定")

                    # Execution order was sorted lexicographically by shared_prefix ("我们" < "现在开始讨论" < "现在开始讨论优化")
                    self.assertEqual(exec_order, ["我们", "现在开始讨论", "现在开始讨论优化"])
                    # Extension from "现在开始讨论" -> "现在开始讨论优化" must NEVER pass n<=0 to trim_prompt_cache
                    self.assertTrue(all(n > 0 for n in trim_calls))

                    # Last-token-only lm_head: prefix calls projected only 1 position each!
                    # (Total full_model_calls only happened on the 2 multi-token tail questions, not prefixes or 1-token tails!)
                    self.assertEqual(model.full_model_calls - full_before, 2)
                    self.assertEqual(model.lm_head_calls[0], 1)

                    # Check numerical parity (< 1e-5) for every option of every multi-option question
                    for qid in ("q_short_single", "q_long_b", "q_long_a"):
                        q = req.questions[qid]
                        toks, lcp = engine._prepare_logprob_candidates(req.state, q.options, q)
                        got_raw = raw_by_prefix[(tuple(toks[0][:lcp]), tuple(q.options))]
                        for opt_toks, got in zip(toks, got_raw):
                            ref = reference_serial_logprob(model, mx, opt_toks, lcp)
                            self.assertLess(abs(got - ref), 1e-5)

                    # Cached prefix cache must remain intact & unmutated at exact length of last shared_prefix
                    last_toks, last_lcp = engine._prepare_logprob_candidates(
                        req.state, req.questions["q_long_a"].options, req.questions["q_long_a"]
                    )
                    self.assertEqual(engine._cached_tokens, last_toks[0][:last_lcp])
                    self.assertEqual(engine._cached_cache[0].offset, last_lcp)

                    # Single-token tails (q_short_single) use 1 eval (first_lps), multi-token tails use 1 eval (first_lps + tail_sums)
                    # Total evals across 3 prefix prefills + 3 questions <= 6
                    self.assertLessEqual(evals_after - evals_before, 6)

                    # Re-running exact same single question hits exact prefix cache (0 prefix forward calls!)
                    inner_calls_before = len(model.model.calls)
                    full_before_hit = model.full_model_calls
                    res_repeat = engine.score_choice_logprob(req.state, req.questions["q_long_a"], 1.0)
                    self.assertEqual(res_repeat, res["answers"]["q_long_a"])
                    # Only 1 inner forward call for the batched tail, 0 for prefix!
                    self.assertEqual(len(model.model.calls) - inner_calls_before, 1)
                    self.assertEqual(model.full_model_calls - full_before_hit, 1)

    def test_exact_hit_extension_drop_zero_and_trim_drop_positive(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True)
        tok = FakeTokenizer(pad_token_id=None)
        trim_calls: List[int] = []
        with patched_fake_mlx(model, tok, trim_counter=trim_calls) as mx:
            engine = OJ.MlxOpenJevEngine("fake/qwen3", "qwen3-fake")
            self.assertEqual(engine._pad_token_id, 0)

            q1 = OJ.QuestionSpec(type="choice", options=["好吗", "号啊"], prefix="今天天气", suffix="呢")
            q2_ext = OJ.QuestionSpec(type="choice", options=["是吧", "试吧"], prefix="今天天气真好", suffix="啊")
            q3_short = OJ.QuestionSpec(type="choice", options=["了", "的"], prefix="今天", suffix="")

            r1 = engine.score_choice_logprob("Context: 测试", q1, 1.0)
            toks1, lcp1 = engine._prepare_logprob_candidates("Context: 测试", q1.options, q1)
            self.assertEqual(len(trim_calls), 0)

            # Extension: cached tokens are a strict prefix (drop == 0), so trim_prompt_cache must NOT be called
            r2 = engine.score_choice_logprob("Context: 测试", q2_ext, 1.0)
            self.assertEqual(len(trim_calls), 0)
            toks2, lcp2 = engine._prepare_logprob_candidates("Context: 测试", q2_ext.options, q2_ext)
            self.assertGreater(lcp2, lcp1)
            self.assertEqual(engine._cached_tokens, toks2[0][:lcp2])

            # Shorter prefix: drop > 0, trim_prompt_cache called with strictly positive drop
            r3 = engine.score_choice_logprob("Context: 测试", q3_short, 1.0)
            self.assertGreater(len(trim_calls), 0)
            self.assertTrue(all(n > 0 for n in trim_calls))
            self.assertIn(r1["answer"], q1.options)
            self.assertIn(r2["answer"], q2_ext.options)
            self.assertIn(r3["answer"], q3_short.options)

            # _eval_next_token_logits clears persistent cache cleanly when interleaved
            vals = engine._eval_next_token_logits([1, 20, 21], [2, 3])
            self.assertEqual(len(vals), 2)
            self.assertEqual(engine._cached_tokens, [])
            self.assertIsNone(engine._cached_cache)
            self.assertIsNone(engine._cached_last_logit)

    def test_gemma2_softcapping_and_non_kv_cache_fallbacks(self) -> None:
        # 1. Gemma2 final_logit_softcapping disables last-token slice & matches full-model reference
        gemma_model = FakeQwen3Model(tie_word_embeddings=True, final_logit_softcapping=30.0)
        tok = FakeTokenizer(pad_token_id=0)
        with patched_fake_mlx(gemma_model, tok) as mx:
            engine = OJ.MlxOpenJevEngine("fake/gemma2", "gemma2-fake")
            self.assertFalse(engine._can_slice_last_logit())
            q = OJ.QuestionSpec(type="choice", options=["方案A", "方式BC"], prefix="讨论", suffix="细节")
            toks, lcp = engine._prepare_logprob_candidates("Context: Gemma", q.options, q)
            cap: Dict[str, List[float]] = {}
            orig_fmt = engine._format_choice_result
            engine._format_choice_result = lambda opts, rs, t: (cap.setdefault("raw", list(rs)), orig_fmt(opts, rs, t))[1]
            engine.score_choice_logprob("Context: Gemma", q, 1.0)
            for opt_toks, got in zip(toks, cap["raw"]):
                self.assertLess(abs(got - reference_serial_logprob(gemma_model, mx, opt_toks, lcp)), 1e-5)

        # 1b. Non-slicable model shapes (VLM language_model, pipeline_size != 1, sharding_group)
        with patched_fake_mlx(FakeQwen3Model(tie_word_embeddings=True), tok):
            engine = OJ.MlxOpenJevEngine("fake/qwen3", "qwen3-fake")
            engine.model.model.language_model = object()
            self.assertFalse(engine._can_slice_last_logit())
            delattr(engine.model.model, "language_model")
            engine.model.model.pipeline_size = 2
            self.assertFalse(engine._can_slice_last_logit())
            engine.model.model.pipeline_size = 1
            engine.model.sharding_group = object()
            self.assertFalse(engine._can_slice_last_logit())

        # 2. RotatingKVCache triggers non-KVCache trimmable fallback cleanly
        rot_model = FakeQwen3Model(tie_word_embeddings=True)
        with patched_fake_mlx(rot_model, tok, cache_factory=lambda _m: [FakeRotatingKVCache(128)]) as mx:
            engine = OJ.MlxOpenJevEngine("fake/rot", "rot-fake")
            q = OJ.QuestionSpec(type="choice", options=["测试一", "测算二号"], prefix="正在", suffix="中")
            toks, lcp = engine._prepare_logprob_candidates("Context: Rot", q.options, q)
            cap = {}
            orig_fmt = engine._format_choice_result
            engine._format_choice_result = lambda opts, rs, t: (cap.setdefault("raw", list(rs)), orig_fmt(opts, rs, t))[1]
            engine.score_choice_logprob("Context: Rot", q, 1.0)
            for opt_toks, got in zip(toks, cap["raw"]):
                self.assertLess(abs(got - reference_serial_logprob(rot_model, mx, opt_toks, lcp)), 1e-5)
            self.assertEqual(engine._cached_tokens, toks[0][:lcp])

        # 3. ArraysCache (non-trimmable) falls back safely without crashing
        arr_model = FakeQwen3Model(tie_word_embeddings=False)
        with patched_fake_mlx(arr_model, tok, cache_factory=lambda _m: [FakeArraysCache()]) as mx:
            engine = OJ.MlxOpenJevEngine("fake/mamba", "mamba-fake")
            q = OJ.QuestionSpec(type="choice", options=["可以", "可能不行"], prefix="我们", suffix="")
            res = engine.score_choice_logprob("Context: Arr", q, 1.0)
            self.assertIn(res["answer"], q.options)

    def test_slice_last_logit_allowlist_and_scaling_guards(self) -> None:
        tok = FakeTokenizer(pad_token_id=0)
        for allowed_type in ("qwen2", "qwen3", "qwen3_moe", "llama", "mistral", "phi3"):
            with patched_fake_mlx(FakeQwen3Model(tie_word_embeddings=True, model_type=allowed_type), tok):
                engine = OJ.MlxOpenJevEngine(f"fake/{allowed_type}", allowed_type)
                self.assertTrue(engine._can_slice_last_logit())

        # Unknown / missing model_type and logit_scale / logits_scaling must fail closed to full self.model(...)
        cases: List[Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]] = [
            ("unknown_model_type", {"model_type": "cohere2"}, None),
            ("missing_model_type", {"model_type": None}, None),
            ("args_logit_scale", {"model_type": "qwen3", "logit_scale": 0.0625}, None),
            ("args_logits_scaling", {"model_type": "qwen3", "logits_scaling": 8.0}, None),
            ("model_logit_scale", {"model_type": "qwen3"}, {"logit_scale": 0.0625}),
            ("model_logits_scaling", {"model_type": "qwen3"}, {"logits_scaling": 8.0}),
        ]
        for label, model_kw, extra_model_attrs in cases:
            with self.subTest(case=label):
                m = FakeQwen3Model(tie_word_embeddings=True, **model_kw)
                if extra_model_attrs:
                    for k, v in extra_model_attrs.items():
                        setattr(m, k, v)
                with patched_fake_mlx(m, tok) as mx:
                    engine = OJ.MlxOpenJevEngine(f"fake/{label}", label)
                    self.assertFalse(engine._can_slice_last_logit())
                    q = OJ.QuestionSpec(type="choice", options=["方案A", "方式BC"], prefix="讨论", suffix="细节")
                    toks, lcp = engine._prepare_logprob_candidates("Context: Scale", q.options, q)
                    cap: Dict[str, List[float]] = {}
                    orig_fmt = engine._format_choice_result
                    engine._format_choice_result = lambda opts, rs, t: (
                        cap.setdefault("raw", list(rs)),
                        orig_fmt(opts, rs, t),
                    )[1]
                    full_before = m.full_model_calls
                    engine.score_choice_logprob("Context: Scale", q, 1.0)
                    # Prefix prefill (1) + batched multi-token tails (1) both went through full self.model(...)
                    self.assertEqual(m.full_model_calls - full_before, 2)
                    for opt_toks, got in zip(toks, cap["raw"]):
                        self.assertLess(abs(got - reference_serial_logprob(m, mx, opt_toks, lcp)), 1e-5)

    def test_rotating_kv_cache_overflow_skips_trim_rebuilds_and_matches_reference(self) -> None:
        rot_model = FakeQwen3Model(tie_word_embeddings=True)
        tok = FakeTokenizer(pad_token_id=0)
        q = OJ.QuestionSpec(
            type="choice",
            options=["一", "优化方案", "优秀", "优劣对比测试"],
            prefix="讨论",
            suffix="",
        )
        # First compute exact LCP length L so we can size RotatingKVCache with L < max_size <= L + n_feed
        with patched_fake_mlx(rot_model, tok):
            probe_engine = OJ.MlxOpenJevEngine("fake/rot-probe", "rot-probe")
            probe_toks, lcp = probe_engine._prepare_logprob_candidates("Context: RotOverflow", q.options, q)
            self.assertGreater(lcp, 0)
            self.assertEqual(len(probe_toks[0]) - lcp, 1)  # "一": single-token tail
            self.assertEqual(len(probe_toks[1]) - lcp - 1, 3)  # "优化方案": n_feed = 3
            self.assertEqual(len(probe_toks[2]) - lcp - 1, 1)  # "优秀": n_feed = 1
            self.assertEqual(len(probe_toks[3]) - lcp - 1, 5)  # "优劣对比测试": n_feed = 5

        max_size = lcp + 2  # L < max_size, L + 1 < max_size, but L + 3 >= max_size & L + 5 >= max_size
        created_caches: List[FakeRotatingKVCache] = []
        trim_calls: List[int] = []

        def make_overflow_cache(_m: Any) -> List[FakeRotatingKVCache]:
            c = FakeRotatingKVCache(max_size=max_size)
            created_caches.append(c)
            return [c]

        with patched_fake_mlx(rot_model, tok, cache_factory=make_overflow_cache, trim_counter=trim_calls) as mx:
            engine = OJ.MlxOpenJevEngine("fake/rot-overflow", "rot-overflow")
            cap: Dict[str, List[float]] = {}
            orig_fmt = engine._format_choice_result
            engine._format_choice_result = lambda opts, rs, t: (
                cap.setdefault("raw", list(rs)),
                orig_fmt(opts, rs, t),
            )[1]

            res = engine.score_choice_logprob("Context: RotOverflow", q, 1.0)
            self.assertEqual(set(res["probabilities"].keys()), set(q.options))
            # Overflowed caches (first & third) became non-trimmable, skipped trim_prompt_cache, and rebuilt!
            self.assertGreaterEqual(len(created_caches), 3)
            self.assertFalse(created_caches[0].is_trimmable())
            self.assertGreaterEqual(created_caches[0].offset, max_size)
            # Only the non-overflowing n_feed=1 option ("优秀") called trim_prompt_cache
            self.assertEqual(trim_calls, [1])
            # Final cached prefix cache was rebuilt cleanly to exact LCP length and remains trimmable
            self.assertIsNotNone(engine._cached_cache)
            self.assertEqual(engine._cached_tokens, probe_toks[0][:lcp])
            self.assertEqual(engine._cached_cache[0].offset, lcp)
            self.assertTrue(engine._cached_cache[0].is_trimmable())

            for opt_toks, got in zip(probe_toks, cap["raw"]):
                self.assertLess(abs(got - reference_serial_logprob(rot_model, mx, opt_toks, lcp)), 1e-5)

    def test_mid_request_cancellation_leaves_cache_consistent(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True)
        tok = FakeTokenizer(pad_token_id=0)
        with patched_fake_mlx(model, tok) as mx:
            engine = OJ.MlxOpenJevEngine("fake/qwen3", "qwen3-fake")
            cancel = threading.Event()

            # Inject cancellation inside prefix forward to verify cache resets cleanly on failure/abort
            orig_forward_last = engine._forward_last_logit
            calls = 0

            def cancelling_forward_last(arr: Any, cache: Any = None) -> Any:
                nonlocal calls
                calls += 1
                res = orig_forward_last(arr, cache=cache)
                if calls == 1:
                    cancel.set()
                return res

            engine._forward_last_logit = cancelling_forward_last  # type: ignore[method-assign]
            req = OJ.SystemOneRequest(
                state="Context: 取消测试",
                questions={
                    "q0": OJ.QuestionSpec(type="choice", options=["方案", "方法"], prefix="优化", suffix="设计"),
                    "q1": OJ.QuestionSpec(type="choice", options=["正确", "准确"], prefix="验证结果", suffix=""),
                },
            )
            with self.assertRaises(OJ.RequestCancelledError):
                engine.evaluate(req, cancel_event=cancel)

            # Prefix prefill finished cleanly before the post-prefill cancel check, so cache is consistent
            self.assertIsNotNone(engine._cached_cache)
            self.assertIsNotNone(engine._cached_last_logit)
            self.assertEqual(engine._cached_cache[0].offset, len(engine._cached_tokens))

            # Subsequent uncancelled request works cleanly with zero corruption
            res = engine.evaluate(req)
            self.assertEqual(set(res["answers"].keys()), {"q0", "q1"})


class _SlowFakeEngine(OJ.BaseOpenJevEngine):
    """Thread-safe fake engine for FastAPI async disconnect & clause_id cancellation tests."""

    backend_name = "slow-fake"

    def __init__(self) -> None:
        super().__init__(model_name="slow-fake", default_mode="logprob")
        self.started_q = threading.Event()
        self.cancelled_calls: List[str] = []
        self.completed_calls: List[str] = []

    def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
        return [1] + [ord(c) % 100 + 10 for c in text]

    def _eval_next_token_logits(self, tokens: List[int], token_ids: List[int]) -> List[float]:
        return [0.0 for _ in token_ids]

    def score_choice_logprob(
        self,
        state: str,
        q: OJ.QuestionSpec,
        temperature: float,
        cancel_event: Optional[threading.Event] = None,
        prepared: Optional[tuple[List[List[int]], int]] = None,
    ) -> Dict[str, Any]:
        self.started_q.set()
        # Simulate prefix prefill then check cancel_event before tail scoring
        for _ in range(15):
            if cancel_event is not None and cancel_event.is_set():
                self.cancelled_calls.append(state)
                raise OJ.RequestCancelledError("cancelled in fake engine")
            time.sleep(0.02)
        self.completed_calls.append(state)
        return {
            "type": "choice",
            "answer": q.options[0],
            "confidence": 0.9,
            "probabilities": {opt: (0.9 if i == 0 else 0.1 / max(1, len(q.options) - 1)) for i, opt in enumerate(q.options)},
        }


class TestFastApiCancellation(unittest.TestCase):
    @staticmethod
    async def _post_json(
        port: int,
        body: Dict[str, Any],
        disconnect_after: Optional[float] = None,
        origin: Optional[str] = None,
    ) -> Tuple[Optional[int], bytes, bytes]:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        payload = json.dumps(body).encode("utf-8")
        origin_hdr = f"Origin: {origin}\r\n" if origin else ""
        req_bytes = (
            f"POST /v1/systemone HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(payload)}\r\n"
            f"{origin_hdr}"
            f"Connection: close\r\n\r\n"
        ).encode("ascii") + payload
        writer.write(req_bytes)
        await writer.drain()
        if disconnect_after is not None:
            await asyncio.sleep(disconnect_after)
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
            return None, b"", b""
        raw = await reader.read()
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        head, _, body_bytes = raw.partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        status_code = int(status_line.split()[1])
        return status_code, body_bytes, head

    @staticmethod
    @contextlib.asynccontextmanager
    async def _serve_engine(engine: OJ.BaseOpenJevEngine) -> Any:
        import uvicorn

        app = OJ.create_app(engine, quiet=True)
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
        server = uvicorn.Server(config)
        serve_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            yield server.servers[0].sockets[0].getsockname()[1]
        finally:
            server.should_exit = True
            await serve_task

    def test_clause_id_superseding_and_client_disconnect(self) -> None:
        engine = _SlowFakeEngine()

        async def run_scenario() -> None:
            async with self._serve_engine(engine) as port:
                # 1. Same clause_id supersedes older in-flight request (499), while distinct clause_id completes (200)
                body_a1 = {
                    "clause_id": "clause-A",
                    "state": "old-A",
                    "questions": {"q0": {"type": "choice", "options": ["a", "b"], "prefix": "p", "suffix": "s"}},
                }
                body_b1 = {
                    "clause_id": "clause-B",
                    "state": "keep-B",
                    "questions": {"q0": {"type": "choice", "options": ["c", "d"], "prefix": "p", "suffix": "s"}},
                }
                body_a2 = {
                    "clause_id": "clause-A",
                    "state": "new-A",
                    "questions": {"q0": {"type": "choice", "options": ["e", "f"], "prefix": "p", "suffix": "s"}},
                }

                t_a1 = asyncio.create_task(self._post_json(port, body_a1))
                await asyncio.sleep(0.05)  # let old-A enter engine
                t_b1 = asyncio.create_task(self._post_json(port, body_b1, origin="http://localhost:3000"))
                await asyncio.sleep(0.02)
                t_a2 = asyncio.create_task(self._post_json(port, body_a2))

                (st_a1, _, _), (st_b1, b_b1, head_b1), (st_a2, b_a2, _) = await asyncio.gather(t_a1, t_b1, t_a2)
                self.assertEqual(st_a1, 499)
                self.assertEqual(st_b1, 200)
                self.assertEqual(st_a2, 200)
                self.assertIn(b"access-control-allow-private-network: true", head_b1.lower())
                self.assertEqual(json.loads(b_b1.decode())["answers"]["q0"]["answer"], "c")
                self.assertEqual(json.loads(b_a2.decode())["answers"]["q0"]["answer"], "e")
                self.assertIn("old-A", engine.cancelled_calls)
                self.assertNotIn("keep-B", engine.cancelled_calls)

                # 2. Client socket disconnect triggers request.is_disconnected() and cancels worker cleanly
                engine.cancelled_calls.clear()
                body_disc = {
                    "clause_id": "clause-disc",
                    "state": "disconnect-me",
                    "questions": {"q0": {"type": "choice", "options": ["x", "y"], "prefix": "p", "suffix": "s"}},
                }
                await self._post_json(port, body_disc, disconnect_after=0.05)
                await asyncio.sleep(0.15)
                self.assertIn("disconnect-me", engine.cancelled_calls)

                # 3. Waiting on engine.lock bails out quickly (<0.15s) when superseded by newer same-clause_id request
                engine.cancelled_calls.clear()
                engine.completed_calls.clear()
                body_hold = {
                    "clause_id": "clause-hold",
                    "state": "hold-lock",
                    "questions": {"q0": {"type": "choice", "options": ["h1", "h2"], "prefix": "p", "suffix": "s"}},
                }
                body_wait_old = {
                    "clause_id": "clause-wait",
                    "state": "wait-old",
                    "questions": {"q0": {"type": "choice", "options": ["w1", "w2"], "prefix": "p", "suffix": "s"}},
                }
                body_wait_new = {
                    "clause_id": "clause-wait",
                    "state": "wait-new",
                    "questions": {"q0": {"type": "choice", "options": ["w3", "w4"], "prefix": "p", "suffix": "s"}},
                }
                t_hold = asyncio.create_task(self._post_json(port, body_hold))
                await asyncio.sleep(0.05)  # hold-lock now holds engine.lock
                t0_wait = time.perf_counter()
                t_w1 = asyncio.create_task(self._post_json(port, body_wait_old))
                await asyncio.sleep(0.03)  # wait-old is blocked polling engine.lock
                t_w2 = asyncio.create_task(self._post_json(port, body_wait_new))
                st_w1, _, _ = await t_w1
                wait_bail_sec = time.perf_counter() - t0_wait
                self.assertEqual(st_w1, 499)
                self.assertLess(wait_bail_sec, 0.25)
                st_hold, _, _ = await t_hold
                st_w2, b_w2, _ = await t_w2
                self.assertEqual(st_hold, 200)
                self.assertEqual(st_w2, 200)
                self.assertEqual(json.loads(b_w2.decode())["answers"]["q0"]["answer"], "w3")
                self.assertNotIn("wait-old", engine.completed_calls)

        asyncio.run(run_scenario())

    def test_watch_disconnect_exception_sets_cancel_without_500(self) -> None:
        from fastapi import Request

        class _FinishWithoutCancelCheckEngine(_SlowFakeEngine):
            def __init__(self) -> None:
                super().__init__()
                self.entered = threading.Event()
                self.saw_cancel_event: Optional[bool] = None

            def score_choice_logprob(
                self,
                state: str,
                q: OJ.QuestionSpec,
                temperature: float,
                cancel_event: Optional[threading.Event] = None,
                prepared: Optional[tuple[List[List[int]], int]] = None,
            ) -> Dict[str, Any]:
                self.entered.set()
                # Wait until watch_disconnect hits the failing is_disconnected() poll and sets cancel_event
                self.saw_cancel_event = bool(cancel_event is not None and cancel_event.wait(timeout=1.0))
                return {
                    "type": "choice",
                    "answer": q.options[0],
                    "confidence": 0.9,
                    "probabilities": {opt: (0.9 if i == 0 else 0.1) for i, opt in enumerate(q.options)},
                }

        async def post_with_probe_error(
            engine: OJ.BaseOpenJevEngine,
            entered_event: threading.Event,
            body: Dict[str, Any],
        ) -> Tuple[Optional[int], bytes]:
            async def raise_once_entered(_req: Any) -> bool:
                if not entered_event.is_set():
                    return False
                raise RuntimeError("probe failure")

            async with self._serve_engine(engine) as port:
                with patch.object(Request, "is_disconnected", new=raise_once_entered):
                    st, resp_body, _ = await self._post_json(port, body)
                    return st, resp_body

        async def run_scenario() -> None:
            # 1. Cancellable engine observes cancel_event set and returns 499 (never 500)
            slow_engine = _SlowFakeEngine()
            st_499, body_499 = await post_with_probe_error(
                slow_engine,
                slow_engine.started_q,
                {
                    "clause_id": "clause-err-499",
                    "state": "err-499",
                    "questions": {"q0": {"type": "choice", "options": ["a", "b"], "prefix": "p", "suffix": "s"}},
                },
            )
            self.assertEqual(st_499, 499)
            self.assertEqual(json.loads(body_499.decode()), {"cancelled": True})
            self.assertIn("err-499", slow_engine.cancelled_calls)

            # 2. Already-finishing response returns 200 (never 500 from finally: await watcher)
            finishing_engine = _FinishWithoutCancelCheckEngine()
            st_200, body_200 = await post_with_probe_error(
                finishing_engine,
                finishing_engine.entered,
                {
                    "clause_id": "clause-err-200",
                    "state": "err-200",
                    "questions": {"q0": {"type": "choice", "options": ["x", "y"], "prefix": "p", "suffix": "s"}},
                },
            )
            self.assertEqual(st_200, 200)
            self.assertTrue(finishing_engine.saw_cancel_event)
            self.assertEqual(json.loads(body_200.decode())["answers"]["q0"]["answer"], "x")

        asyncio.run(run_scenario())


class JoinWithNaturalSpacePunctTests(unittest.TestCase):
    """Ensure join_with_natural_space and _prepare_logprob_candidates preserve boundary spaces properly."""

    def test_punct_right_spacing_with_suffix_had_space(self) -> None:
        self.assertEqual(
            OJ.join_with_natural_space("检查 decoder", ".", "And", suffix_had_space=True),
            "检查 decoder. And",
        )
        self.assertEqual(
            OJ.join_with_natural_space("openjev-server", ".", "py", suffix_had_space=False),
            "openjev-server.py",
        )
        self.assertEqual(
            OJ.join_with_natural_space("localhost", ":", "8765", suffix_had_space=False),
            "localhost:8765",
        )
        self.assertEqual(
            OJ.join_with_natural_space("检查 decoder", "。", "像现在", suffix_had_space=False),
            "检查 decoder。像现在",
        )
        self.assertEqual(
            OJ.join_with_natural_space("检查 decoder", "。", "And", suffix_had_space=True),
            "检查 decoder。And",
        )
        self.assertEqual(
            OJ.join_with_natural_space("用", "(", "OpenJev", prefix_had_space=True),
            "用 (OpenJev",
        )
        self.assertEqual(
            OJ.join_with_natural_space("用", "（", "OpenJev", prefix_had_space=True),
            "用（OpenJev",
        )

    def test_glued_ascii_boundary_spacing_v0_10_11(self) -> None:
        # Glued left: "这个值是 fal" + ("se" / "色") + "的" -> "这个值是 false 的" vs "这个值是 fal 色的"
        self.assertEqual(
            OJ.join_with_natural_space("这个值是 fal", "se", "的", glue_left=True),
            "这个值是 false 的",
        )
        self.assertEqual(
            OJ.join_with_natural_space("这个值是 fal", "色", "的", glue_left=True),
            "这个值是 fal 色的",
        )
        # Standalone English + Chinese: "jev" + ("的" / "de") -> "jev 的" vs "jevde"
        self.assertEqual(
            OJ.join_with_natural_space("jev", "的", "", glue_left=True),
            "jev 的",
        )
        self.assertEqual(
            OJ.join_with_natural_space("jev", "de", "", glue_left=True),
            "jevde",
        )
        # Both-sides mid-word insertion: "fa" + "l" + "se" -> "false"
        self.assertEqual(
            OJ.join_with_natural_space("fa", "l", "se", glue_left=True, glue_right=True),
            "false",
        )
        # Backward compatibility: default flags still join ASCII with natural space
        self.assertEqual(
            OJ.join_with_natural_space("hello", "world", ""),
            "hello world",
        )

        class _TokFakeEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-model", n_ctx=512)

            def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
                base = [1] if add_bos else []
                return base + [ord(ch) for ch in text]

        eng = _TokFakeEngine()
        q = OJ.QuestionSpec(
            options=["色", "se"],
            prefix="这个值是 fal",
            suffix="的",
            glueLeft=True,
            glueRight=False,
        )
        toks, _ = eng._prepare_logprob_candidates("Left: 这个值是 fal\nSentence: [seg-0] 的", ["色", "se"], q)
        decoded = ["".join(chr(t) for t in seq[1:]) for seq in toks]
        self.assertTrue(decoded[0].endswith("这个值是 fal 色的"))
        self.assertTrue(decoded[1].endswith("这个值是 false 的"))

        # Normal React是 / AI是 (glueLeft=False) NEVER concatenate "ReactUI" / "AIUI"
        q_react = OJ.QuestionSpec(options=["是", "UI"], prefix="React ", suffix="", glueLeft=False, glueRight=False)
        toks_react, _ = eng._prepare_logprob_candidates("Sentence: React [seg-0]", ["是", "UI"], q_react)
        decoded_react = ["".join(chr(t) for t in seq[1:]) for seq in toks_react]
        self.assertTrue(decoded_react[0].endswith("React 是"))
        self.assertTrue(decoded_react[1].endswith("React UI"))
        self.assertFalse(any("ReactUI" in s for s in decoded_react))


class SurprisalTriageTests(unittest.TestCase):
    """Ensure Stage-1 BPE CJK-length normalization prevents merged tokens from starving real typos."""

    def test_merged_multi_char_bpe_token_does_not_starve_single_char_typos(self) -> None:
        class _TriageFakeEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-model", n_ctx=512)
                self.scored_qids: List[str] = []

            def _audit_spans_surprisal(
                self,
                full_prompt: str,
                span_char_ranges: List[Tuple[int, int]],
                cancel_event: Optional[threading.Event] = None,
            ) -> Optional[List[float]]:
                # Simulate BPE tokens over "我们现在开会讨轮这个技述方案":
                # tok[1]="我们现在"(10.41, 4 CJK chars), tok[2]="开会"(9.48, 2 chars),
                # tok[3]="讨"(10.44), tok[4]="轮"(20.19), tok[5]="这个"(9.38, 2 chars),
                # tok[6]="技"(9.02), tok[7]="述"(8.19), tok[8]="方案"(3.63, 2 chars)
                header_len = full_prompt.index("我们")
                tok_pieces = ["header", "我们现在", "开会", "讨", "轮", "这个", "技", "述", "方案"]
                raw_surps = [0.0, 10.41, 9.48, 10.44, 20.19, 9.38, 9.02, 8.19, 3.63]
                tok_ranges: List[Tuple[int, int]] = [(0, header_len)]
                cur = header_len
                for piece in tok_pieces[1:]:
                    tok_ranges.append((cur, cur + len(piece)))
                    cur += len(piece)
                norm_surp = [0.0]
                for i in range(1, len(tok_pieces)):
                    norm_surp.append(self._normalize_token_surprisal(raw_surps[i], tok_pieces[i]))
                return self._compute_span_suspicions(
                    1, len(tok_pieces), tok_ranges, span_char_ranges, norm_surp
                )

            def _prepare_logprob_candidates(
                self, state: str, options: List[str], q: OJ.QuestionSpec
            ) -> Tuple[List[List[int]], int]:
                return [[ord(ch) for ch in o] for o in options], 0

            def score_choice_logprob(
                self,
                state: str,
                q: OJ.QuestionSpec,
                temperature: float,
                cancel_event: Optional[threading.Event] = None,
                prepared: Optional[Any] = None,
            ) -> Dict[str, Any]:
                self.scored_qids.append(q.current or "")
                fixed = {"讨轮": "讨论", "技述": "技术"}.get(q.current or "", q.options[-1])
                return {
                    "type": "choice",
                    "answer": fixed,
                    "confidence": 0.99,
                    "probabilities": {fixed: 0.99, (q.current or ""): 0.01},
                }

        eng = _TriageFakeEngine()
        # Even under the tight 4-slot budget, normalized "我们现在"/"开会" must not starve "讨轮"/"技述".
        eng.MAX_TRIAGE_SLOTS = 4
        req = OJ.SystemOneRequest(
            state="Page(design): doc\nSentence: 我们现在开会讨轮这个技述方案",
            questions={
                "seg-0": OJ.QuestionSpec(options=["我们", "握门"], prefix="", suffix="现在开会讨轮这个技述方案", current="我们"),
                "seg-1": OJ.QuestionSpec(options=["现在", "线在"], prefix="我们", suffix="开会讨轮这个技述方案", current="现在"),
                "seg-2": OJ.QuestionSpec(options=["开会", "开回"], prefix="我们现在", suffix="讨轮这个技述方案", current="开会"),
                "seg-3": OJ.QuestionSpec(options=["讨轮", "讨论"], prefix="我们现在开会", suffix="这个技述方案", current="讨轮"),
                "seg-4": OJ.QuestionSpec(options=["这个", "遮格"], prefix="我们现在开会讨轮", suffix="技述方案", current="这个"),
                "seg-5": OJ.QuestionSpec(options=["技述", "技术"], prefix="我们现在开会讨轮这个", suffix="方案", current="技述"),
                "seg-6": OJ.QuestionSpec(options=["方案", "仿按"], prefix="我们现在开会讨轮这个技述", suffix="", current="方案"),
            },
        )
        res = eng.evaluate(req)
        self.assertEqual(res["answers"]["seg-3"]["answer"], "讨论")
        self.assertEqual(res["answers"]["seg-5"]["answer"], "技术")
        self.assertIn("技述", eng.scored_qids)
        self.assertNotIn("我们", eng.scored_qids)
        self.assertNotIn("现在", eng.scored_qids)

    def test_merged_two_char_homophone_typo_stays_above_min_suspicion(self) -> None:
        class _TwoCharHomophoneEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-model", n_ctx=512)
                self.scored_qids: List[str] = []

            def _audit_spans_surprisal(
                self,
                full_prompt: str,
                span_char_ranges: List[Tuple[int, int]],
                cancel_event: Optional[threading.Event] = None,
            ) -> Optional[List[float]]:
                # Merged 2-char real-word typo "权力" (raw=12.0) followed by fluent "问题" (raw=3.6).
                # Linear /2 would give 12.0/2 + 0.5*(3.6/2) = 6.9 < MIN_SLOT_SUSPICION (7.2), dropping it!
                # sqrt(2) gives ~8.49 + 1.27 = 9.76 >= 7.2 so it stays triaged.
                header_len = full_prompt.index("我们")
                tok_pieces = ["header", "我们", "需要", "保护", "权力", "问题"]
                raw_surps = [0.0, 2.0, 9.0, 9.2, 12.0, 3.6]
                tok_ranges: List[Tuple[int, int]] = [(0, header_len)]
                cur = header_len
                for piece in tok_pieces[1:]:
                    tok_ranges.append((cur, cur + len(piece)))
                    cur += len(piece)
                norm_surp = [0.0] + [
                    self._normalize_token_surprisal(raw_surps[i], tok_pieces[i])
                    for i in range(1, len(tok_pieces))
                ]
                return self._compute_span_suspicions(
                    1, len(tok_pieces), tok_ranges, span_char_ranges, norm_surp
                )

            def _prepare_logprob_candidates(
                self, state: str, options: List[str], q: OJ.QuestionSpec
            ) -> Tuple[List[List[int]], int]:
                return [[ord(ch) for ch in o] for o in options], 0

            def score_choice_logprob(
                self,
                state: str,
                q: OJ.QuestionSpec,
                temperature: float,
                cancel_event: Optional[threading.Event] = None,
                prepared: Optional[Any] = None,
            ) -> Dict[str, Any]:
                self.scored_qids.append(q.current or "")
                fixed = "权利" if q.current == "权力" else (q.current or q.options[0])
                return {
                    "type": "choice",
                    "answer": fixed,
                    "confidence": 0.98,
                    "probabilities": {fixed: 0.98, (q.current or ""): 0.02},
                }

        eng = _TwoCharHomophoneEngine()
        eng.MAX_TRIAGE_SLOTS = 2
        req = OJ.SystemOneRequest(
            state="Sentence: 我们需要保护权力问题",
            questions={
                "seg-0": OJ.QuestionSpec(options=["我们", "我门"], prefix="", suffix="需要保护权力问题", current="我们"),
                "seg-1": OJ.QuestionSpec(options=["需要", "虚要"], prefix="我们", suffix="保护权力问题", current="需要"),
                "seg-2": OJ.QuestionSpec(options=["保护", "宝护"], prefix="我们需要", suffix="权力问题", current="保护"),
                "seg-3": OJ.QuestionSpec(options=["权力", "权利"], prefix="我们需要保护", suffix="问题", current="权力"),
                "seg-4": OJ.QuestionSpec(options=["问题", "问提"], prefix="我们需要保护权力", suffix="", current="问题"),
            },
        )
        res = eng.evaluate(req)
        self.assertIn("权力", eng.scored_qids)
        self.assertEqual(res["answers"]["seg-3"]["answer"], "权利")

    def test_overflow_high_suspicion_items_never_emit_fake_092_settled_confirmation(self) -> None:
        class _OverflowAuditEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-overflow", n_ctx=512, triage_enabled=True)
                self.MAX_TRIAGE_SLOTS = 2
                self.MAX_TRIAGE_SPANS = 1
                self.MAX_TRIAGE_TOTAL = 3
                self.scored_qids: List[str] = []

            def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
                return ([1] if add_bos else []) + [100 + ord(c) for c in text]

            def _tokenize_with_char_offsets(self, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
                return self._tokenize(text, add_bos=True), [(0, 0)] + [(i, i + 1) for i in range(len(text))]

            def _audit_spans_surprisal(
                self, full_prompt: str, span_char_ranges: List[Tuple[int, int]], cancel_event: Any = None
            ) -> Optional[List[float]]:
                # Assign high surprisal to slots seg-0..seg-2 + span:0..2, low surprisal to seg-3
                out: List[float] = []
                for s, e in span_char_ranges:
                    sub = full_prompt[s:e]
                    out.append(1.8 if sub == "好啊" else 13.5)
                return out

            def _prepare_logprob_candidates(self, state: str, options: List[str], q: OJ.QuestionSpec):
                return [[ord(ch) for ch in o] for o in options], 0

            def _score_choice_sequences(self, tokenized_opts, lcp, has_syllables, cancel_event=None):
                return [-1.0 - 0.1 * i for i in range(len(tokenized_opts))], [{} for _ in tokenized_opts]

        eng = _OverflowAuditEngine()
        req = OJ.SystemOneRequest(
            state="Sentence: 甲乙丙好啊丁",
            questions={
                "seg-0": OJ.QuestionSpec(options=["甲", "假"], prefix="", suffix="乙丙好啊丁", current="甲"),
                "seg-1": OJ.QuestionSpec(options=["乙", "以"], prefix="甲", suffix="丙好啊丁", current="乙"),
                "seg-2": OJ.QuestionSpec(options=["丙", "饼"], prefix="甲乙", suffix="好啊丁", current="丙"),
                "seg-3": OJ.QuestionSpec(options=["好啊", "号啊"], prefix="甲乙丙", suffix="丁", current="好啊"),
                "seg-4": OJ.QuestionSpec(options=["丁", "顶"], prefix="甲乙丙好啊", suffix="", current="丁"),
                "span:0..2": OJ.QuestionSpec(options=["甲乙丙", "假以饼"], prefix="", suffix="好啊丁", current="甲乙丙"),
                "span:1..4": OJ.QuestionSpec(options=["乙丙好啊丁", "以饼好啊顶"], prefix="甲", suffix="", current="乙丙好啊丁"),
            },
        )
        res = eng.evaluate(req)
        ans = res["answers"]
        # Healthy low-suspicion overflow slot `seg-3` IS settled at 0.92
        self.assertIn("seg-3", ans)
        self.assertEqual(ans["seg-3"]["confidence"], 0.92)
        # Kept top-2 slots (`seg-0`, `seg-1`) + top-1 span (`span:0..2`) exhaust triage budget;
        # all high-suspicion overflow items MUST be omitted cleanly rather than getting fake 0.92!
        for qid in ("seg-2", "seg-4", "span:1..4"):
            self.assertNotIn(qid, ans)


class UniqueCharFakeTokenizer(FakeTokenizer):
    """FakeTokenizer with collision-free char<->tid mapping and `decode()` for span beam tests."""

    def __init__(self, initial_chars: str = "", pad_token_id: Optional[int] = 0) -> None:
        super().__init__(pad_token_id=pad_token_id)
        self._id_to_char: Dict[int, str] = {}
        self._char_to_id: Dict[str, int] = {}
        for ch in initial_chars:
            self._alloc_char(ch)

    def _alloc_char(self, ch: str) -> int:
        if ch in self._char_to_id:
            return self._char_to_id[ch]
        tid = self._next_id
        self._next_id += 1
        self._char_to_id[ch] = tid
        self._id_to_char[tid] = ch
        return tid

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        out: List[int] = [1] if add_special_tokens else []
        if text in ("Yes", "No", "A", "B", "C", "D", "E", "F", "G", "H"):
            tid = self._vocab.setdefault(text, self._next_id)
            if tid == self._next_id:
                self._next_id += 1
            return out + [tid]
        return out + [self._alloc_char(ch) for ch in text]

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return "".join(self._id_to_char.get(int(t), "") for t in ids)


class TestSpanBeamSearch(unittest.TestCase):
    def test_trim_suffix_for_scoring_bounds_cjk_and_snaps_ascii_words(self) -> None:
        self.assertEqual(OJ.BaseOpenJevEngine._trim_suffix_for_scoring("", 24), "")
        cjk_long = "，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。"
        trimmed = OJ.BaseOpenJevEngine._trim_suffix_for_scoring(cjk_long, max_units=24)
        self.assertEqual(trimmed, "，汗滴禾下土，谁知盘中餐")
        ascii_edge = "a123456789012345678901 middleword tail"
        snapped = OJ.BaseOpenJevEngine._trim_suffix_for_scoring(ascii_edge, max_units=24)
        self.assertTrue(snapped.endswith("middleword") or not snapped.endswith("midd"))
        self.assertEqual(OJ.BaseOpenJevEngine._trim_suffix_for_scoring("你" + "x" * 40, max_units=24), "你")
        self.assertEqual(OJ.BaseOpenJevEngine._trim_suffix_for_scoring("你a你" + "x" * 40, max_units=24), "你a你")

    def test_high_nll_span_triggers_mlx_beam_and_incremental_merge_matches_full_rescore(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True, vocab_size=256, seed=11)
        tok = UniqueCharFakeTokenizer("用户输入：，出何日当务处合锄禾", pad_token_id=0)
        # Boost logprobs for target span "锄禾" so both beam search and full rescore strongly prefer it,
        # while forcing "出何"/"处合" to share LCP prefix > base LCP (exercising shared_delta bridge!).
        target_tids = [tok.encode(ch, add_special_tokens=False)[0] for ch in "锄禾"]
        # Seed weak initial options that share first char "出" so lcp_init > lcp_all!
        opts = ["出何", "出合"]
        syls = [["出", "处", "锄"], ["何", "合", "禾"]]
        q = OJ.QuestionSpec(
            type="choice",
            options=opts,
            prefix="",
            suffix="，风",
            current="出何",
            syllables=syls,
        )
        with patched_fake_mlx(model, tok):
            eng = OJ.MlxOpenJevEngine("fake/qwen3-beam", "qwen3-beam")
            orig_forward_all = eng._forward_all_logits
            orig_forward_last = eng._forward_last_logit
            orig_forward_batch_last = eng._forward_batch_last_logit
            measure_calls = 0
            orig_measure = eng._measure_mlx_option_token_lps

            def spy_measure(*args: Any, **kwargs: Any):
                nonlocal measure_calls
                measure_calls += 1
                return orig_measure(*args, **kwargs)

            def boosted_logits(logits: FakeArray) -> FakeArray:
                arr = logits._data.copy()
                # Make target chars '锄','禾' strongly probable everywhere, keeping '出','何','合' high NLL
                arr[..., target_tids[0]] += 14.0
                arr[..., target_tids[1]] += 14.0
                return FakeArray(arr)

            eng._forward_all_logits = lambda x, cache=None: boosted_logits(orig_forward_all(x, cache=cache))  # type: ignore[method-assign]
            eng._forward_last_logit = lambda x, cache=None: boosted_logits(orig_forward_last(x, cache=cache))  # type: ignore[method-assign]
            eng._forward_batch_last_logit = lambda x, cache=None: boosted_logits(orig_forward_batch_last(x, cache=cache))  # type: ignore[method-assign]
            eng._measure_mlx_option_token_lps = spy_measure  # type: ignore[method-assign]

            res_inc = eng.score_choice_logprob("Context: 诗", q, 1.0)
            self.assertEqual(res_inc["answer"], "锄禾")
            self.assertGreater(res_inc["confidence"], 0.99)
            # In res_inc, initial options ["出何", "出合"] shared prefix token '出' (s_start < lcp_init -> 1 initial trace);
            # resetting counter before q_full (options include "锄禾", so s_start == lcp -> 0 extra re-projections!).
            measure_calls = 0

            # Verify exact parity against scoring the augmented candidate set from scratch with _allow_beam=False
            q_full = OJ.QuestionSpec(
                type="choice",
                options=list(res_inc["probabilities"].keys()),
                prefix=q.prefix,
                suffix=q.suffix,
                current=q.current,
                syllables=syls,
            )
            res_ref = eng.score_choice_logprob("Context: 诗", q_full, 1.0, _allow_beam=False)
            self.assertEqual(measure_calls, 0)
            self.assertEqual(res_inc["answer"], res_ref["answer"])
            for k, v in res_ref["probabilities"].items():
                self.assertLess(abs(res_inc["probabilities"][k] - v), 1e-4)

    def test_header_drop_mismatch_falls_back_to_full_rescore_exact_parity(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True, vocab_size=256, seed=23)
        tok = UniqueCharFakeTokenizer("用户输入：，今天金尽添文", pad_token_id=0)
        # BPE-like 1-token vs 2-token split at n_ctx=136 (max_tokens=128) where initial options
        # keep the long context header while beam candidate "尽添" drops it to "用户输入：".
        orig_encode = tok.encode
        t_jin_tok = tok._alloc_char("今")
        t_kim_tok = tok._alloc_char("金")
        t_jin2_tok = tok._alloc_char("尽")
        t_tian2_tok = tok._alloc_char("添")

        def bpe_encode(text: str, add_special_tokens: bool = True) -> List[int]:
            toks = orig_encode(text, add_special_tokens=add_special_tokens)
            # Collapse 2-char "今天"/"金天" -> single token so initial opts fit 128 tokens, while "尽添" stays 2 tokens (129 > 128)
            jin_ch, tian_ch = tok._alloc_char("今"), tok._alloc_char("天")
            kim_ch = tok._alloc_char("金")
            out: List[int] = []
            i = 0
            while i < len(toks):
                if i + 1 < len(toks) and toks[i] in (jin_ch, kim_ch) and toks[i + 1] == tian_ch:
                    out.append(jin_ch if toks[i] == jin_ch else kim_ch)
                    i += 2
                else:
                    out.append(toks[i])
                    i += 1
            return out

        tok.encode = bpe_encode  # type: ignore[method-assign]
        # `[上文: ` (5) + 114 '文' + `]\n用户输入：` (7) + BOS (1) + 1 merged token = 128 == max_tokens (fits),
        # whereas 2-token "尽添" = 129 > max_tokens (drops header to "用户输入：").
        long_state = "Context: " + "文" * 114
        q = OJ.QuestionSpec(
            type="choice",
            options=["今天", "金天"],
            prefix="",
            suffix="",
            current="今天",
            syllables=[["今", "金", "尽"], ["天", "添"]],
        )
        with patched_fake_mlx(model, tok):
            eng = OJ.MlxOpenJevEngine("fake/qwen3-c2", "qwen3-c2", n_ctx=136)
            # Verify initial fits header while augmented ["尽添"] drops header
            tok_init, _, meta_init = eng._prepare_logprob_candidates_with_meta(long_state, q.options, q)
            tok_ext, _, meta_ext = eng._prepare_logprob_candidates_with_meta(long_state, ["尽添"], q)
            self.assertNotEqual(meta_init[0], meta_ext[0])
            self.assertLess(len(tok_ext[0]), len(tok_init[0]))

            eng._beam_search_span = lambda *a, **kw: [(-5.0, "尽添")]  # type: ignore[method-assign]
            orig_all = eng._forward_all_logits
            orig_last = eng._forward_last_logit

            def penalize_junk(logits: FakeArray) -> FakeArray:
                arr = logits._data.copy()
                arr.fill(-5.0)
                arr[..., t_jin_tok] = -15.0
                arr[..., t_kim_tok] = -16.0
                arr[..., t_jin2_tok] = -22.0
                arr[..., t_tian2_tok] = -22.0
                return FakeArray(arr)

            eng._forward_all_logits = lambda x, cache=None: penalize_junk(orig_all(x, cache=cache))  # type: ignore[method-assign]
            eng._forward_last_logit = lambda x, cache=None: penalize_junk(orig_last(x, cache=cache))  # type: ignore[method-assign]

            res_inc = eng.score_choice_logprob(long_state, q, 1.0)
            q_ref = OJ.QuestionSpec(
                type="choice",
                options=["今天", "金天", "尽添"],
                prefix="",
                suffix="",
                current="今天",
                syllables=q.syllables,
            )
            res_ref = eng.score_choice_logprob(long_state, q_ref, 1.0, _allow_beam=False)
            self.assertEqual(res_inc["answer"], res_ref["answer"])
            self.assertNotEqual(res_inc["answer"], "尽添")
            for k, v in res_ref["probabilities"].items():
                self.assertLess(abs(res_inc["probabilities"][k] - v), 1e-4)

    def test_left_truncated_prompt_span_token_range_safely_bypasses_corrupted_nll(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True, vocab_size=256, seed=29)
        tok = UniqueCharFakeTokenizer("用户输入：甲乙丙", pad_token_id=0)
        with patched_fake_mlx(model, tok):
            eng = OJ.MlxOpenJevEngine("fake/qwen3-h4", "qwen3-h4", n_ctx=136)
            q = OJ.QuestionSpec(type="choice", options=["甲乙", "假以"], prefix="丙" * 200, suffix="", current="甲乙")
            # Left-truncated tokens do not start with `用户输入：...`
            truncated_toks = [tok.encode("丙", add_special_tokens=False)[0]] * 120 + tok.encode("甲乙", add_special_tokens=False)
            s, e = eng._span_token_range("", q, "甲乙", truncated_toks)
            self.assertEqual((s, e), (len(truncated_toks), len(truncated_toks)))
            mn, mx_n = eng._nll_stats_from_token_lps("甲乙", truncated_toks, s, e, {10: -99.0})
            self.assertEqual((mn, mx_n), (0.0, 0.0))

    def test_low_nll_healthy_span_skips_beam_search(self) -> None:
        model = FakeQwen3Model(tie_word_embeddings=True, vocab_size=256, seed=17)
        tok = UniqueCharFakeTokenizer("用户输入：，今天气", pad_token_id=0)
        q = OJ.QuestionSpec(
            type="choice",
            options=["今天", "金天"],
            prefix="",
            suffix="气",
            current="今天",
            syllables=[["今", "金"], ["天", "添"]],
        )
        t_jin, t_tian = [tok.encode(ch, add_special_tokens=False)[0] for ch in "今天"]
        with patched_fake_mlx(model, tok):
            eng = OJ.MlxOpenJevEngine("fake/qwen3-skip", "qwen3-skip")
            orig_all = eng._forward_all_logits
            orig_last = eng._forward_last_logit

            def boost_healthy(logits: FakeArray) -> FakeArray:
                arr = logits._data.copy()
                arr.fill(-20.0)
                arr[..., t_jin] = 10.0
                arr[..., t_tian] = 10.0
                return FakeArray(arr)

            eng._forward_all_logits = lambda x, cache=None: boost_healthy(orig_all(x, cache=cache))  # type: ignore[method-assign]
            eng._forward_last_logit = lambda x, cache=None: boost_healthy(orig_last(x, cache=cache))  # type: ignore[method-assign]

            beam_calls = 0
            orig_beam = eng._beam_search_span

            def spy_beam(*args: Any, **kwargs: Any):
                nonlocal beam_calls
                beam_calls += 1
                return orig_beam(*args, **kwargs)

            eng._beam_search_span = spy_beam  # type: ignore[method-assign]
            res = eng.score_choice_logprob("Context: 日常", q, 1.0)
            self.assertEqual(res["answer"], "今天")
            self.assertEqual(beam_calls, 0)

    def test_junk_span_abstains_instead_of_drifting_when_margin_is_small(self) -> None:
        class _JunkAbstainEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-junk", n_ctx=256, triage_enabled=False)

            def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
                return ([1] if add_bos else []) + [ord(c) for c in text]

            def _detokenize_piece(self, tid: int) -> str:
                return "" if tid == 1 else chr(tid)

            def _score_choice_sequences(self, tokenized_opts, lcp, has_syllables, cancel_event=None):
                # Force both candidates to have high NLL (11.0 >= 9.0 max_norm and >= 4.5 mean) and small gain (0.4 < 2.5)
                scores = [-22.0, -21.6]
                per_pos = []
                for idx, toks in enumerate(tokenized_opts):
                    per_pos.append({pos: (-11.0 if idx == 0 else -10.8) for pos in range(1, len(toks))})
                return scores, per_pos

            def _beam_search_span(self, state, q, cancel_event=None):
                return []

        eng = _JunkAbstainEngine()
        q = OJ.QuestionSpec(
            type="choice",
            options=["甲乙", "假以"],
            prefix="",
            suffix="",
            current="甲乙",
            syllables=[["甲", "假"], ["乙", "以"]],
        )
        res = eng.score_choice_logprob("", q, 1.0)
        self.assertEqual(res["answer"], "甲乙")
        self.assertLess(res["confidence"], 0.85)

    def test_beam_gating_margin_pruning_and_lru_cache(self) -> None:
        class _CacheSpyEngine(OJ.BaseOpenJevEngine):
            def __init__(self) -> None:
                super().__init__("fake-cache", n_ctx=256, triage_enabled=False)
                self.beam_calls = 0

            def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
                return ([1] if add_bos else []) + [ord(c) for c in text]

            def _detokenize_piece(self, tid: int) -> str:
                return "" if tid == 1 else chr(tid)

            def _score_choice_sequences(self, tokenized_opts, lcp, has_syllables, cancel_event=None):
                scores = []
                per_pos = []
                for toks in tokenized_opts:
                    # High NLL for "出和", low NLL for "锄禾"
                    txt = "".join(chr(t) for t in toks if t != 1)
                    if "锄禾" in txt:
                        scores.append(-2.0)
                        per_pos.append({pos: -1.0 for pos in range(1, len(toks))})
                    else:
                        scores.append(-22.0)
                        per_pos.append({pos: -11.0 for pos in range(1, len(toks))})
                return scores, per_pos

            def _beam_search_span(self, state, q, cancel_event=None):
                self.beam_calls += 1
                return self._prune_final_beam_candidates([(-0.6, "锄禾"), (-14.8, "除和")])

        eng = _CacheSpyEngine()
        # 1. Short 2-char cold-start ("好了" ~4.84) & topic-shift ("还是非常的慢" ~5.43) skip beam
        q2 = OJ.QuestionSpec(type="choice", options=["好了", "好嘞"], syllables=[["好"], ["了", "嘞"]])
        q5 = OJ.QuestionSpec(type="choice", options=["还是非常的", "还似非长的"], syllables=[["还"], ["是"], ["非"], ["常"], ["的"]])
        self.assertFalse(eng._should_trigger_span_beam(q2, mean_nll=4.84, max_norm_nll=4.84))
        self.assertTrue(eng._should_trigger_span_beam(q2, mean_nll=5.6, max_norm_nll=5.6))
        self.assertFalse(eng._should_trigger_span_beam(q5, mean_nll=5.43, max_norm_nll=7.18))
        self.assertTrue(eng._should_trigger_span_beam(q5, mean_nll=5.6, max_norm_nll=7.5))
        self.assertTrue(eng._should_trigger_span_beam(q5, mean_nll=3.5, max_norm_nll=9.2))

        # 2. Final output margin pruning drops 14-nat loser, keeps close ties up to cap
        pruned_decisive = eng._prune_final_beam_candidates([(-0.6, "汗滴禾下土"), (-14.8, "汗滴禾下兔")])
        self.assertEqual([t for _, t in pruned_decisive], ["汗滴禾下土"])
        pruned_close = eng._prune_final_beam_candidates([(-10.0 - i * 0.5, f"词{i}") for i in range(10)])
        self.assertEqual(len(pruned_close), eng.SPAN_BEAM_TOP_FINAL)

        # 3. Repeated scoring with identical (state, prefix, syllables) hits beam LRU cache (0ms!)
        q_beam = OJ.QuestionSpec(
            type="choice",
            options=["出和", "处合"],
            prefix="",
            suffix="",
            current="出和",
            syllables=[["出", "处", "锄"], ["和", "合", "禾"]],
        )
        res1 = eng.score_choice_logprob("Context: 诗", q_beam, 1.0)
        self.assertEqual(res1["answer"], "锄禾")
        self.assertEqual(eng.beam_calls, 1)

        # Second call (e.g. after pressing '。') reuses cached beam candidates without re-running beam search!
        q_beam_punct = OJ.QuestionSpec(
            type="choice",
            options=["出和", "处合"],
            prefix="",
            suffix="。",
            current="出和",
            syllables=[["出", "处", "锄"], ["和", "合", "禾"]],
        )
        res2 = eng.score_choice_logprob("Context: 诗", q_beam_punct, 1.0)
        self.assertEqual(res2["answer"], "锄禾")
        self.assertEqual(eng.beam_calls, 1)
        self.assertTrue(res1.get("beam_searched"))
        self.assertTrue(res2.get("beam_searched"))

        # 4. Suffix windows trim cleanly to 14 units (7 CJK) for regular slots and 18 units (9 CJK) for spans,
        # while direct _trim_suffix_for_scoring retains 24-unit default.
        long_suf = "一二三四五六七八九十甲乙丙"
        self.assertEqual(
            OJ.BaseOpenJevEngine._trim_suffix_for_scoring(long_suf),
            "一二三四五六七八九十甲乙",
        )
        q_reg = OJ.QuestionSpec(options=["左", "做"], prefix="你", suffix=long_suf, current="左")
        q_sp = OJ.QuestionSpec(
            options=["一二", "乙二"],
            prefix="你",
            suffix=long_suf,
            current="一二",
            syllables=[["一", "乙"], ["二"]],
        )
        reg_toks, _, _ = eng._prepare_logprob_candidates_with_meta("", q_reg.options, q_reg)
        sp_toks, _, _ = eng._prepare_logprob_candidates_with_meta("", q_sp.options, q_sp)
        reg_str = "".join(eng._detokenize_piece(t) for t in reg_toks[0])
        sp_str = "".join(eng._detokenize_piece(t) for t in sp_toks[0])
        self.assertIn("一二三四五六七", reg_str)
        self.assertNotIn("八", reg_str)
        self.assertIn("一二三四五六七八九", sp_str)
        self.assertNotIn("十", sp_str)

        # 5. Skipped/empty beam search (returning []) must NOT emit beam_searched=True
        eng._beam_search_span = lambda state, q, cancel_event=None: []  # type: ignore[method-assign]
        q_empty_beam = OJ.QuestionSpec(
            type="choice",
            options=["出和", "处合"],
            prefix="",
            suffix="",
            current="出和",
            syllables=[["出", "处"], ["和", "合"]],
        )
        res_empty = eng.score_choice_logprob("Context: 空束", q_empty_beam, 1.0)
        self.assertFalse(res_empty.get("beam_searched", False))


class CorrectionLogEndpointTests(unittest.TestCase):
    """Tests for opt-in POST /v1/corrections local 0600 JSONL endpoint."""

    def _call_asgi(
        self,
        app: Any,
        method: str,
        path: str,
        body: bytes,
        client_host: str = "127.0.0.1",
        headers: Optional[List[Tuple[bytes, bytes]]] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        sent_status = 500
        chunks: List[bytes] = []
        sent_req = False

        async def receive() -> Dict[str, Any]:
            nonlocal sent_req
            if not sent_req:
                sent_req = True
                return {"type": "http.request", "body": body, "more_body": False}
            return {"type": "http.disconnect"}

        async def send(msg: Dict[str, Any]) -> None:
            nonlocal sent_status
            if msg["type"] == "http.response.start":
                sent_status = int(msg["status"])
            elif msg["type"] == "http.response.body":
                chunks.append(msg.get("body", b""))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": headers or [(b"content-type", b"application/json")],
            "client": (client_host, 12345),
            "server": ("127.0.0.1", 8765),
        }
        asyncio.run(app(scope, receive, send))
        return sent_status, json.loads(b"".join(chunks).decode("utf-8"))

    def test_corrections_endpoint_appends_0600_and_enforces_guards(self) -> None:
        if not OJ._is_importable("fastapi") or not OJ._is_importable("pydantic"):
            self.skipTest("fastapi/pydantic not installed in test env")
        import tempfile

        dummy_engine = types.SimpleNamespace(
            backend_name="dummy",
            model_name="dummy",
            default_mode="logprob",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "nested" / "corrections.jsonl"
            app = OJ.create_app(dummy_engine, quiet=True, corrections_log_path=str(log_path))

            valid_payload = {
                "correctionId": "c1",
                "ts": 1234,
                "scheme": "xiaohe",
                "source": "reselect",
                "leftContext": "几 MiB ",
                "initialText": "左",
                "finalText": "做",
                "initialSegments": [{"raw": "zo", "text": "左", "lang": "zh"}],
                "finalSegments": [{"raw": "zo", "text": "做", "lang": "zh"}],
                "aiOverrides": [],
                "edits": [{"raw": "zo", "from": "左", "to": "做"}],
            }
            valid_bytes = json.dumps(valid_payload, ensure_ascii=False).encode("utf-8")

            # Valid loopback request without Origin succeeds and writes 0600 file
            status, resp = self._call_asgi(app, "POST", "/v1/corrections", valid_bytes)
            self.assertEqual(status, 200)
            self.assertTrue(resp.get("ok"))
            self.assertTrue(log_path.exists())
            self.assertEqual(log_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(log_path.parent.stat().st_mode & 0o777, 0o700)

            # IPv4-mapped IPv6 loopback allowed
            status_v6, _ = self._call_asgi(
                app,
                "POST",
                "/v1/corrections",
                valid_bytes,
                client_host="::ffff:127.0.0.1",
            )
            self.assertEqual(status_v6, 200)

            # Chrome-extension Origin allowed
            status2, _ = self._call_asgi(
                app,
                "POST",
                "/v1/corrections",
                valid_bytes,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"origin", b"chrome-extension://abcdefghijklmnop"),
                ],
            )
            self.assertEqual(status2, 200)

            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["finalText"], "做")

            # Non-loopback client rejected
            status_ext, _ = self._call_asgi(
                app, "POST", "/v1/corrections", valid_bytes, client_host="10.0.0.2"
            )
            self.assertEqual(status_ext, 403)

            # Untrusted web Origin rejected
            status_origin, _ = self._call_asgi(
                app,
                "POST",
                "/v1/corrections",
                valid_bytes,
                headers=[
                    (b"content-type", b"application/json"),
                    (b"origin", b"https://evil.example"),
                ],
            )
            self.assertEqual(status_origin, 403)

            # Oversized payload rejected
            big_bytes = b" " * (OJ.MAX_CORRECTION_BODY_BYTES + 1)
            status_big, _ = self._call_asgi(app, "POST", "/v1/corrections", big_bytes)
            self.assertEqual(status_big, 413)

            # No-op diff rejected
            noop = {**valid_payload, "finalText": "左"}
            status_noop, _ = self._call_asgi(
                app, "POST", "/v1/corrections", json.dumps(noop).encode("utf-8")
            )
            self.assertEqual(status_noop, 400)


if __name__ == "__main__":
    unittest.main()
