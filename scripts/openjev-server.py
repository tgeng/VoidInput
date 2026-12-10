#!/usr/bin/env python3
"""
VoidInput Local OpenJev Server (System One Direct-Readout Engine)
=================================================================
Zero-generation, calibrated probabilistic decision server speaking the
TypeSafe Jev / OpenJev `/v1/systemone` and `/v1/decisions` wire protocol.

Powered by either:
  - `mlx-lm` on Apple Silicon (zero-compile `--only-binary=:all:` wheels on macOS arm64,
    default auto-selected on Apple Silicon when `mlx-lm` is installed)
  - `llama-cpp-python` on local CPU / Apple Metal / CUDA with open GGUF weights
    (default: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` Q4_K_M, ~400 MB).

Two direct-readout modes (zero autoregressive text decoding in both):
  1. `logprob` (default for IME):
     Computes exact conditional sequence log-likelihood
     log P(option + suffix | prefix) via shared KV-prefix prefill + candidate tail
     evaluation, then normalizes with softmax(scores / temperature). Gives true bidirectional
     left+right context scoring with zero option-order bias and calibrated posteriors.
  2. `direct_letter` (classic OpenJev A/B/C single-pass readout):
     Runs ONE forward pass per question ending before the option letter (`A`..`F`),
     reads raw next-token logits at those exact letter token IDs, and applies softmax.

Usage:
  python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765
  python3 scripts/openjev-server.py --backend mlx --preset qwen3-1.7b --port 8765
  python3 scripts/openjev-server.py --preset qwen2.5-1.5b --port 8765 --mode logprob
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field as dc_field
import importlib.util
import math
import os
import platform
import re
import sys
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

try:
    from pydantic import BaseModel, Field
except ImportError:
    BaseModel = None  # type: ignore[assignment,misc]
    Field = None  # type: ignore[assignment]

MODEL_PRESETS: Dict[str, Dict[str, str]] = {
    "qwen2.5-0.5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        "mlx_repo": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
    },
    "qwen2.5-1.5b": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        "mlx_repo": "mlx-community/Qwen2.5-1.5B-Instruct-4bit",
    },
    "qwen3-0.6b": {
        "repo": "Qwen/Qwen3-0.6B-GGUF",
        "file": "Qwen3-0.6B-Q8_0.gguf",
        "mlx_repo": "mlx-community/Qwen3-0.6B-4bit",
    },
    "qwen3-1.7b": {
        "repo": "Qwen/Qwen3-1.7B-GGUF",
        "file": "Qwen3-1.7B-Q8_0.gguf",
        "mlx_repo": "mlx-community/Qwen3-1.7B-4bit",
    },
    "qwen3-4b": {
        "repo": "Qwen/Qwen3-4B-GGUF",
        "file": "Qwen3-4B-Q4_K_M.gguf",
        "mlx_repo": "mlx-community/Qwen3-4B-4bit",
    },
}

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]")


if BaseModel is not None and Field is not None:

    class QuestionSpec(BaseModel):
        type: str = "choice"
        instructions: str = ""
        options: List[str] = Field(default_factory=list)
        prefix: Optional[str] = None
        suffix: Optional[str] = None
        current: Optional[str] = None

    class SystemOneRequest(BaseModel):
        model: str = "openjev-local"
        state: str = ""
        questions: Dict[str, QuestionSpec] = Field(default_factory=dict)
        mode: Optional[str] = None
        temperature: Optional[float] = None

else:

    @dataclass
    class QuestionSpec:  # type: ignore[no-redef]
        type: str = "choice"
        instructions: str = ""
        options: List[str] = dc_field(default_factory=list)
        prefix: Optional[str] = None
        suffix: Optional[str] = None
        current: Optional[str] = None

    @dataclass
    class SystemOneRequest:  # type: ignore[no-redef]
        model: str = "openjev-local"
        state: str = ""
        questions: Dict[str, QuestionSpec] = dc_field(default_factory=dict)
        mode: Optional[str] = None
        temperature: Optional[float] = None


def softmax_scores(values: List[float], temperature: float = 1.0) -> List[float]:
    if not values:
        return []
    t = max(1e-4, float(temperature))
    scaled = [v / t for v in values]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def log_softmax_at_index(logits_row: Any, token_id: int) -> float:
    row = logits_row.astype(np.float64, copy=False)
    m = float(np.max(row))
    lse = m + math.log(float(np.sum(np.exp(row - m))))
    return float(row[token_id]) - lse


def join_with_natural_space(left: str, mid: str, right: str) -> str:
    """Assemble prefix + candidate + suffix with natural CJK/Latin boundary spacing."""
    parts = [p for p in (left, mid, right) if p]
    if not parts:
        return ""
    out = parts[0]
    for nxt in parts[1:]:
        prev_ch = out[-1]
        nxt_ch = nxt[0]
        if prev_ch.isspace() or nxt_ch.isspace():
            out += nxt
            continue
        prev_ascii = bool(ASCII_WORD_RE.match(prev_ch))
        nxt_ascii = bool(ASCII_WORD_RE.match(nxt_ch))
        prev_zh = bool(CJK_RE.match(prev_ch))
        nxt_zh = bool(CJK_RE.match(nxt_ch))
        need_space = (prev_ascii and nxt_ascii) or (prev_ascii and nxt_zh) or (prev_zh and nxt_ascii)
        out += (" " + nxt) if need_space else nxt
    return out


class BaseOpenJevEngine:
    """Shared System One direct-readout protocol logic across inference backends."""

    backend_name: str = "base"

    def __init__(
        self,
        model_name: str,
        default_mode: str = "logprob",
        temperature: float = 1.0,
        n_ctx: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.default_mode = default_mode
        self.temperature = temperature
        self.n_ctx = n_ctx
        self.lock = threading.Lock()
        self.letter_token_ids: Dict[str, int] = {}
        self.yes_token_id: int = 0
        self.no_token_id: int = 0

    def _init_readout_token_ids(self) -> None:
        # Pre-resolve single-token IDs for A..H for direct_letter mode
        self.letter_token_ids = {}
        for ch in LETTERS:
            toks = self._tokenize(ch, add_bos=False)
            if toks:
                self.letter_token_ids[ch] = toks[-1]

        # Pre-resolve Yes/No token IDs for `noul` questions
        yes_toks = self._tokenize("Yes", add_bos=False)
        no_toks = self._tokenize("No", add_bos=False)
        self.yes_token_id = yes_toks[-1] if yes_toks else 0
        self.no_token_id = no_toks[-1] if no_toks else 0

    def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
        raise NotImplementedError

    def _eval_next_token_logits(self, tokens: List[int], token_ids: List[int]) -> List[float]:
        raise NotImplementedError

    def _build_shared_context_prefix(self, state: str) -> str:
        """Extract Page, Keywords (proper nouns), and recent Context from `state` into a compact shared KV prefix."""
        page_summary = ""
        keywords = ""
        recent_ctx = ""
        for line in state.splitlines():
            if line.startswith("Page(") and ":" in line and not page_summary:
                val = line.split(":", 1)[1].strip()
                if val and val != "(none)":
                    page_summary = val[:140]
            elif line.startswith("Keywords:") and not keywords:
                val = line.split(":", 1)[1].strip()
                if val:
                    keywords = val[:220]
            elif line.startswith("Context:") and not recent_ctx:
                val = line.split(":", 1)[1].strip()
                if val:
                    recent_ctx = val[-340:]

        header_lines: List[str] = []
        if page_summary:
            header_lines.append(f"[页面: {page_summary}]")
        if keywords:
            header_lines.append(f"[专有名词: {keywords}]")
        if recent_ctx:
            header_lines.append(f"[上文: {recent_ctx}]")

        if header_lines:
            return "\n".join(header_lines) + "\n用户输入："
        return "用户输入："

    @staticmethod
    def _longest_common_prefix(tokenized_opts: List[List[int]]) -> int:
        if not tokenized_opts:
            return 0
        common_len = min(len(t) for t in tokenized_opts)
        lcp = 0
        while lcp < common_len and all(t[lcp] == tokenized_opts[0][lcp] for t in tokenized_opts[1:]):
            lcp += 1
        return lcp

    def _prepare_logprob_candidates(
        self,
        state: str,
        options: List[str],
        q: QuestionSpec,
    ) -> tuple[List[List[int]], int]:
        prefix = (q.prefix or "").rstrip()
        suffix = (q.suffix or "").lstrip()
        base_prefix_text = self._build_shared_context_prefix(state)
        max_tokens = max(128, self.n_ctx - 8)

        def tokenize_all(prefix_header: str) -> List[List[int]]:
            out: List[List[int]] = []
            for opt in options:
                sentence = join_with_natural_space(prefix, opt, suffix)
                full_text = f"{prefix_header}{sentence}"
                out.append(self._tokenize(full_text, add_bos=True))
            return out

        tokenized_opts = tokenize_all(base_prefix_text)
        # Safety clamp: if an unusually long input approaches n_ctx, gracefully drop header context
        if max(len(t) for t in tokenized_opts) > max_tokens:
            tokenized_opts = tokenize_all("用户输入：")
        if max(len(t) for t in tokenized_opts) > max_tokens:
            excess = max(len(t) for t in tokenized_opts) - max_tokens
            lcp_raw = self._longest_common_prefix(tokenized_opts)
            if lcp_raw > excess:
                tokenized_opts = [t[excess:] for t in tokenized_opts]
            else:
                tokenized_opts = [t[-max_tokens:] for t in tokenized_opts]

        lcp = self._longest_common_prefix(tokenized_opts)
        return tokenized_opts, lcp

    @staticmethod
    def _format_choice_result(
        options: List[str],
        raw_scores: List[float],
        temperature: float,
    ) -> Dict[str, Any]:
        probs = softmax_scores(raw_scores, temperature=temperature)
        best_idx = max(range(len(probs)), key=probs.__getitem__)
        return {
            "type": "choice",
            "answer": options[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {opt: round(float(p), 4) for opt, p in zip(options, probs)},
        }

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def score_choice_direct_letter(
        self,
        state: str,
        qid: str,
        q: QuestionSpec,
        temperature: float,
    ) -> Dict[str, Any]:
        """Classic OpenJev single-pass next-token logit readout over option letters A..H."""
        options = q.options[: len(LETTERS)]
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        opt_lines = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))
        prompt = (
            "根据中英文上下文，为指定空位选择最自然、最通顺的唯一候选词，只输出选项字母。\n"
            f"{state}\n"
            f"空位 [{qid}] 的候选：\n"
            f"{opt_lines}\n"
            "最合适的选项字母是："
        )
        tokens = self._tokenize(prompt, add_bos=True)
        target_ids = [self.letter_token_ids[LETTERS[i]] for i in range(len(options))]
        letter_logits = self._eval_next_token_logits(tokens, target_ids)
        return self._format_choice_result(options, letter_logits, temperature)

    def score_noul(self, state: str, q: QuestionSpec, temperature: float) -> Dict[str, Any]:
        prompt = f"{state}\nQuestion: {q.instructions}\nAnswer (Yes or No): "
        tokens = self._tokenize(prompt, add_bos=True)
        yes_logit, no_logit = self._eval_next_token_logits(
            tokens, [self.yes_token_id, self.no_token_id]
        )
        probs = softmax_scores([yes_logit, no_logit], temperature=temperature)
        ans = probs[0] >= probs[1]
        return {
            "type": "noul",
            "answer": ans,
            "confidence": round(float(max(probs)), 4),
            "probabilities": {"Yes": round(float(probs[0]), 4), "No": round(float(probs[1]), 4)},
        }

    def evaluate(self, req: SystemOneRequest) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mode = req.mode or self.default_mode
        temp = req.temperature if req.temperature is not None else self.temperature
        answers: Dict[str, Any] = {}

        with self.lock:
            for qid, q in req.questions.items():
                if q.type == "noul":
                    answers[qid] = self.score_noul(req.state, q, temp)
                elif q.type == "choice" and q.options:
                    if mode == "direct_letter" or (q.prefix is None and q.suffix is None):
                        answers[qid] = self.score_choice_direct_letter(req.state, qid, q, temp)
                    else:
                        answers[qid] = self.score_choice_logprob(req.state, q, temp)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "model": self.model_name,
            "mode": mode,
            "latency_ms": latency_ms,
            "answers": answers,
        }


class OpenJevEngine(BaseOpenJevEngine):
    backend_name = "llama-cpp"

    def __init__(
        self,
        model_path: str,
        model_name: str,
        default_mode: str = "logprob",
        temperature: float = 1.0,
        n_threads: int = 1,
        n_ctx: int = 1024,
        n_gpu_layers: int = -1,
    ) -> None:
        if np is None:
            raise RuntimeError("numpy is required for the llama-cpp backend.")
        from llama_cpp import Llama

        super().__init__(
            model_name=model_name,
            default_mode=default_mode,
            temperature=temperature,
            n_ctx=n_ctx,
        )
        self.model_path = model_path
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            n_gpu_layers=n_gpu_layers,
            logits_all=True,
            verbose=False,
        )
        self.n_ctx = int(self.llm.n_ctx())
        self._cached_tokens: List[int] = []
        self._init_readout_token_ids()

    def _eval_llama_tokens(self, tokens: List[int]) -> None:
        """Evaluate tokens padded to >= 8 and a multiple of 4 so ggml CPU kernels stay uniform."""
        if not tokens:
            return
        n = len(tokens)
        n_past = int(getattr(self.llm, "n_tokens", 0))
        avail = max(n, self.n_ctx - n_past)
        target = min(max(8, ((n + 3) // 4) * 4), avail)
        n_batch = max(1, int(getattr(self.llm, "n_batch", 512)))
        rem = target % n_batch
        if n_batch >= 8 and n_batch % 4 == 0 and 0 < rem < 8:
            bumped = target + ((8 - rem + 3) // 4) * 4
            if bumped <= avail:
                target = bumped
        if target > n:
            pad_tok = tokens[0]
            tokens = tokens + [pad_tok] * (target - n)
        self.llm.eval(tokens)

    def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
        return list(self.llm.tokenize(text.encode("utf-8"), add_bos=add_bos))

    def _eval_next_token_logits(self, tokens: List[int], token_ids: List[int]) -> List[float]:
        if not tokens:
            return [0.0] * len(token_ids)
        max_tokens = max(128, self.n_ctx - 8)
        if len(tokens) > max_tokens:
            tokens = tokens[-max_tokens:]
        self._cached_tokens = []
        self.llm.reset()
        self._eval_llama_tokens(tokens)
        self._cached_tokens = list(tokens)
        last_logits = self.llm.scores[len(tokens) - 1]
        return [float(last_logits[tid]) for tid in token_ids]

    def _sum_logprobs_vectorized(self, scores_mat: Any, tokens: List[int], start_pos: int) -> float:
        """Vectorized float64 log-softmax over only the scored token positions."""
        begin = max(1, start_pos)
        n = len(tokens)
        if begin >= n:
            return 0.0
        rows = scores_mat[begin - 1 : n - 1].astype(np.float64, copy=False)
        targets = np.asarray(tokens[begin:n], dtype=np.int64)
        max_vals = np.max(rows, axis=1, keepdims=True)
        lse = max_vals[:, 0] + np.log(np.sum(np.exp(rows - max_vals), axis=1))
        chosen = rows[np.arange(len(targets)), targets]
        return float(np.sum(chosen - lse))

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
    ) -> Dict[str, Any]:
        options = list(q.options)
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        tokenized_opts, lcp = self._prepare_logprob_candidates(state, options, q)

        if lcp == 0:
            raw_scores: List[float] = []
            kv_tokens: List[int] = []
            for toks in tokenized_opts:
                if len(toks) <= 1:
                    raw_scores.append(0.0)
                    continue
                self._cached_tokens = []
                self.llm.reset()
                inp = toks[:-1]
                self._eval_llama_tokens(inp)
                kv_tokens = list(inp)
                raw_scores.append(self._sum_logprobs_vectorized(self.llm.scores, toks, 1))
            self._cached_tokens = kv_tokens
            return self._format_choice_result(options, raw_scores, temperature)

        # Reuse longest matching KV prefix from previous question/request when available,
        # stopping at <= lcp - 1 so prefix_last_logit at index lcp - 1 is freshly computed.
        shared_prefix = tokenized_opts[0][:lcp]
        prev_cached = self._cached_tokens
        self._cached_tokens = []
        keep = 0
        max_keep = min(len(prev_cached), lcp - 1)
        while keep < max_keep and prev_cached[keep] == shared_prefix[keep]:
            keep += 1
        if keep > 0 and self.llm._ctx.kv_cache_seq_rm(0, keep, -1) is not False:
            # Always trim from `keep` onwards to drop any previous tail or GEMM padding cells.
            self.llm.n_tokens = keep
            self._eval_llama_tokens(shared_prefix[keep:])
        else:
            keep = 0
            self.llm.reset()
            self._eval_llama_tokens(shared_prefix)
        # Save logit row at lcp-1 so we can score the first diverging token at index lcp
        prefix_last_logit = self.llm.scores[lcp - 1].copy()

        raw_scores = []
        kv_tokens = shared_prefix
        for toks in tokenized_opts:
            tail = toks[lcp:]
            if not tail:
                raw_scores.append(0.0)
                continue

            # First diverging token scored against saved prefix_last_logit
            lp = log_softmax_at_index(prefix_last_logit, tail[0])
            # Remaining tail tokens scored against self.llm.scores[lcp .. len-2]
            if len(tail) > 1:
                # Truncate KV cache back to lcp (instant, zero recomputation of shared prefix!)
                inp = toks[:-1]
                if self.llm._ctx.kv_cache_seq_rm(0, lcp, -1) is not False:
                    self.llm.n_tokens = lcp
                    self._eval_llama_tokens(tail[:-1])
                else:
                    self.llm.reset()
                    self._cached_tokens = []
                    self._eval_llama_tokens(inp)
                kv_tokens = inp
                lp += self._sum_logprobs_vectorized(self.llm.scores, toks, lcp + 1)
            raw_scores.append(lp)

        self._cached_tokens = list(kv_tokens)
        return self._format_choice_result(options, raw_scores, temperature)


class MlxOpenJevEngine(BaseOpenJevEngine):
    """Zero-compile Apple Silicon MLX backend powered by `mlx-lm`."""

    backend_name = "mlx"

    def __init__(
        self,
        model_source: str,
        model_name: str,
        default_mode: str = "logprob",
        temperature: float = 1.0,
        n_ctx: int = 1024,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from mlx_lm.models.cache import (
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )

        super().__init__(
            model_name=model_name,
            default_mode=default_mode,
            temperature=temperature,
            n_ctx=n_ctx,
        )
        self._mx = mx
        self._make_prompt_cache = make_prompt_cache
        self._can_trim_prompt_cache = can_trim_prompt_cache
        self._trim_prompt_cache = trim_prompt_cache
        self.model_source = model_source
        self.model, self.tokenizer = mlx_load(model_source)
        self._init_readout_token_ids()

    def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_bos))

    def _eval_next_token_logits(self, tokens: List[int], token_ids: List[int]) -> List[float]:
        if not tokens:
            return [0.0] * len(token_ids)
        mx = self._mx
        max_tokens = max(128, self.n_ctx - 8)
        if len(tokens) > max_tokens:
            tokens = tokens[-max_tokens:]
        logits = self.model(mx.array([tokens]))
        last_logits = logits[0, -1, :]
        selected = last_logits[mx.array(token_ids, dtype=mx.int32)].astype(mx.float32)
        mx.eval(selected)
        return [float(x) for x in selected.tolist()]

    def _sum_sequence_logprobs(self, rows: Any, targets: List[int]) -> Any:
        """Exact numerically-stable float32 log-softmax sum over (rows, targets)."""
        mx = self._mx
        target_arr = mx.array(targets, dtype=mx.int32)
        lse = mx.logsumexp(rows, axis=-1)
        chosen = mx.take_along_axis(rows, target_arr[:, None], axis=-1)[..., 0]
        return mx.sum(chosen - lse)

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
    ) -> Dict[str, Any]:
        options = list(q.options)
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        mx = self._mx
        tokenized_opts, lcp = self._prepare_logprob_candidates(state, options, q)

        if lcp == 0:
            raw_scores: List[float] = []
            for toks in tokenized_opts:
                if len(toks) <= 1:
                    raw_scores.append(0.0)
                    continue
                logits = self.model(mx.array([toks[:-1]]))
                rows = logits[0].astype(mx.float32)
                lp_arr = self._sum_sequence_logprobs(rows, toks[1:])
                mx.eval(lp_arr)
                raw_scores.append(float(lp_arr.item()))
            return self._format_choice_result(options, raw_scores, temperature)

        # Evaluate shared prefix ONCE and reuse its KV cache across candidates.
        shared_prefix = tokenized_opts[0][:lcp]
        cache = self._make_prompt_cache(self.model)
        prefix_logits = self.model(mx.array([shared_prefix]), cache=cache)
        prefix_last_logit = prefix_logits[0, -1, :].astype(mx.float32)
        prefix_lse = mx.logsumexp(prefix_last_logit, axis=-1)
        mx.eval(prefix_last_logit, prefix_lse)

        trimmable = self._can_trim_prompt_cache(cache)
        raw_scores = []
        for toks in tokenized_opts:
            tail = toks[lcp:]
            if not tail:
                raw_scores.append(0.0)
                continue

            first_lp = float((prefix_last_logit[tail[0]] - prefix_lse).item())
            if len(tail) == 1:
                raw_scores.append(first_lp)
                continue

            n_feed = len(tail) - 1
            if trimmable:
                tail_logits = self.model(mx.array([tail[:-1]]), cache=cache)
                rows = tail_logits[0].astype(mx.float32)
                tail_lp = self._sum_sequence_logprobs(rows, tail[1:])
                mx.eval(tail_lp)
                lp = first_lp + float(tail_lp.item())
                trimmed = self._trim_prompt_cache(cache, n_feed)
                if trimmed != n_feed:
                    cache = self._make_prompt_cache(self.model)
                    rebuild_logits = self.model(mx.array([shared_prefix]), cache=cache)
                    mx.eval(rebuild_logits)
                    trimmable = self._can_trim_prompt_cache(cache)
            else:
                # Non-trimmable cache fallback: score without mutating shared cache.
                cand_logits = self.model(mx.array([toks[:-1]]))
                rows = cand_logits[0, lcp:, :].astype(mx.float32)
                tail_lp = self._sum_sequence_logprobs(rows, tail[1:])
                mx.eval(tail_lp)
                lp = first_lp + float(tail_lp.item())
            raw_scores.append(lp)

        del cache
        return self._format_choice_result(options, raw_scores, temperature)


INSTALL_HINT_MLX = "pip install --only-binary=:all: mlx-lm fastapi uvicorn"
INSTALL_HINT_LLAMA_CPP = "pip install fastapi uvicorn llama-cpp-python huggingface-hub"


def _is_importable(module_name: str) -> bool:
    if module_name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ModuleNotFoundError, ValueError):
        return False


def _mlx_available() -> bool:
    return _is_importable("mlx_lm") and (_is_importable("mlx") or "mlx.core" in sys.modules)


def _llama_cpp_available() -> bool:
    return _is_importable("llama_cpp")


def select_backend(args: argparse.Namespace) -> str:
    if args.backend == "mlx":
        if args.file is not None:
            raise SystemExit("[OpenJev] Error: --file is only valid with --backend llama-cpp.")
        if args.model_path and args.model_path.lower().endswith(".gguf"):
            raise SystemExit(
                "[OpenJev] Error: .gguf --model-path requires --backend llama-cpp, not --backend mlx."
            )
        if not _mlx_available():
            raise SystemExit(
                "[OpenJev] Error: --backend mlx requires `mlx` and `mlx-lm`.\n"
                f"Install on Apple Silicon macOS (zero-compile):\n  {INSTALL_HINT_MLX}"
            )
        return "mlx"

    if args.backend == "llama-cpp":
        if args.mlx_model is not None:
            raise SystemExit("[OpenJev] Error: --mlx-model is only valid with --backend mlx.")
        if not _llama_cpp_available():
            raise SystemExit(
                "[OpenJev] Error: --backend llama-cpp requires `llama-cpp-python`.\n"
                f"Install with:\n  {INSTALL_HINT_LLAMA_CPP}"
            )
        return "llama-cpp"

    # Auto mode
    if (args.model_path and args.model_path.lower().endswith(".gguf")) or args.file is not None:
        if not _llama_cpp_available():
            raise SystemExit(
                "[OpenJev] Error: GGUF / --file models require `llama-cpp-python`.\n"
                f"Install with:\n  {INSTALL_HINT_LLAMA_CPP}"
            )
        return "llama-cpp"

    if args.mlx_model is not None:
        if not _mlx_available():
            raise SystemExit(
                "[OpenJev] Error: --mlx-model requires `mlx` and `mlx-lm`.\n"
                f"Install on Apple Silicon macOS (zero-compile):\n  {INSTALL_HINT_MLX}"
            )
        return "mlx"

    if platform.system() == "Darwin" and platform.machine() == "arm64" and _mlx_available():
        return "mlx"

    if _llama_cpp_available():
        return "llama-cpp"
    if _mlx_available():
        return "mlx"

    raise SystemExit(
        "[OpenJev] Error: Neither `mlx-lm` nor `llama-cpp-python` is installed.\n"
        f"  Apple Silicon macOS (zero-compile, recommended):\n    {INSTALL_HINT_MLX}\n"
        f"  Linux / CUDA / CPU:\n    {INSTALL_HINT_LLAMA_CPP}"
    )


def resolve_model_path(args: argparse.Namespace) -> tuple[str, str]:
    if args.model_path:
        return args.model_path, os.path.basename(args.model_path)
    from huggingface_hub import hf_hub_download

    preset = MODEL_PRESETS[args.preset]
    repo = args.repo or preset["repo"]
    filename = args.file or preset["file"]
    print(f"[OpenJev] Ensuring GGUF weights {repo} / {filename} ...", flush=True)
    path = hf_hub_download(repo_id=repo, filename=filename)
    return path, f"{args.preset} ({filename})"


def resolve_mlx_model(args: argparse.Namespace) -> tuple[str, str]:
    if args.mlx_model:
        name = (
            os.path.basename(os.path.normpath(args.mlx_model))
            if os.path.exists(args.mlx_model)
            else args.mlx_model
        )
        return args.mlx_model, name
    if args.model_path:
        return args.model_path, os.path.basename(os.path.normpath(args.model_path))
    if args.repo:
        return args.repo, args.repo
    preset = MODEL_PRESETS[args.preset]
    mlx_repo = preset["mlx_repo"]
    return mlx_repo, f"{args.preset} ({mlx_repo})"


def format_system_one_log_line(result: Dict[str, Any], question_count: int) -> str:
    ts = time.strftime("%H:%M:%S")
    latency_ms = result.get("latency_ms", 0.0)
    answers = result.get("answers") or {}
    parts: List[str] = []
    for qid, ans_obj in answers.items():
        if isinstance(ans_obj, dict):
            ans = str(ans_obj.get("answer", ""))
            conf = ans_obj.get("confidence")
            conf_str = f"{float(conf):.2f}" if isinstance(conf, (int, float)) else "?"
            parts.append(f"{qid}={ans}({conf_str})")
    summary = " ".join(parts[:6])
    if len(parts) > 6:
        summary += f" (+{len(parts) - 6})"
    return f"[{ts}] [OpenJev] /v1/systemone q={question_count} latency_ms={latency_ms} {summary}".rstrip()


def create_app(engine: BaseOpenJevEngine, quiet: bool = False) -> Any:
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel as PydanticBaseModel

    if not issubclass(SystemOneRequest, PydanticBaseModel):
        raise RuntimeError("pydantic is required to run the FastAPI server.")

    app = FastAPI(title="VoidInput Local OpenJev Server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def add_private_network_header(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if (
            "access-control-request-private-network" in request.headers
            or request.method == "OPTIONS"
            or "origin" in request.headers
        ):
            response.headers["Access-Control-Allow-Private-Network"] = "true"
        return response

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "openjev",
            "ready": True,
            "backend": engine.backend_name,
            "model": engine.model_name,
            "mode": engine.default_mode,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": engine.model_name, "object": "model", "owned_by": "openjev-local"}],
        }

    @app.post("/v1/systemone")
    @app.post("/v1/decisions")
    def system_one(req: SystemOneRequest) -> Dict[str, Any]:
        result = engine.evaluate(req)
        if not quiet:
            print(format_system_one_log_line(result, len(req.questions)), flush=True)
        return result

    return app


def main() -> None:
    cpu_cnt = os.cpu_count() or 1
    default_threads = 1 if cpu_cnt <= 2 else max(2, cpu_cnt // 2)
    parser = argparse.ArgumentParser(description="VoidInput Local OpenJev System One Server")
    parser.add_argument(
        "--backend",
        choices=["auto", "mlx", "llama-cpp"],
        default="auto",
        help="Inference backend (auto prefers mlx on Apple Silicon macOS when mlx-lm is installed)",
    )
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="qwen2.5-0.5b")
    parser.add_argument(
        "--repo",
        default=None,
        help="Optional custom Hugging Face repo (GGUF for llama-cpp, or MLX repo for mlx)",
    )
    parser.add_argument("--file", default=None, help="Optional custom GGUF filename inside repo")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional local path to a .gguf file (llama-cpp) or MLX model directory (mlx)",
    )
    parser.add_argument(
        "--mlx-model",
        default=None,
        help="Optional Hugging Face repo or local directory for the MLX backend",
    )
    parser.add_argument("--mode", choices=["logprob", "direct_letter"], default="logprob")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=default_threads)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument(
        "--n-gpu-layers",
        type=int,
        default=-1,
        help="Number of layers to offload to GPU (-1 = all layers on Metal/CUDA, 0 = CPU only)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable compact per-request /v1/systemone logging",
    )
    args = parser.parse_args()

    backend = select_backend(args)
    if not (_is_importable("fastapi") and _is_importable("uvicorn") and _is_importable("pydantic")):
        hint = INSTALL_HINT_MLX if backend == "mlx" else INSTALL_HINT_LLAMA_CPP
        raise SystemExit(
            "[OpenJev] Error: `fastapi`, `uvicorn`, and `pydantic` are required to start the HTTP server.\n"
            f"Install with:\n  {hint}"
        )

    import uvicorn

    if backend == "mlx":
        model_source, model_name = resolve_mlx_model(args)
        print(
            f"[OpenJev] Loading {model_name} (backend=mlx, mode={args.mode}, n_ctx={args.n_ctx})...",
            flush=True,
        )
        engine: BaseOpenJevEngine = MlxOpenJevEngine(
            model_source=model_source,
            model_name=model_name,
            default_mode=args.mode,
            temperature=args.temperature,
            n_ctx=args.n_ctx,
        )
    else:
        model_path, model_name = resolve_model_path(args)
        print(
            f"[OpenJev] Loading {model_name} (backend=llama-cpp, mode={args.mode}, threads={args.threads}, n_ctx={args.n_ctx}, n_gpu_layers={args.n_gpu_layers})...",
            flush=True,
        )
        engine = OpenJevEngine(
            model_path=model_path,
            model_name=model_name,
            default_mode=args.mode,
            temperature=args.temperature,
            n_threads=args.threads,
            n_ctx=args.n_ctx,
            n_gpu_layers=args.n_gpu_layers,
        )

    print(f"[OpenJev] Ready on http://{args.host}:{args.port} (/v1/systemone, /health)", flush=True)
    app = create_app(engine, quiet=args.quiet)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
