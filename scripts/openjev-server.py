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
import asyncio
from collections import OrderedDict
import contextlib
from dataclasses import dataclass, field as dc_field
import importlib.util
import ipaddress
import json
import math
import os
import platform
import re
import stat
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

try:
    from fastapi import Request as FastAPIRequest
except ImportError:
    FastAPIRequest = Any  # type: ignore[assignment,misc]

Request = FastAPIRequest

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
        glueLeft: bool = False
        glueRight: bool = False
        uncertain: bool = False
        syllables: Optional[List[List[str]]] = None

    class SystemOneRequest(BaseModel):
        model: str = "openjev-local"
        state: str = ""
        questions: Dict[str, QuestionSpec] = Field(default_factory=dict)
        mode: Optional[str] = None
        temperature: Optional[float] = None
        clause_id: Optional[str] = None

else:

    @dataclass
    class QuestionSpec:  # type: ignore[no-redef]
        type: str = "choice"
        instructions: str = ""
        options: List[str] = dc_field(default_factory=list)
        prefix: Optional[str] = None
        suffix: Optional[str] = None
        current: Optional[str] = None
        glueLeft: bool = False
        glueRight: bool = False
        uncertain: bool = False
        syllables: Optional[List[List[str]]] = None

    @dataclass
    class SystemOneRequest:  # type: ignore[no-redef]
        model: str = "openjev-local"
        state: str = ""
        questions: Dict[str, QuestionSpec] = dc_field(default_factory=dict)
        mode: Optional[str] = None
        temperature: Optional[float] = None
        clause_id: Optional[str] = None


class RequestCancelledError(Exception):
    """Raised when an in-flight /v1/systemone evaluation is aborted or superseded."""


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


HALFWIDTH_SPACED_RIGHT_PUNCT = {",", ".", "?", "!", ":", ";", ")"}


def join_with_natural_space(
    left: str,
    mid: str,
    right: str,
    suffix_had_space: bool = False,
    prefix_had_space: bool = False,
    glue_left: bool = False,
    glue_right: bool = False,
) -> str:
    """Assemble prefix + candidate + suffix with natural CJK/Latin/punctuation spacing."""
    out = left
    if mid:
        if not out:
            out = mid
        else:
            prev_ch = out[-1]
            nxt_ch = mid[0]
            if prev_ch.isspace() or nxt_ch.isspace():
                out += mid
            elif prefix_had_space and mid in ("(", "[", "{"):
                out += " " + mid
            else:
                prev_ascii = bool(ASCII_WORD_RE.match(prev_ch))
                nxt_ascii = bool(ASCII_WORD_RE.match(nxt_ch))
                prev_zh = bool(CJK_RE.match(prev_ch))
                nxt_zh = bool(CJK_RE.match(nxt_ch))
                need_space = (
                    (prev_ascii and nxt_ascii and not glue_left)
                    or (prev_ascii and nxt_zh)
                    or (prev_zh and nxt_ascii)
                )
                out += (" " + mid) if need_space else mid

    if right:
        if not out:
            out = right
        else:
            prev_ch = out[-1]
            nxt_ch = right[0]
            if prev_ch.isspace() or nxt_ch.isspace():
                out += right
            elif suffix_had_space and prev_ch in HALFWIDTH_SPACED_RIGHT_PUNCT:
                out += " " + right
            else:
                prev_ascii = bool(ASCII_WORD_RE.match(prev_ch))
                nxt_ascii = bool(ASCII_WORD_RE.match(nxt_ch))
                prev_zh = bool(CJK_RE.match(prev_ch))
                nxt_zh = bool(CJK_RE.match(nxt_ch))
                need_space = (
                    (prev_ascii and nxt_ascii and not glue_right)
                    or (prev_ascii and nxt_zh)
                    or (prev_zh and nxt_ascii)
                )
                out += (" " + right) if need_space else right
    return out


class BaseOpenJevEngine:
    """Shared System One direct-readout protocol logic across inference backends."""

    backend_name: str = "base"
    MIN_QUESTIONS_FOR_TRIAGE: int = 4
    MIN_SLOT_SUSPICION: float = 7.2
    MIN_SPAN_SUSPICION: float = 8.5
    MAX_TRIAGE_SLOTS: int = 8
    MAX_TRIAGE_SPANS: int = 3
    MAX_TRIAGE_TOTAL: int = 10
    SPAN_BEAM_MEAN_NLL_TRIGGER: float = 5.5
    SPAN_BEAM_SHORT_MEAN_NLL_TRIGGER: float = 5.5
    SPAN_BEAM_MAX_NORM_NLL_TRIGGER: float = 9.0
    SPAN_BEAM_WIDTHS: tuple[int, ...] = (16, 16, 12, 8)
    SPAN_BEAM_MAX_PER_STEM: int = 3
    SPAN_BEAM_PRUNE_MARGIN: float = 7.0
    SPAN_BEAM_FINAL_OUTPUT_MARGIN: float = 6.0
    SPAN_BEAM_TOP_FINAL: int = 6
    SPAN_BEAM_CACHE_MAX_ENTRIES: int = 64
    SPAN_JUNK_MEAN_NLL: float = 5.5
    SPAN_JUNK_MAX_NORM_NLL: float = 10.0
    SPAN_JUNK_MIN_RAW_GAIN: float = 2.5

    def __init__(
        self,
        model_name: str,
        default_mode: str = "logprob",
        temperature: float = 1.0,
        n_ctx: int = 1024,
        triage_enabled: bool = True,
    ) -> None:
        self.model_name = model_name
        self.default_mode = default_mode
        self.temperature = temperature
        self.n_ctx = n_ctx
        self.triage_enabled = triage_enabled
        self.lock = threading.Lock()
        self.letter_token_ids: Dict[str, int] = {}
        self.yes_token_id: int = 0
        self.no_token_id: int = 0
        self._char_token_cache: Dict[str, Optional[int]] = {}
        self._prepare_meta_cache: Dict[int, tuple[int, str, int]] = {}
        self._beam_result_cache: OrderedDict[tuple[Any, ...], List[tuple[float, str]]] = OrderedDict()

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

    @staticmethod
    def _is_ascii_word_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch == "_")

    @classmethod
    def _trim_suffix_for_scoring(cls, suffix: str, max_units: int = 24) -> str:
        """Keep a bounded local right-context window (<=12 CJK / <=24 ASCII chars) matching Android."""
        if not suffix or max_units <= 0:
            return ""
        units = 0
        cut = 0
        n = len(suffix)
        while cut < n:
            w = 2 if ord(suffix[cut]) > 0x7F else 1
            if units + w > max_units and cut > 0:
                break
            units += w
            cut += 1
        if cut >= n:
            return suffix
        if cls._is_ascii_word_char(suffix[cut - 1]) and cls._is_ascii_word_char(suffix[cut]):
            extend_end = cut
            while (
                extend_end < n
                and extend_end - cut <= 8
                and cls._is_ascii_word_char(suffix[extend_end])
            ):
                extend_end += 1
            if extend_end == n or not cls._is_ascii_word_char(suffix[extend_end]):
                cut = extend_end
            else:
                back = cut - 1
                while back >= 0 and cls._is_ascii_word_char(suffix[back]):
                    back -= 1
                if back >= 0:
                    cut = back + 1
        return suffix[:cut].rstrip()

    def _prepare_logprob_candidates_with_meta(
        self,
        state: str,
        options: List[str],
        q: QuestionSpec,
    ) -> tuple[List[List[int]], int, tuple[str, int]]:
        raw_prefix = q.prefix or ""
        raw_suffix = q.suffix or ""
        prefix_had_space = bool(raw_prefix) and raw_prefix[-1].isspace()
        suffix_had_space = bool(raw_suffix) and raw_suffix[0].isspace()
        prefix = raw_prefix.rstrip()
        suffix_units = 18 if getattr(q, "syllables", None) else 14
        suffix = self._trim_suffix_for_scoring(raw_suffix.lstrip(), max_units=suffix_units)
        base_prefix_text = self._build_shared_context_prefix(state)
        max_tokens = max(128, self.n_ctx - 8)

        def tokenize_all(prefix_header: str) -> List[List[int]]:
            out: List[List[int]] = []
            for opt in options:
                sentence = join_with_natural_space(
                    prefix,
                    opt,
                    suffix,
                    suffix_had_space=suffix_had_space,
                    prefix_had_space=prefix_had_space,
                    glue_left=bool(getattr(q, "glueLeft", False)),
                    glue_right=bool(getattr(q, "glueRight", False)),
                )
                full_text = f"{prefix_header}{sentence}"
                out.append(self._tokenize(full_text, add_bos=True))
            return out

        used_header = base_prefix_text
        left_clipped = 0
        tokenized_opts = tokenize_all(base_prefix_text)
        # Safety clamp: if an unusually long input approaches n_ctx, gracefully drop header context
        if tokenized_opts and max(len(t) for t in tokenized_opts) > max_tokens:
            used_header = "用户输入："
            tokenized_opts = tokenize_all(used_header)
        if tokenized_opts and max(len(t) for t in tokenized_opts) > max_tokens:
            excess = max(len(t) for t in tokenized_opts) - max_tokens
            lcp_raw = self._longest_common_prefix(tokenized_opts)
            if lcp_raw > excess:
                left_clipped = excess
                tokenized_opts = [t[excess:] for t in tokenized_opts]
            else:
                left_clipped = max_tokens
                tokenized_opts = [t[-max_tokens:] for t in tokenized_opts]

        if not tokenized_opts:
            return tokenized_opts, 0, (used_header, left_clipped)
        min_len = min(len(t) for t in tokenized_opts)
        lcp = min(self._longest_common_prefix(tokenized_opts), max(0, min_len - 1))
        return tokenized_opts, lcp, (used_header, left_clipped)

    def _prepare_logprob_candidates(
        self,
        state: str,
        options: List[str],
        q: QuestionSpec,
    ) -> tuple[List[List[int]], int]:
        tokenized_opts, lcp, meta = self._prepare_logprob_candidates_with_meta(state, options, q)
        if len(self._prepare_meta_cache) > 64:
            self._prepare_meta_cache.clear()
        self._prepare_meta_cache[id(tokenized_opts)] = (len(tokenized_opts), meta[0], meta[1])
        return tokenized_opts, lcp

    def _lookup_prepare_meta(self, tokenized_opts: List[List[int]]) -> Optional[tuple[str, int]]:
        rec = self._prepare_meta_cache.get(id(tokenized_opts))
        if rec is None or rec[0] != len(tokenized_opts):
            return None
        return rec[1], rec[2]

    @staticmethod
    def _extract_span_left_right(q: QuestionSpec) -> tuple[str, str]:
        """Compute exact natural-spaced prefix/suffix fragments framing a Hanzi span candidate."""
        raw_prefix = q.prefix or ""
        raw_suffix = q.suffix or ""
        prefix_had_space = bool(raw_prefix) and raw_prefix[-1].isspace()
        suffix_had_space = bool(raw_suffix) and raw_suffix[0].isspace()
        prefix = raw_prefix.rstrip()
        suffix = raw_suffix.lstrip()
        gl = bool(getattr(q, "glueLeft", False))
        gr = bool(getattr(q, "glueRight", False))
        left_with_sentinel = join_with_natural_space(
            prefix,
            "一",
            "",
            suffix_had_space=suffix_had_space,
            prefix_had_space=prefix_had_space,
            glue_left=gl,
            glue_right=gr,
        )
        right_with_sentinel = join_with_natural_space(
            "",
            "一",
            suffix,
            suffix_had_space=suffix_had_space,
            prefix_had_space=prefix_had_space,
            glue_left=gl,
            glue_right=gr,
        )
        return left_with_sentinel[:-1], right_with_sentinel[1:]

    def _get_single_char_token_id(self, ch: str) -> Optional[int]:
        """Resolve and cache a single-token vocab ID for a Hanzi character, or None if multi-token."""
        if ch in self._char_token_cache:
            return self._char_token_cache[ch]
        toks = self._tokenize(ch, add_bos=False)
        tid = toks[0] if len(toks) == 1 else None
        self._char_token_cache[ch] = tid
        return tid

    def _detokenize_piece(self, tid: int) -> str:
        return ""

    def _prepare_span_beam_context(
        self, state: str, q: QuestionSpec
    ) -> Optional[tuple[List[int], List[List[tuple[str, int]]]]]:
        """Build `left_tokens` and deduplicated per-syllable `(char, tid)` candidates for constrained beam search."""
        syllables = getattr(q, "syllables", None)
        if not syllables or len(syllables) < 2:
            return None
        syl_cands: List[List[tuple[str, int]]] = []
        for ch_list in syllables:
            items: List[tuple[str, int]] = []
            seen_tid: set[int] = set()
            for ch in ch_list:
                tid = self._get_single_char_token_id(ch)
                if tid is not None and tid not in seen_tid:
                    seen_tid.add(tid)
                    items.append((ch, tid))
            if not items:
                return None
            syl_cands.append(items)

        left_str, _ = self._extract_span_left_right(q)
        max_tokens = max(128, self.n_ctx - 8)
        prefix_header = self._build_shared_context_prefix(state)
        left_toks = self._tokenize(f"{prefix_header}{left_str}", add_bos=True)
        beam_headroom = len(syl_cands) * 16 + 16
        if len(left_toks) + beam_headroom > max_tokens:
            left_toks = self._tokenize(f"用户输入：{left_str}", add_bos=True)
        if not left_toks or len(left_toks) + len(syl_cands) >= max_tokens:
            return None
        return left_toks, syl_cands

    def _span_token_range(
        self, state: str, q: QuestionSpec, opt: str, full_toks: List[int]
    ) -> tuple[int, int]:
        """Return `(span_start, span_end)` token indices covering `opt` inside `full_toks`."""
        left_str, _ = self._extract_span_left_right(q)
        prefix_header = self._build_shared_context_prefix(state)
        full_left = self._tokenize(f"{prefix_header}{left_str}", add_bos=True)
        if (
            prefix_header != "用户输入："
            and len(full_toks) >= len(full_left)
            and full_toks[: min(len(full_left), 4)] == full_left[: min(len(full_left), 4)]
        ):
            used_header = prefix_header
            left_toks = full_left
        else:
            used_header = "用户输入："
            left_toks = self._tokenize(f"{used_header}{left_str}", add_bos=True)
        left_opt_toks = self._tokenize(f"{used_header}{left_str}{opt}", add_bos=True)
        min_hdr_match = min(max(1, len(left_toks) - 1), 3)
        matched_prefix = self._longest_common_prefix([left_toks, full_toks])
        if matched_prefix < min_hdr_match:
            # Left-truncated prompt: prefix tokens no longer align with left_toks
            return len(full_toks), len(full_toks)
        span_start = max(1, matched_prefix)
        span_end = min(len(full_toks), len(left_opt_toks))
        if span_end <= span_start:
            span_end = min(len(full_toks), span_start + 1)
        return span_start, span_end

    def _nll_stats_from_token_lps(
        self, opt: str, full_toks: List[int], span_start: int, span_end: int, token_lps: Dict[int, float]
    ) -> tuple[float, float]:
        tok_nlls: List[float] = []
        norm_nlls: List[float] = []
        for pos in range(span_start, span_end):
            lp = token_lps.get(pos)
            if lp is None:
                continue
            val = -float(lp)
            tok_nlls.append(val)
            piece = self._detokenize_piece(full_toks[pos])
            norm_nlls.append(self._normalize_token_surprisal(val, piece))
        if not tok_nlls:
            return 0.0, 0.0
        char_len = max(1, len(opt))
        return sum(tok_nlls) / char_len, max(norm_nlls)

    def _should_trigger_span_beam(self, q: QuestionSpec, mean_nll: float, max_norm_nll: float) -> bool:
        syllables = getattr(q, "syllables", None)
        if not syllables or len(syllables) < 2:
            return False
        mean_trigger = (
            self.SPAN_BEAM_SHORT_MEAN_NLL_TRIGGER
            if len(syllables) == 2
            else self.SPAN_BEAM_MEAN_NLL_TRIGGER
        )
        return (
            max_norm_nll >= self.SPAN_BEAM_MAX_NORM_NLL_TRIGGER
            or mean_nll >= mean_trigger
        )

    def _prune_final_beam_candidates(
        self, cands: List[tuple[float, str]]
    ) -> List[tuple[float, str]]:
        """Prune low-probability beam tail beyond `SPAN_BEAM_FINAL_OUTPUT_MARGIN` of top-0
        so Step-3 incremental rescoring skips dominated candidates (e.g. 14-nat losers)."""
        if not cands:
            return []
        best_sc = cands[0][0]
        cap = max(1, self.SPAN_BEAM_TOP_FINAL)
        out = [cands[0]]
        for item in cands[1:cap]:
            if item[0] >= best_sc - self.SPAN_BEAM_FINAL_OUTPUT_MARGIN:
                out.append(item)
            else:
                break
        return out

    @staticmethod
    def _build_beam_cache_key(state: str, q: QuestionSpec) -> Optional[tuple[Any, ...]]:
        syllables = getattr(q, "syllables", None)
        if not syllables or len(syllables) < 2:
            return None
        return (
            state,
            q.prefix or "",
            bool(getattr(q, "glueLeft", False)),
            tuple(tuple(slot) for slot in syllables),
        )

    def _get_cached_beam_result(self, key: Optional[tuple[Any, ...]]) -> Optional[List[tuple[float, str]]]:
        if key is None:
            return None
        cached = self._beam_result_cache.get(key)
        if cached is not None:
            self._beam_result_cache.move_to_end(key)
            return list(cached)
        return None

    def _put_cached_beam_result(
        self, key: Optional[tuple[Any, ...]], beams: List[tuple[float, str]]
    ) -> None:
        if key is None or not beams:
            return
        self._beam_result_cache[key] = list(beams)
        self._beam_result_cache.move_to_end(key)
        while len(self._beam_result_cache) > self.SPAN_BEAM_CACHE_MAX_ENTRIES:
            self._beam_result_cache.popitem(last=False)

    def _maybe_abstain_junk_span(
        self,
        q: QuestionSpec,
        options: List[str],
        raw_scores: List[float],
        mean_nll: float,
        max_norm_nll: float,
    ) -> Optional[Dict[str, Any]]:
        """Guard Pass-1 against drifting `q.current` onto another high-NLL junk homophone."""
        cur = q.current or ""
        if not cur or cur not in options or len(options) <= 1:
            return None
        best_idx = max(range(len(raw_scores)), key=raw_scores.__getitem__)
        if options[best_idx] == cur:
            return None
        if mean_nll < self.SPAN_JUNK_MEAN_NLL or max_norm_nll < self.SPAN_JUNK_MAX_NORM_NLL:
            return None
        cur_idx = options.index(cur)
        if raw_scores[best_idx] - raw_scores[cur_idx] < self.SPAN_JUNK_MIN_RAW_GAIN:
            # Keep `cur` as no-op answer, while preserving calibrated low confidence (< 0.85)
            # so downstream stale-prefix cascade refresh can re-score once left context stabilizes.
            probs_list = softmax_scores(raw_scores, temperature=1.0)
            probs = {opt: round(float(p), 4) for opt, p in zip(options, probs_list)}
            conf = min(0.49, round(float(probs_list[cur_idx]), 4))
            return {
                "type": "choice",
                "answer": cur,
                "confidence": conf,
                "probabilities": probs,
            }
        return None

    def _score_choice_sequences(
        self,
        tokenized_opts: List[List[int]],
        lcp: int,
        has_syllables: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[List[float], List[Dict[int, float]]]:
        raise NotImplementedError

    def _ensure_span_token_lps(
        self,
        full_toks: List[int],
        span_start: int,
        span_end: int,
        token_lps: Dict[int, float],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[int, float]:
        return token_lps

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
        cancel_event: Optional[threading.Event] = None,
        prepared: Optional[tuple[List[List[int]], int]] = None,
        _allow_beam: bool = True,
        _beam_searched: bool = False,
    ) -> Dict[str, Any]:
        options = list(q.options)
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        beam_searched = _beam_searched
        has_syllables = bool(getattr(q, "syllables", None))
        tokenized_opts, lcp = (
            prepared if prepared is not None else self._prepare_logprob_candidates(state, options, q)
        )
        meta_init = self._lookup_prepare_meta(tokenized_opts)
        raw_scores, per_pos_lps = self._score_choice_sequences(
            tokenized_opts, lcp, has_syllables, cancel_event
        )

        can_measure_nll = meta_init is None or meta_init[1] == 0
        if has_syllables and can_measure_nll and raw_scores and len(tokenized_opts) == len(options):
            best_idx = max(range(len(raw_scores)), key=raw_scores.__getitem__)
            best_toks = tokenized_opts[best_idx]
            s_start, s_end = self._span_token_range(state, q, options[best_idx], best_toks)
            init_lps = per_pos_lps[best_idx] if best_idx < len(per_pos_lps) else {}
            tok_lps = self._ensure_span_token_lps(
                best_toks, s_start, s_end, init_lps, cancel_event=cancel_event
            )
            mean_nll, max_norm_nll = self._nll_stats_from_token_lps(
                options[best_idx], best_toks, s_start, s_end, tok_lps
            )
            if _allow_beam and self._should_trigger_span_beam(q, mean_nll, max_norm_nll):
                beam_key = self._build_beam_cache_key(state, q)
                beams = self._get_cached_beam_result(beam_key)
                if beams is None:
                    beams = self._beam_search_span(state, q, cancel_event=cancel_event)
                    self._put_cached_beam_result(beam_key, beams)
                if beams:
                    beam_searched = True
                extra_opts = [txt for _, txt in beams if txt and txt not in options]
                if extra_opts:
                    tokenized_extra, _, meta_extra = self._prepare_logprob_candidates_with_meta(
                        state, extra_opts, q
                    )
                    can_reuse_init = False
                    lcp_all = 0
                    if (
                        len(tokenized_extra) == len(extra_opts)
                        and lcp > 0
                        and meta_extra[1] == 0
                        and (
                            meta_init == meta_extra
                            or (
                                meta_init is None
                                and len(tokenized_opts[0]) <= max(128, self.n_ctx - 8)
                                and (
                                    tokenized_opts[0][
                                        : max(1, len(self._tokenize(meta_extra[0], add_bos=True)) - 1)
                                    ]
                                    == self._tokenize(meta_extra[0], add_bos=True)[:-1]
                                )
                            )
                        )
                    ):
                        min_all_len = min(
                            min(len(t) for t in tokenized_opts),
                            min(len(t) for t in tokenized_extra),
                        )
                        lcp_all = min(
                            lcp,
                            self._longest_common_prefix([tokenized_opts[0]] + tokenized_extra),
                            max(0, min_all_len - 1),
                        )
                        can_reuse_init = (
                            lcp_all > 0
                            and tokenized_opts[0][:lcp_all] == tokenized_extra[0][:lcp_all]
                        )

                    if can_reuse_init:
                        if lcp_all == lcp:
                            extra_scores, extra_pos_lps = self._score_choice_sequences(
                                tokenized_extra, lcp_all, has_syllables, cancel_event
                            )
                            raw_scores = list(raw_scores) + extra_scores
                            base_pos_lps = list(per_pos_lps) if per_pos_lps else [{} for _ in options]
                            per_pos_lps = base_pos_lps + extra_pos_lps
                        else:
                            eval_toks = [tokenized_opts[0][:lcp]] + tokenized_extra
                            eval_scores, eval_pos_lps = self._score_choice_sequences(
                                eval_toks, lcp_all, has_syllables, cancel_event
                            )
                            shared_delta = eval_scores[0]
                            raw_scores = [sc + shared_delta for sc in raw_scores] + eval_scores[1:]
                            bridge_map = eval_pos_lps[0] if eval_pos_lps else {}
                            base_pos_lps = (
                                [{**bridge_map, **p} for p in per_pos_lps]
                                if per_pos_lps
                                else [dict(bridge_map) for _ in options]
                            )
                            per_pos_lps = base_pos_lps + eval_pos_lps[1:]

                        options = list(options) + extra_opts
                        tokenized_opts = list(tokenized_opts) + tokenized_extra
                        best_idx = max(range(len(raw_scores)), key=raw_scores.__getitem__)
                        best_toks = tokenized_opts[best_idx]
                        s_start, s_end = self._span_token_range(state, q, options[best_idx], best_toks)
                        post_lps = per_pos_lps[best_idx] if best_idx < len(per_pos_lps) else {}
                        tok_lps = self._ensure_span_token_lps(
                            best_toks, s_start, s_end, post_lps, cancel_event=cancel_event
                        )
                        mean_nll, max_norm_nll = self._nll_stats_from_token_lps(
                            options[best_idx], best_toks, s_start, s_end, tok_lps
                        )
                    else:
                        q_aug = QuestionSpec(
                            type=q.type,
                            instructions=q.instructions,
                            options=list(options) + extra_opts,
                            prefix=q.prefix,
                            suffix=q.suffix,
                            current=q.current,
                            glueLeft=q.glueLeft,
                            glueRight=q.glueRight,
                            uncertain=q.uncertain,
                            syllables=q.syllables,
                        )
                        return self.score_choice_logprob(
                            state,
                            q_aug,
                            temperature,
                            cancel_event=cancel_event,
                            prepared=None,
                            _allow_beam=False,
                            _beam_searched=True,
                        )
            abstained = self._maybe_abstain_junk_span(q, options, raw_scores, mean_nll, max_norm_nll)
            if abstained is not None:
                return abstained

        result = self._format_choice_result(options, raw_scores, temperature)
        if beam_searched and isinstance(result, dict):
            result["beam_searched"] = True
        return result

    @staticmethod
    def _check_cancelled(cancel_event: Optional[threading.Event]) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise RequestCancelledError("OpenJev request cancelled")

    @contextlib.contextmanager
    def _acquire_engine_lock(self, cancel_event: Optional[threading.Event]) -> Any:
        if cancel_event is None:
            self.lock.acquire()
            try:
                yield
            finally:
                self.lock.release()
            return
        while True:
            self._check_cancelled(cancel_event)
            if self.lock.acquire(timeout=0.02):
                break
        try:
            self._check_cancelled(cancel_event)
            yield
        finally:
            self.lock.release()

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

    @staticmethod
    def _parse_seg_range(qid: str) -> Optional[range]:
        if qid.startswith("seg-"):
            try:
                idx = int(qid[4:])
                return range(idx, idx + 1)
            except ValueError:
                return None
        if qid.startswith("span:"):
            parts = qid[5:].split("..")
            if len(parts) == 2:
                try:
                    s, e = int(parts[0]), int(parts[1])
                    if e >= s:
                        return range(s, e + 1)
                except ValueError:
                    return None
        if qid.startswith("joint:"):
            parts = qid[6:].split(":")
            if len(parts) == 2:
                try:
                    s, e = int(parts[0]), int(parts[1])
                    return range(s, s + 1) if e < s else range(s, e + 1)
                except ValueError:
                    return None
        return None

    def _build_audit_prompt_and_spans(
        self,
        state: str,
        choice_items: List[tuple[int, str, QuestionSpec]],
    ) -> Optional[tuple[str, List[tuple[int, int]]]]:
        """Assemble canonical full sentence prompt + exact char ranges for each choice item."""
        header = self._build_shared_context_prefix(state)
        best_sentence = ""
        for _, _, q in choice_items:
            cur = q.current or ""
            if not cur:
                continue
            raw_prefix = q.prefix or ""
            raw_suffix = q.suffix or ""
            cand = join_with_natural_space(
                raw_prefix.rstrip(),
                cur,
                raw_suffix.lstrip(),
                suffix_had_space=bool(raw_suffix) and raw_suffix[0].isspace(),
                prefix_had_space=bool(raw_prefix) and raw_prefix[-1].isspace(),
                glue_left=bool(getattr(q, "glueLeft", False)),
                glue_right=bool(getattr(q, "glueRight", False)),
            )
            if len(cand) > len(best_sentence):
                best_sentence = cand
        if not best_sentence:
            return None

        full_prompt = f"{header}{best_sentence}"
        header_len = len(header)
        char_spans: List[tuple[int, int]] = []
        aligned = 0
        for _, _, q in choice_items:
            cur = q.current or ""
            if not cur:
                char_spans.append((-1, -1))
                continue
            raw_prefix = q.prefix or ""
            prefix_plus_cur = join_with_natural_space(
                raw_prefix.rstrip(),
                cur,
                "",
                suffix_had_space=False,
                prefix_had_space=bool(raw_prefix) and raw_prefix[-1].isspace(),
                glue_left=bool(getattr(q, "glueLeft", False)),
                glue_right=False,
            )
            end_in_sent = len(prefix_plus_cur)
            start_in_sent = end_in_sent - len(cur)
            if (
                start_in_sent >= 0
                and end_in_sent <= len(best_sentence)
                and best_sentence[start_in_sent:end_in_sent] == cur
            ):
                char_spans.append((header_len + start_in_sent, header_len + end_in_sent))
                aligned += 1
            else:
                char_spans.append((-1, -1))

        if aligned == 0:
            return None
        return full_prompt, char_spans

    def _audit_spans_surprisal(
        self,
        full_prompt: str,
        span_char_ranges: List[tuple[int, int]],
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[List[float]]:
        """Single-pass full-sentence per-span surprisal (`own_max + 0.50 * next_token`)."""
        return None

    @staticmethod
    def _cjk_char_count(text: str) -> int:
        """Count Han characters in a token slice for BPE multi-char surprisal normalization."""
        return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")

    @classmethod
    def _normalize_token_surprisal(cls, raw_surprisal: float, token_text: str) -> float:
        """Scale multi-Han BPE token surprisal sublinearly (by sqrt(cjk_chars)) so long fluent words do not starve typos while 2-char merged-token errors stay above MIN_SLOT_SUSPICION."""
        cjk_n = cls._cjk_char_count(token_text)
        return raw_surprisal / math.sqrt(cjk_n) if cjk_n >= 2 else raw_surprisal

    @staticmethod
    def _compute_span_suspicions(
        begin: int,
        n_tokens: int,
        tok_ranges: List[tuple[int, int]],
        span_ranges: List[tuple[int, int]],
        norm_surp_by_tok: List[float],
    ) -> List[float]:
        """Aggregate length-normalized token surprisals into `own_max + 0.50 * next_token` per span."""
        suspicions: List[float] = []
        for s_off, e_off in span_ranges:
            if s_off < 0 or e_off <= s_off:
                suspicions.append(100.0)
                continue
            own_max = -1.0
            last_own = -1
            for t in range(begin, n_tokens):
                ts, te = tok_ranges[t]
                if te <= ts:
                    continue
                if te > s_off and ts < e_off:
                    if norm_surp_by_tok[t] > own_max:
                        own_max = norm_surp_by_tok[t]
                    last_own = t
            if last_own < 0:
                suspicions.append(100.0)
                continue
            next_surp = 4.0
            for t in range(last_own + 1, n_tokens):
                ts, te = tok_ranges[t]
                if te > ts and ts >= e_off:
                    next_surp = norm_surp_by_tok[t]
                    break
            suspicions.append(own_max + 0.50 * next_surp)
        return suspicions

    def _select_triaged_choice_indices(
        self,
        choice_items: List[tuple[int, str, QuestionSpec]],
        suspicions: List[float],
    ) -> tuple[set[int], List[tuple[int, str, QuestionSpec]]]:
        """Select high-suspicion + uncertain/coupled choice items for Stage-2 deep logprob scoring."""
        n = len(choice_items)
        if n < self.MIN_QUESTIONS_FOR_TRIAGE or len(suspicions) != n:
            return set(range(n)), []

        kept: set[int] = set()
        flagged_segs: set[int] = set()

        def mark_kept(idx: int) -> None:
            kept.add(idx)
            seg_range = self._parse_seg_range(choice_items[idx][1])
            if seg_range is not None:
                flagged_segs.update(seg_range)

        # Compute effective priority score: Stage-1 surprisal + modest prior bonus for uncertain/bilingual slots
        # so healthy early `uncertain` segments (e.g. surprisal=2.8) NEVER crowd out real late errors!
        effective_scores: List[float] = []
        for i, (_, _, q) in enumerate(choice_items):
            has_bilingual_opt = any(CJK_RE.search(o) for o in q.options) and any(
                ASCII_WORD_RE.search(o) and not CJK_RE.search(o) for o in q.options
            )
            bonus = 0.0
            if bool(getattr(q, "uncertain", False)):
                bonus += 1.5
            if has_bilingual_opt:
                bonus += 2.0
            effective_scores.append(suspicions[i] + bonus)

        # 1. Always preserve coupled joint questions (`joint:*`) and unaligned spans (`suspicion >= 99`)
        for i, (_, qid, _) in enumerate(choice_items):
            if qid.startswith("joint:") or suspicions[i] >= 99.0:
                mark_kept(i)

        # 2. Rank single-segment slots by Stage-1 effective suspicion descending
        has_any_slot = any(
            not qid.startswith("span:") and not qid.startswith("joint:")
            for _, qid, _ in choice_items
        )
        slot_indices = [
            i
            for i, (_, qid, _) in enumerate(choice_items)
            if i not in kept and not qid.startswith("span:") and not qid.startswith("joint:")
        ]
        slot_indices.sort(key=lambda i: effective_scores[i], reverse=True)

        kept_slots = sum(
            1
            for i in kept
            if not choice_items[i][1].startswith("span:")
            and not choice_items[i][1].startswith("joint:")
        )
        for i in slot_indices:
            if kept_slots >= self.MAX_TRIAGE_SLOTS or len(kept) >= self.MAX_TRIAGE_TOTAL:
                break
            if effective_scores[i] >= self.MIN_SLOT_SUSPICION or kept_slots < 2:
                mark_kept(i)
                kept_slots += 1

        # 3. Rank multi-segment spans, prioritizing spans overlapping flagged slots.
        # In span-only requests (`buildOpenJevSpanRequest`), grant full slot budget instead of capping at 2.
        effective_max_spans = self.MAX_TRIAGE_SPANS if has_any_slot else self.MAX_TRIAGE_SLOTS
        span_indices = [
            i
            for i, (_, qid, _) in enumerate(choice_items)
            if i not in kept and qid.startswith("span:")
        ]
        span_indices.sort(
            key=lambda i: (
                1
                if (
                    (sr := self._parse_seg_range(choice_items[i][1])) is not None
                    and any(s in flagged_segs for s in sr)
                )
                else 0,
                effective_scores[i],
            ),
            reverse=True,
        )

        kept_spans = sum(1 for i in kept if choice_items[i][1].startswith("span:"))
        for i in span_indices:
            if kept_spans >= effective_max_spans or len(kept) >= self.MAX_TRIAGE_TOTAL:
                break
            sr = self._parse_seg_range(choice_items[i][1])
            overlaps_flagged = sr is not None and any(s in flagged_segs for s in sr)
            if overlaps_flagged or effective_scores[i] >= self.MIN_SPAN_SUSPICION or (not has_any_slot and kept_spans < 2):
                mark_kept(i)
                kept_spans += 1

        # Never return fake `0.92` settled confidence on overflow high-suspicion items!
        skipped_healthy: List[tuple[int, str, QuestionSpec]] = []
        for i in range(n):
            if i in kept:
                continue
            qid_i = choice_items[i][1]
            if qid_i.startswith("span:"):
                sr = self._parse_seg_range(qid_i)
                overlaps_flagged = sr is not None and any(s in flagged_segs for s in sr)
                is_healthy = (
                    not overlaps_flagged
                    and suspicions[i] < self.MIN_SPAN_SUSPICION
                    and effective_scores[i] < self.MIN_SPAN_SUSPICION
                )
            else:
                is_healthy = (
                    suspicions[i] < self.MIN_SLOT_SUSPICION
                    and effective_scores[i] < self.MIN_SLOT_SUSPICION
                )
            if is_healthy:
                skipped_healthy.append(choice_items[i])
        return kept, skipped_healthy

    def evaluate(
        self,
        req: SystemOneRequest,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        mode = req.mode or self.default_mode
        temp = req.temperature if req.temperature is not None else self.temperature
        results_by_qid: Dict[str, Any] = {}

        with self._acquire_engine_lock(cancel_event):
            items = list(req.questions.items())
            logprob_batch: List[tuple[tuple[int, ...], int, str, QuestionSpec, Optional[tuple[List[List[int]], int]]]] = []
            other_items: List[tuple[str, QuestionSpec]] = []

            if mode == "logprob":
                choice_items: List[tuple[int, str, QuestionSpec]] = []
                for orig_idx, (qid, q) in enumerate(items):
                    self._check_cancelled(cancel_event)
                    if (
                        q.type == "choice"
                        and len(q.options) > 1
                        and not (q.prefix is None and q.suffix is None)
                    ):
                        choice_items.append((orig_idx, qid, q))
                    else:
                        other_items.append((qid, q))

                # Stage-1 Single-Pass Surprisal Audit + Stage-2 Focused Triage
                active_choice_items = choice_items
                if self.triage_enabled and len(choice_items) >= self.MIN_QUESTIONS_FOR_TRIAGE:
                    audit_in = self._build_audit_prompt_and_spans(req.state, choice_items)
                    if audit_in is not None:
                        full_prompt, char_spans = audit_in
                        suspicions = self._audit_spans_surprisal(
                            full_prompt,
                            char_spans,
                            cancel_event=cancel_event,
                        )
                        if suspicions is not None and len(suspicions) == len(choice_items):
                            kept_indices, skipped_healthy = self._select_triaged_choice_indices(
                                choice_items,
                                suspicions,
                            )
                            active_choice_items = [
                                choice_items[i] for i in range(len(choice_items)) if i in kept_indices
                            ]
                            for _, qid, q in skipped_healthy:
                                cur = q.current or ""
                                if cur and cur in q.options:
                                    results_by_qid[qid] = {
                                        "type": "choice",
                                        "answer": cur,
                                        "confidence": 0.92,
                                        "probabilities": {cur: 0.92},
                                    }

                choice_count = len(active_choice_items)
                for orig_idx, qid, q in active_choice_items:
                    self._check_cancelled(cancel_event)
                    if choice_count >= 2:
                        toks, lcp = self._prepare_logprob_candidates(req.state, list(q.options), q)
                        prefix_key = tuple(toks[0][:lcp]) if lcp > 0 and toks else ()
                        logprob_batch.append((prefix_key, orig_idx, qid, q, (toks, lcp)))
                    else:
                        logprob_batch.append(((), orig_idx, qid, q, None))
                if len(logprob_batch) >= 2:
                    logprob_batch.sort(key=lambda item: (item[0], item[1]))
            else:
                other_items = items

            for _, _, qid, q, prep in logprob_batch:
                self._check_cancelled(cancel_event)
                results_by_qid[qid] = self.score_choice_logprob(
                    req.state,
                    q,
                    temp,
                    cancel_event=cancel_event,
                    prepared=prep,
                )

            for qid, q in other_items:
                self._check_cancelled(cancel_event)
                if q.type == "noul":
                    results_by_qid[qid] = self.score_noul(req.state, q, temp)
                elif q.type == "choice" and q.options:
                    if mode == "direct_letter" or (q.prefix is None and q.suffix is None):
                        results_by_qid[qid] = self.score_choice_direct_letter(req.state, qid, q, temp)
                    else:
                        results_by_qid[qid] = self.score_choice_logprob(
                            req.state, q, temp, cancel_event=cancel_event
                        )

        answers = {qid: results_by_qid[qid] for qid, _ in items if qid in results_by_qid}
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
        triage_enabled: bool = True,
    ) -> None:
        if np is None:
            raise RuntimeError("numpy is required for the llama-cpp backend.")
        from llama_cpp import Llama

        super().__init__(
            model_name=model_name,
            default_mode=default_mode,
            temperature=temperature,
            n_ctx=n_ctx,
            triage_enabled=triage_enabled,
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
        self._unified_kv_seqs: int = 0
        self._beam_mem: Any = None
        self._beam_batch: Any = None
        self._n_vocab: int = 0
        self._init_readout_token_ids()
        self._init_unified_kv_context(max_seqs=36)

    def _init_unified_kv_context(self, max_seqs: int = 36) -> None:
        """Enable unified multi-sequence KV sharing for batched phonetic beam search when supported."""
        self._unified_kv_seqs = 0
        self._beam_mem = None
        self._beam_batch = None
        try:
            import llama_cpp
            import llama_cpp._internals as li

            required_funcs = (
                "llama_memory_clear",
                "llama_memory_seq_cp",
                "llama_memory_seq_rm",
                "llama_n_seq_max",
                "llama_get_logits_ith",
                "llama_decode",
            )
            if not all(hasattr(llama_cpp, fn) for fn in required_funcs):
                return
            if not hasattr(self.llm, "context_params") or not hasattr(self.llm, "_ctx") or not hasattr(self.llm, "_stack"):
                return
            field_names = {f[0] for f in getattr(self.llm.context_params, "_fields_", ())}
            if "kv_unified" not in field_names or "n_seq_max" not in field_names:
                return
            if not hasattr(self.llm._ctx, "memory") or not hasattr(self.llm._ctx, "ctx"):
                return
            max_par = int(llama_cpp.llama_max_parallel_sequences()) if hasattr(llama_cpp, "llama_max_parallel_sequences") else max_seqs
            n_seqs = min(max_seqs, max_par)
            if n_seqs < 24:
                return

            orig_seq_max = int(self.llm.context_params.n_seq_max)
            orig_kv_unified = bool(self.llm.context_params.kv_unified)
            self.llm._ctx.close()
            try:
                self.llm.context_params.n_seq_max = n_seqs
                self.llm.context_params.kv_unified = True
                self.llm._ctx = self.llm._stack.enter_context(
                    contextlib.closing(
                        li.LlamaContext(
                            model=self.llm._model,
                            params=self.llm.context_params,
                            verbose=False,
                        )
                    )
                )
                mem = getattr(self.llm._ctx, "memory", None)
                ctx_handle = getattr(self.llm._ctx, "ctx", None)
                actual_seqs = int(llama_cpp.llama_n_seq_max(ctx_handle)) if ctx_handle is not None else 0
                if mem is None or actual_seqs < 24:
                    raise RuntimeError("Unified KV context missing memory handle or sequence capacity")
                actual_n_ctx = int(self.llm.n_ctx())
                batch = li.LlamaBatch(
                    n_tokens=max(actual_n_ctx, 512),
                    embd=0,
                    n_seq_max=n_seqs,
                    verbose=False,
                )
                if hasattr(batch, "close"):
                    batch = self.llm._stack.enter_context(contextlib.closing(batch))
                self.n_ctx = actual_n_ctx
                self.llm.n_tokens = 0
                self._beam_mem = mem
                self._beam_batch = batch
                self._unified_kv_seqs = actual_seqs
                self._n_vocab = int(self.llm.n_vocab())
            except Exception:
                self.llm.context_params.n_seq_max = orig_seq_max
                self.llm.context_params.kv_unified = orig_kv_unified
                if getattr(self.llm._ctx, "ctx", None) is None:
                    self.llm._ctx = self.llm._stack.enter_context(
                        contextlib.closing(
                            li.LlamaContext(
                                model=self.llm._model,
                                params=self.llm.context_params,
                                verbose=False,
                            )
                        )
                    )
                self.llm.n_tokens = 0
                self._unified_kv_seqs = 0
                self._beam_mem = None
                self._beam_batch = None
        except Exception:
            self._unified_kv_seqs = 0
            self._beam_mem = None
            self._beam_batch = None

    def _decode_unified_kv_tokens(
        self,
        seq_id: int,
        tokens: List[int],
        start_pos: int,
        n_batch_cap: int,
        logit_last_only: bool = True,
    ) -> int:
        """Decode `tokens` on unified KV sequence `seq_id` chunked by `n_batch_cap`. Returns last chunk length."""
        import llama_cpp

        if not tokens:
            return 0
        b = self._beam_batch.batch
        ctx = self.llm._ctx.ctx
        pos_cursor = start_pos
        last_chunk_len = 0
        for d_off in range(0, len(tokens), n_batch_cap):
            sub = tokens[d_off : d_off + n_batch_cap]
            b.n_tokens = len(sub)
            is_final_chunk = (d_off + len(sub)) == len(tokens)
            for idx, tid in enumerate(sub):
                b.token[idx] = tid
                b.pos[idx] = pos_cursor + idx
                b.n_seq_id[idx] = 1
                b.seq_id[idx][0] = seq_id
                b.logits[idx] = (
                    1 if (not logit_last_only or (is_final_chunk and idx == len(sub) - 1)) else 0
                )
            if llama_cpp.llama_decode(ctx, b) != 0:
                raise RuntimeError(f"llama_decode failed on seq {seq_id} at pos {pos_cursor}")
            pos_cursor += len(sub)
            last_chunk_len = len(sub)
        return last_chunk_len

    def _detokenize_piece(self, tid: int) -> str:
        try:
            return self.llm.detokenize([tid]).decode("utf-8", errors="ignore")
        except Exception:
            return ""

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

    def _sum_logprobs_vectorized(
        self,
        scores_mat: Any,
        tokens: List[int],
        start_pos: int,
        return_per_pos: bool = False,
    ) -> Any:
        """Vectorized float64 log-softmax over only the scored token positions."""
        begin = max(1, start_pos)
        n = len(tokens)
        if begin >= n:
            return (0.0, {}) if return_per_pos else 0.0
        rows = scores_mat[begin - 1 : n - 1].astype(np.float64, copy=False)
        targets = np.asarray(tokens[begin:n], dtype=np.int64)
        max_vals = np.max(rows, axis=1, keepdims=True)
        lse = max_vals[:, 0] + np.log(np.sum(np.exp(rows - max_vals), axis=1))
        chosen = rows[np.arange(len(targets)), targets]
        lps = chosen - lse
        total = float(np.sum(lps))
        if not return_per_pos:
            return total
        per_pos = {begin + idx: float(val) for idx, val in enumerate(lps.tolist())}
        return total, per_pos

    def _fill_prefix_span_token_lps(
        self,
        full_toks: List[int],
        span_start: int,
        span_end: int,
        token_lps: Dict[int, float],
    ) -> None:
        """Backfill token logprobs inside `[span_start..span_end)` when options shared span prefix chars."""
        missing = [p for p in range(max(1, span_start), min(len(full_toks), span_end)) if p not in token_lps]
        if not missing:
            return
        max_pos = max(missing)
        eval_seq = full_toks[:max_pos]
        if not eval_seq:
            return
        eval_start = max(0, min(missing) - 1)
        prev = self._cached_tokens
        keep = 0
        max_keep = min(len(prev), eval_start)
        while keep < max_keep and prev[keep] == eval_seq[keep]:
            keep += 1
        self._cached_tokens = []
        if keep > 0 and self.llm._ctx.kv_cache_seq_rm(0, keep, -1) is not False:
            self.llm.n_tokens = keep
            self._eval_llama_tokens(eval_seq[keep:])
        else:
            keep = 0
            self.llm.reset()
            self._eval_llama_tokens(eval_seq)
        self._cached_tokens = list(eval_seq)
        _, backfilled = self._sum_logprobs_vectorized(
            self.llm.scores, full_toks[: max_pos + 1], max(1, keep + 1), return_per_pos=True
        )
        token_lps.update(backfilled)

    def _beam_search_span(
        self,
        state: str,
        q: QuestionSpec,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[tuple[float, str]]:
        """Constrained phonetic beam search over `q.syllables` using batched unified KV or seq-0 fallback."""
        prep = self._prepare_span_beam_context(state, q)
        if prep is None:
            return []
        left_toks, syl_cands = prep
        L = len(syl_cands)
        widths = self.SPAN_BEAM_WIDTHS
        max_per_stem = self.SPAN_BEAM_MAX_PER_STEM
        prune_margin = self.SPAN_BEAM_PRUNE_MARGIN
        top_final = self.SPAN_BEAM_TOP_FINAL

        n_batch_cap = min(max(self.n_ctx, 512), max(1, int(getattr(self.llm, "n_batch", 512))))
        half_bank = self._unified_kv_seqs // 2
        beam_step_cells = sum(min(widths[min(s, len(widths) - 1)], half_bank) for s in range(L)) if half_bank > 0 else 0

        # Fast path: unified multi-sequence KV sharing (`llama_decode` batched across all active beams)
        if (
            self._unified_kv_seqs >= 32
            and self._beam_mem is not None
            and self._beam_batch is not None
            and max(widths) <= min(half_bank, n_batch_cap)
            and len(left_toks) + beam_step_cells + 4 <= self.n_ctx
        ):
            import llama_cpp

            mem = self._beam_mem
            b = self._beam_batch.batch
            n_vocab = self._n_vocab or int(self.llm.n_vocab())
            self._cached_tokens = []
            try:
                llama_cpp.llama_memory_clear(mem, True)
                self.llm.n_tokens = 0
                base_len = len(left_toks)
                last_chunk_len = self._decode_unified_kv_tokens(
                    seq_id=0,
                    tokens=left_toks,
                    start_pos=0,
                    n_batch_cap=n_batch_cap,
                    logit_last_only=True,
                )

                ptr0 = llama_cpp.llama_get_logits_ith(self.llm._ctx.ctx, last_chunk_len - 1)
                row0 = np.ctypeslib.as_array(ptr0, shape=(n_vocab,)).astype(np.float64, copy=True)
                mx0 = np.max(row0)
                lse0 = mx0 + np.log(np.sum(np.exp(row0 - mx0)))
                beams = sorted(
                    [(float(row0[tid] - lse0), ch, [tid]) for ch, tid in syl_cands[0]],
                    key=lambda x: x[0],
                    reverse=True,
                )[: min(widths[0], half_bank)]

                for bi in range(1, len(beams)):
                    llama_cpp.llama_memory_seq_cp(mem, 0, bi, 0, base_len)
                active_seqs = list(range(len(beams)))
                pos = base_len

                for step in range(1, L):
                    self._check_cancelled(cancel_event)
                    b_cur = len(beams)
                    b.n_tokens = b_cur
                    for i in range(b_cur):
                        b.token[i] = beams[i][2][-1]
                        b.pos[i] = pos
                        b.n_seq_id[i] = 1
                        b.seq_id[i][0] = active_seqs[i]
                        b.logits[i] = 1
                    if llama_cpp.llama_decode(self.llm._ctx.ctx, b) != 0:
                        raise RuntimeError(f"llama_decode failed on beam step {step}")
                    pos += 1

                    cands: List[tuple[float, str, List[int], int]] = []
                    ct = syl_cands[step]
                    tids_arr = np.asarray([tid for _, tid in ct], dtype=np.int64)
                    for i in range(b_cur):
                        ptr_i = llama_cpp.llama_get_logits_ith(self.llm._ctx.ctx, i)
                        row = np.ctypeslib.as_array(ptr_i, shape=(n_vocab,)).astype(np.float64, copy=False)
                        mx = np.max(row)
                        rlse = mx + np.log(np.sum(np.exp(row - mx)))
                        lps = row[tids_arr] - rlse
                        sc_i, txt_i, tids_i = beams[i]
                        stem_exts = [
                            (sc_i + float(lps[k]), txt_i + ct[k][0], tids_i + [ct[k][1]], active_seqs[i])
                            for k in range(len(ct))
                        ]
                        stem_exts.sort(key=lambda x: x[0], reverse=True)
                        cands.extend(stem_exts[:max_per_stem])

                    cands.sort(key=lambda x: x[0], reverse=True)
                    if step == L - 1:
                        return self._prune_final_beam_candidates([(c[0], c[1]) for c in cands[:top_final]])

                    w = min(widths[min(step, len(widths) - 1)], half_bank)
                    best_sc = cands[0][0] if cands else -1e9
                    kept = [c for c in cands[:w] if c[0] >= best_sc - prune_margin] or cands[:1]
                    next_bank = half_bank if active_seqs[0] < half_bank else 0
                    next_seqs = [next_bank + j for j in range(len(kept))]
                    for j, c in enumerate(kept):
                        llama_cpp.llama_memory_seq_cp(mem, c[3], next_seqs[j], 0, pos)
                    for old_s in active_seqs:
                        llama_cpp.llama_memory_seq_rm(mem, old_s, -1, -1)
                    active_seqs = next_seqs
                    beams = [(c[0], c[1], c[2]) for c in kept]

                return self._prune_final_beam_candidates([(b_item[0], b_item[1]) for b_item in beams[:top_final]])
            finally:
                llama_cpp.llama_memory_clear(mem, True)
                self.llm.n_tokens = 0
                self._cached_tokens = []

        # Clean seq=0 fallback if unified KV is unavailable (always trims padding cleanly)
        self._cached_tokens = []
        self.llm.reset()
        self._eval_llama_tokens(left_toks)
        base_len = len(left_toks)
        logits0 = self.llm.scores[base_len - 1].astype(np.float64, copy=False).copy()
        if int(getattr(self.llm, "n_tokens", 0)) > base_len:
            if self.llm._ctx.kv_cache_seq_rm(0, base_len, -1) is not False:
                self.llm.n_tokens = base_len
            else:
                self.llm.reset()
                self._eval_llama_tokens(left_toks)
        mx0 = np.max(logits0)
        logprobs0 = logits0 - (mx0 + np.log(np.sum(np.exp(logits0 - mx0))))
        beams = sorted(
            [(float(logprobs0[tid]), ch, [tid]) for ch, tid in syl_cands[0]],
            key=lambda x: x[0],
            reverse=True,
        )[: widths[0]]
        cur_kv = list(left_toks)
        for step in range(1, L):
            self._check_cancelled(cancel_event)
            cands2: List[tuple[float, str, List[int]]] = []
            beams.sort(key=lambda b_item: b_item[2])
            for sc_i, txt_i, tids_i in beams:
                self._check_cancelled(cancel_event)
                target_full = left_toks + tids_i
                keep = base_len
                max_k = min(len(cur_kv), len(target_full))
                while keep < max_k and cur_kv[keep] == target_full[keep]:
                    keep += 1
                if keep < int(getattr(self.llm, "n_tokens", 0)):
                    if self.llm._ctx.kv_cache_seq_rm(0, keep, -1) is not False:
                        self.llm.n_tokens = keep
                    else:
                        keep = 0
                        self.llm.reset()
                delta = target_full[keep:]
                if delta:
                    self._eval_llama_tokens(delta)
                cur_kv = target_full
                row = self.llm.scores[len(target_full) - 1].astype(np.float64, copy=False).copy()
                if int(getattr(self.llm, "n_tokens", 0)) > len(target_full):
                    if self.llm._ctx.kv_cache_seq_rm(0, len(target_full), -1) is not False:
                        self.llm.n_tokens = len(target_full)
                    else:
                        self.llm.reset()
                        cur_kv = []
                mx = np.max(row)
                rlse = mx + np.log(np.sum(np.exp(row - mx)))
                ct = syl_cands[step]
                tids_arr = np.asarray([tid for _, tid in ct], dtype=np.int64)
                lps = row[tids_arr] - rlse
                stem_exts = [
                    (sc_i + float(lps[k]), txt_i + ct[k][0], tids_i + [ct[k][1]])
                    for k in range(len(ct))
                ]
                stem_exts.sort(key=lambda x: x[0], reverse=True)
                cands2.extend(stem_exts[:max_per_stem])
            cands2.sort(key=lambda x: x[0], reverse=True)
            if step == L - 1:
                return self._prune_final_beam_candidates([(c[0], c[1]) for c in cands2[:top_final]])
            w = widths[min(step, len(widths) - 1)]
            best_sc = cands2[0][0] if cands2 else -1e9
            beams = [c for c in cands2[:w] if c[0] >= best_sc - prune_margin] or cands2[:1]
        return self._prune_final_beam_candidates([(b_item[0], b_item[1]) for b_item in beams[:top_final]])

    def _score_choice_batched_unified_kv(
        self,
        tokenized_opts: List[List[int]],
        lcp: int,
        has_syllables: bool,
        cancel_event: Optional[threading.Event],
    ) -> tuple[List[float], List[Dict[int, float]]]:
        """Score all candidate tails in parallel via unified multi-seq KV cache while keeping seq 0 cached."""
        import llama_cpp

        mem = self._beam_mem
        b = self._beam_batch.batch
        ctx = self.llm._ctx.ctx
        n_vocab = self._n_vocab or int(self.llm.n_vocab())
        n_batch_cap = min(max(self.n_ctx, 512), max(1, int(getattr(self.llm, "n_batch", 512))))
        shared_prefix = tokenized_opts[0][:lcp]
        per_pos_lps: List[Dict[int, float]] = [{} for _ in tokenized_opts] if has_syllables else []

        prev = self._cached_tokens
        keep = 0
        max_k = min(len(prev), lcp - 1)
        while keep < max_k and prev[keep] == shared_prefix[keep]:
            keep += 1
        self._cached_tokens = []
        if keep > 0 and llama_cpp.llama_memory_seq_rm(mem, 0, keep, -1) is not False:
            self.llm.n_tokens = keep
        else:
            keep = 0
            llama_cpp.llama_memory_clear(mem, True)
            self.llm.n_tokens = 0

        delta = shared_prefix[keep:]
        try:
            last_chunk_len = self._decode_unified_kv_tokens(
                seq_id=0,
                tokens=delta,
                start_pos=keep,
                n_batch_cap=n_batch_cap,
                logit_last_only=True,
            )
            ptr0 = llama_cpp.llama_get_logits_ith(ctx, last_chunk_len - 1)
            pfx_row = np.ctypeslib.as_array(ptr0, shape=(n_vocab,)).astype(np.float64, copy=True)
            mx0 = np.max(pfx_row)
            pfx_lps = pfx_row - (mx0 + np.log(np.sum(np.exp(pfx_row - mx0))))
            self._cached_tokens = list(shared_prefix)
            self.llm.n_tokens = lcp
            self._check_cancelled(cancel_event)

            raw_scores: List[float] = []
            for opt_idx, toks in enumerate(tokenized_opts):
                if len(toks) > lcp:
                    first_lp = float(pfx_lps[toks[lcp]])
                    raw_scores.append(first_lp)
                    if has_syllables:
                        per_pos_lps[opt_idx][lcp] = first_lp
                else:
                    raw_scores.append(0.0)

            multi = [i for i, t in enumerate(tokenized_opts) if len(t) - lcp > 1]
            max_seqs = self._unified_kv_seqs - 1
            kv_free_cells = max(1, self.n_ctx - lcp - 2)
            tail_batch_budget = min(n_batch_cap, kv_free_cells)

            def score_logit_row(idx_logit: int, opt_i: int, tgt_pos: int, tgt_tid: int) -> None:
                ptr_l = llama_cpp.llama_get_logits_ith(ctx, idx_logit)
                row = np.ctypeslib.as_array(ptr_l, shape=(n_vocab,)).astype(np.float64, copy=False)
                mx = np.max(row)
                lse = mx + np.log(np.sum(np.exp(row - mx)))
                step_lp = float(row[tgt_tid] - lse)
                raw_scores[opt_i] += step_lp
                if has_syllables:
                    per_pos_lps[opt_i][tgt_pos] = step_lp

            i_cursor = 0
            while i_cursor < len(multi):
                self._check_cancelled(cancel_event)
                next_i = multi[i_cursor]
                next_need = max(0, len(tokenized_opts[next_i]) - lcp - 1)
                if next_need > tail_batch_budget:
                    # Single long option exceeding n_batch_cap / batch budget: chunk on seq 1
                    tail = tokenized_opts[next_i][lcp:]
                    llama_cpp.llama_memory_seq_rm(mem, 1, -1, -1)
                    llama_cpp.llama_memory_seq_cp(mem, 0, 1, 0, lcp)
                    try:
                        feed = tail[:-1]
                        for c_off in range(0, len(feed), n_batch_cap):
                            self._check_cancelled(cancel_event)
                            sub = feed[c_off : c_off + n_batch_cap]
                            self._decode_unified_kv_tokens(
                                seq_id=1,
                                tokens=sub,
                                start_pos=lcp + c_off,
                                n_batch_cap=n_batch_cap,
                                logit_last_only=False,
                            )
                            for s_idx in range(len(sub)):
                                tgt_off = c_off + s_idx + 1
                                score_logit_row(s_idx, next_i, lcp + tgt_off, tail[tgt_off])
                    finally:
                        llama_cpp.llama_memory_seq_rm(mem, 1, -1, -1)
                    i_cursor += 1
                    continue

                chunk: List[int] = []
                tok_budget = 0
                while i_cursor < len(multi) and len(chunk) < max_seqs:
                    opt_i = multi[i_cursor]
                    need = max(0, len(tokenized_opts[opt_i]) - lcp - 1)
                    if need > tail_batch_budget or tok_budget + need > tail_batch_budget:
                        break
                    chunk.append(opt_i)
                    tok_budget += need
                    i_cursor += 1
                for s_offset, opt_i in enumerate(chunk):
                    s_id = s_offset + 1
                    llama_cpp.llama_memory_seq_rm(mem, s_id, -1, -1)
                    llama_cpp.llama_memory_seq_cp(mem, 0, s_id, 0, lcp)
                try:
                    pos_i = 0
                    out_slots: List[tuple[int, int, int, int]] = []
                    for s_offset, opt_i in enumerate(chunk):
                        s_id = s_offset + 1
                        tail = tokenized_opts[opt_i][lcp:]
                        for t_off, tid in enumerate(tail[:-1]):
                            b.token[pos_i] = tid
                            b.pos[pos_i] = lcp + t_off
                            b.n_seq_id[pos_i] = 1
                            b.seq_id[pos_i][0] = s_id
                            b.logits[pos_i] = 1
                            out_slots.append((pos_i, opt_i, lcp + t_off + 1, tail[t_off + 1]))
                            pos_i += 1
                    b.n_tokens = pos_i
                    if llama_cpp.llama_decode(ctx, b) != 0:
                        raise RuntimeError("llama_decode failed on batched multi-option tails")
                    for idx_logit, opt_i, tgt_pos, tgt_tid in out_slots:
                        score_logit_row(idx_logit, opt_i, tgt_pos, tgt_tid)
                finally:
                    for s_offset in range(len(chunk)):
                        llama_cpp.llama_memory_seq_rm(mem, s_offset + 1, -1, -1)
        except Exception as exc:
            for s_id in range(1, self._unified_kv_seqs):
                llama_cpp.llama_memory_seq_rm(mem, s_id, -1, -1)
            if not isinstance(exc, RequestCancelledError):
                llama_cpp.llama_memory_clear(mem, True)
                self.llm.n_tokens = 0
                self._cached_tokens = []
            raise

        return raw_scores, per_pos_lps

    def _ensure_span_token_lps(
        self,
        full_toks: List[int],
        span_start: int,
        span_end: int,
        token_lps: Dict[int, float],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[int, float]:
        self._fill_prefix_span_token_lps(full_toks, span_start, span_end, token_lps)
        return token_lps

    def _score_choice_sequences(
        self,
        tokenized_opts: List[List[int]],
        lcp: int,
        has_syllables: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[List[float], List[Dict[int, float]]]:
        per_pos_lps: List[Dict[int, float]] = [{} for _ in tokenized_opts] if has_syllables else []

        if lcp == 0:
            raw_scores: List[float] = []
            kv_tokens: List[int] = []
            for opt_idx, toks in enumerate(tokenized_opts):
                self._check_cancelled(cancel_event)
                if len(toks) <= 1:
                    raw_scores.append(0.0)
                    continue
                self._cached_tokens = []
                self.llm.reset()
                inp = toks[:-1]
                self._eval_llama_tokens(inp)
                kv_tokens = list(inp)
                if has_syllables:
                    tot, pos_map = self._sum_logprobs_vectorized(self.llm.scores, toks, 1, return_per_pos=True)
                    raw_scores.append(tot)
                    per_pos_lps[opt_idx] = pos_map
                else:
                    raw_scores.append(self._sum_logprobs_vectorized(self.llm.scores, toks, 1))
            self._cached_tokens = kv_tokens
            return raw_scores, per_pos_lps

        if (
            self._unified_kv_seqs >= 24
            and self._beam_mem is not None
            and self._beam_batch is not None
        ):
            return self._score_choice_batched_unified_kv(
                tokenized_opts, lcp, has_syllables, cancel_event
            )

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
        self._cached_tokens = list(shared_prefix)
        self._check_cancelled(cancel_event)

        raw_scores = []
        kv_tokens = shared_prefix
        for opt_idx, toks in enumerate(tokenized_opts):
            tail = toks[lcp:]
            if not tail:
                raw_scores.append(0.0)
                continue

            # First diverging token scored against saved prefix_last_logit
            first_lp = log_softmax_at_index(prefix_last_logit, tail[0])
            lp = first_lp
            if has_syllables:
                per_pos_lps[opt_idx][lcp] = first_lp
            # Remaining tail tokens scored against self.llm.scores[lcp .. len-2]
            if len(tail) > 1:
                self._check_cancelled(cancel_event)
                self._cached_tokens = []
                # Truncate KV cache back to lcp (instant, zero recomputation of shared prefix!)
                inp = toks[:-1]
                if self.llm._ctx.kv_cache_seq_rm(0, lcp, -1) is not False:
                    self.llm.n_tokens = lcp
                    self._eval_llama_tokens(tail[:-1])
                else:
                    self.llm.reset()
                    self._eval_llama_tokens(inp)
                kv_tokens = inp
                if has_syllables:
                    tail_tot, tail_map = self._sum_logprobs_vectorized(
                        self.llm.scores, toks, lcp + 1, return_per_pos=True
                    )
                    lp += tail_tot
                    per_pos_lps[opt_idx].update(tail_map)
                else:
                    lp += self._sum_logprobs_vectorized(self.llm.scores, toks, lcp + 1)
            raw_scores.append(lp)

        self._cached_tokens = list(kv_tokens)
        return raw_scores, per_pos_lps

    def _audit_spans_surprisal(
        self,
        full_prompt: str,
        span_char_ranges: List[tuple[int, int]],
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[List[float]]:
        """Single-pass llama.cpp full-sentence surprisal audit that also warms KV cache for Stage 2."""
        self._check_cancelled(cancel_event)
        tokens = self._tokenize(full_prompt, add_bos=True)
        max_tokens = max(128, self.n_ctx - 8)
        if len(tokens) < 2 or len(tokens) > max_tokens:
            return None

        # Map each token to raw UTF-8 byte offsets via detokenize([tid])
        prompt_bytes = full_prompt.encode("utf-8")
        tok_byte_ranges: List[tuple[int, int]] = []
        cursor = 0
        for idx, tid in enumerate(tokens):
            if idx == 0:
                piece = self.llm.detokenize([tid])
                if piece and prompt_bytes.startswith(piece):
                    tok_byte_ranges.append((0, len(piece)))
                    cursor = len(piece)
                else:
                    tok_byte_ranges.append((0, 0))
            else:
                piece = self.llm.detokenize([tid])
                plen = len(piece)
                tok_byte_ranges.append((cursor, cursor + plen))
                cursor += plen

        # Convert char spans to UTF-8 byte spans
        span_byte_ranges: List[tuple[int, int]] = []
        min_valid_byte = len(prompt_bytes)
        for s_ch, e_ch in span_char_ranges:
            if s_ch < 0 or e_ch <= s_ch or e_ch > len(full_prompt):
                span_byte_ranges.append((-1, -1))
            else:
                sb = len(full_prompt[:s_ch].encode("utf-8"))
                eb = len(full_prompt[:e_ch].encode("utf-8"))
                span_byte_ranges.append((sb, eb))
                if sb < min_valid_byte:
                    min_valid_byte = sb

        first_span_tok = len(tokens)
        for i in range(1, len(tokens)):
            ts, te = tok_byte_ranges[i]
            if te > ts and te > min_valid_byte:
                first_span_tok = i
                break
        if first_span_tok >= len(tokens):
            return None

        eval_start = max(0, first_span_tok - 1)
        keep = 0
        if self._cached_tokens:
            max_match = min(len(self._cached_tokens), eval_start)
            while keep < max_match and self._cached_tokens[keep] == tokens[keep]:
                keep += 1

        self._cached_tokens = []
        if keep > 0 and self.llm._ctx.kv_cache_seq_rm(0, keep, -1) is not False:
            self.llm.n_tokens = keep
            self._eval_llama_tokens(tokens[keep:])
        else:
            keep = 0
            self.llm.reset()
            self._eval_llama_tokens(tokens)
        self._cached_tokens = list(tokens)
        self._check_cancelled(cancel_event)

        # Compute vectorized surprisal for positions [keep + 1 .. len(tokens) - 1]
        n = len(tokens)
        begin = max(1, keep + 1)
        rows = self.llm.scores[begin - 1 : n - 1].astype(np.float64, copy=False)
        targets = np.asarray(tokens[begin:n], dtype=np.int64)
        max_vals = np.max(rows, axis=1, keepdims=True)
        lse = max_vals[:, 0] + np.log(np.sum(np.exp(rows - max_vals), axis=1))
        chosen = rows[np.arange(len(targets)), targets]
        surp_vals = -(chosen - lse)

        norm_surp_by_tok = [0.0] * n
        for offset, val in enumerate(surp_vals.tolist()):
            t = begin + offset
            ts, te = tok_byte_ranges[t]
            tok_text = prompt_bytes[ts:te].decode("utf-8", errors="ignore") if te > ts else ""
            norm_surp_by_tok[t] = self._normalize_token_surprisal(float(val), tok_text)

        return self._compute_span_suspicions(
            begin, n, tok_byte_ranges, span_byte_ranges, norm_surp_by_tok
        )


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
        triage_enabled: bool = True,
    ) -> None:
        import mlx.core as mx
        from mlx_lm import load as mlx_load
        from mlx_lm.models.cache import (
            can_trim_prompt_cache,
            make_prompt_cache,
            trim_prompt_cache,
        )

        try:
            from mlx_lm.models.cache import KVCache
        except ImportError:
            KVCache = None  # type: ignore[assignment,misc]

        super().__init__(
            model_name=model_name,
            default_mode=default_mode,
            temperature=temperature,
            n_ctx=n_ctx,
            triage_enabled=triage_enabled,
        )
        self._mx = mx
        self._make_prompt_cache = make_prompt_cache
        self._can_trim_prompt_cache = can_trim_prompt_cache
        self._trim_prompt_cache = trim_prompt_cache
        self._kv_cache_cls = KVCache
        self._cached_tokens: List[int] = []
        self._cached_cache: Any = None
        self._cached_last_logit: Any = None
        self.model_source = model_source
        self.model, self.tokenizer = mlx_load(model_source)
        raw_pad = getattr(self.tokenizer, "pad_token_id", None)
        self._pad_token_id = (
            raw_pad if isinstance(raw_pad, int) and not isinstance(raw_pad, bool) and raw_pad >= 0 else 0
        )
        self._init_readout_token_ids()

    def _reset_kv_cache(self) -> None:
        self._cached_tokens = []
        self._cached_cache = None
        self._cached_last_logit = None

    _SLICE_SAFE_MODEL_TYPES = frozenset(
        {"qwen2", "qwen3", "qwen3_moe", "llama", "mistral", "phi3"}
    )

    def _can_slice_last_logit(self) -> bool:
        inner = getattr(self.model, "model", None)
        args = getattr(self.model, "args", None)
        tie = getattr(args, "tie_word_embeddings", getattr(self.model, "tie_word_embeddings", None))
        return (
            callable(inner)
            and not hasattr(inner, "language_model")
            and getattr(args, "model_type", None) in self._SLICE_SAFE_MODEL_TYPES
            and getattr(inner, "pipeline_size", 1) == 1
            and getattr(self.model, "sharding_group", None) is None
            and getattr(self.model, "final_logit_softcapping", None) is None
            and getattr(args, "final_logit_softcapping", None) is None
            and getattr(self.model, "logit_scale", None) is None
            and getattr(args, "logit_scale", None) is None
            and getattr(self.model, "logits_scaling", None) is None
            and getattr(args, "logits_scaling", None) is None
            and isinstance(tie, bool)
            and (
                callable(getattr(getattr(inner, "embed_tokens", None), "as_linear", None))
                if tie
                else callable(getattr(self.model, "lm_head", None))
            )
        )

    def _project_hidden(self, hidden: Any) -> Any:
        inner = getattr(self.model, "model", None)
        args = getattr(self.model, "args", None)
        tie = getattr(args, "tie_word_embeddings", getattr(self.model, "tie_word_embeddings", None))
        if tie:
            return inner.embed_tokens.as_linear(hidden)
        return self.model.lm_head(hidden)

    def _forward_batch_last_logit(self, arr: Any, cache: Any = None) -> Any:
        mx = self._mx
        if self._can_slice_last_logit():
            hidden = self.model.model(arr, cache=cache)[:, -1:, :]
            return self._project_hidden(hidden)[:, 0, :].astype(mx.float32)
        return self.model(arr, cache=cache)[:, -1, :].astype(mx.float32)

    def _forward_last_logit(self, arr: Any, cache: Any = None) -> Any:
        return self._forward_batch_last_logit(arr, cache=cache)[0]

    def _forward_all_logits(self, arr: Any, cache: Any = None) -> Any:
        return self.model(arr, cache=cache)

    def _collect_mx_arrays(self, obj: Any, out: List[Any]) -> None:
        arr_type = getattr(self._mx, "array", None)
        if obj is None:
            return
        if isinstance(arr_type, type) and isinstance(obj, arr_type):
            out.append(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                self._collect_mx_arrays(item, out)

    def _eval_cache_and_logit(self, last_logit: Any, cache: Any) -> None:
        mx = self._mx
        eval_items: List[Any] = [last_logit]
        if cache:
            for c in cache:
                if hasattr(c, "state"):
                    self._collect_mx_arrays(c.state, eval_items)
                else:
                    self._collect_mx_arrays(
                        (getattr(c, "keys", None), getattr(c, "values", None)),
                        eval_items,
                    )
        mx.eval(*eval_items)

    def _ensure_prefix_cache(self, shared_prefix: List[int]) -> tuple[Any, Any]:
        mx = self._mx
        L = len(shared_prefix)
        keep = 0
        if (
            self._cached_cache is not None
            and self._cached_last_logit is not None
            and self._cached_tokens
        ):
            max_match = min(len(self._cached_tokens), L)
            while keep < max_match and self._cached_tokens[keep] == shared_prefix[keep]:
                keep += 1

        if keep == L and len(self._cached_tokens) == L and self._cached_last_logit is not None:
            return self._cached_cache, self._cached_last_logit

        keep = min(keep, L - 1)
        if (
            keep > 0
            and self._cached_cache is not None
            and self._can_trim_prompt_cache(self._cached_cache)
        ):
            drop = len(self._cached_tokens) - keep
            candidate_cache = self._cached_cache
            # Reset persistent references before mutating cache so any error leaves cache clean.
            self._reset_kv_cache()
            trimmed = self._trim_prompt_cache(candidate_cache, drop) if drop > 0 else 0
            if drop == 0 or trimmed == drop:
                delta = shared_prefix[keep:]
                last_logit = self._forward_last_logit(
                    mx.array([delta], dtype=mx.int32),
                    cache=candidate_cache,
                )
                self._eval_cache_and_logit(last_logit, candidate_cache)
                self._cached_tokens = list(shared_prefix)
                self._cached_cache = candidate_cache
                self._cached_last_logit = last_logit
                return candidate_cache, last_logit

        self._reset_kv_cache()
        cache = self._make_prompt_cache(self.model)
        last_logit = self._forward_last_logit(
            mx.array([shared_prefix], dtype=mx.int32),
            cache=cache,
        )
        self._eval_cache_and_logit(last_logit, cache)
        self._cached_tokens = list(shared_prefix)
        self._cached_cache = cache
        self._cached_last_logit = last_logit
        return cache, last_logit

    def _tokenize(self, text: str, add_bos: bool = True) -> List[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=add_bos))

    def _eval_next_token_logits(self, tokens: List[int], token_ids: List[int]) -> List[float]:
        if not tokens:
            return [0.0] * len(token_ids)
        self._reset_kv_cache()
        mx = self._mx
        max_tokens = max(128, self.n_ctx - 8)
        if len(tokens) > max_tokens:
            tokens = tokens[-max_tokens:]
        last_logits = self._forward_last_logit(mx.array([tokens], dtype=mx.int32))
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

    def _detokenize_piece(self, tid: int) -> str:
        try:
            return str(self.tokenizer.decode([tid], skip_special_tokens=True))
        except Exception:
            return ""

    def _eval_rows_logprobs(self, rows: Any, targets: List[int]) -> List[float]:
        """Exact per-step float32 logprobs for `targets` over `rows`."""
        mx = self._mx
        target_arr = mx.array(targets, dtype=mx.int32)
        lse = mx.logsumexp(rows, axis=-1)
        chosen = mx.take_along_axis(rows, target_arr[:, None], axis=-1)[..., 0]
        step_arr = chosen - lse
        mx.eval(step_arr)
        return [float(x) for x in step_arr.tolist()]

    def _check_can_batch_mlx_kv(self, prefix_cache: Any, expected_len: int) -> bool:
        kv_cls = self._kv_cache_cls
        return (
            kv_cls is not None
            and bool(prefix_cache)
            and expected_len > 0
            and all(
                type(c) is kv_cls
                and getattr(c, "keys", None) is not None
                and getattr(c, "values", None) is not None
                and getattr(c, "offset", None) == expected_len
                and getattr(c.keys, "ndim", 0) == 4
                and c.keys.shape[0] == 1
                and c.keys.shape[2] >= expected_len
                and getattr(c.values, "ndim", 0) == 4
                and c.values.shape[0] == 1
                and c.values.shape[2] >= expected_len
                for c in prefix_cache
            )
        )

    def _replicate_mlx_batch_cache(self, prefix_cache: Any, prefix_len: int, batch_size: int) -> List[Any]:
        mx = self._mx
        kv_cls = self._kv_cache_cls
        batch_cache = []
        for c in prefix_cache:
            bc = kv_cls()
            bc.keys = mx.repeat(c.keys[:, :, :prefix_len, :], batch_size, axis=0)
            bc.values = mx.repeat(c.values[:, :, :prefix_len, :], batch_size, axis=0)
            bc.offset = prefix_len
            batch_cache.append(bc)
        return batch_cache

    def _measure_mlx_option_token_lps(
        self,
        full_toks: List[int],
        span_start: int,
        span_end: int,
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[int, float]:
        """Compute exact per-token logprobs for `[span_start..span_end)` without projecting full prefix."""
        self._check_cancelled(cancel_event)
        mx = self._mx
        end_pos = min(len(full_toks), max(span_start + 1, span_end))
        seq = full_toks[:end_pos]
        if len(seq) < 2 or end_pos <= span_start:
            return {}
        sl_start = max(0, span_start - 1)
        arr = mx.array([seq[:-1]], dtype=mx.int32)
        if self._can_slice_last_logit():
            hidden = self.model.model(arr, cache=None)[:, sl_start:, :]
            rows = self._project_hidden(hidden)[0].astype(mx.float32)
        else:
            rows = self._forward_all_logits(arr)[0, sl_start:, :].astype(mx.float32)
        step_vals = self._eval_rows_logprobs(rows, seq[sl_start + 1 :])
        return {sl_start + 1 + idx: val for idx, val in enumerate(step_vals)}

    def _beam_search_span(
        self,
        state: str,
        q: QuestionSpec,
        cancel_event: Optional[threading.Event] = None,
    ) -> List[tuple[float, str]]:
        """Constrained phonetic beam search over `q.syllables` on Apple Silicon MLX."""
        prep = self._prepare_span_beam_context(state, q)
        if prep is None:
            return []
        mx = self._mx
        left_toks, syl_cands = prep
        L = len(syl_cands)
        widths = self.SPAN_BEAM_WIDTHS
        max_per_stem = self.SPAN_BEAM_MAX_PER_STEM
        prune_margin = self.SPAN_BEAM_PRUNE_MARGIN
        top_final = self.SPAN_BEAM_TOP_FINAL

        prefix_cache, prefix_last_logit = self._ensure_prefix_cache(left_toks)
        self._check_cancelled(cancel_event)
        base_len = len(left_toks)
        can_batch_kv = self._check_can_batch_mlx_kv(prefix_cache, base_len)

        logprobs0 = prefix_last_logit - mx.logsumexp(prefix_last_logit, axis=-1)
        first_tids = [tid for _, tid in syl_cands[0]]
        first_lps_arr = logprobs0[mx.array(first_tids, dtype=mx.int32)]
        mx.eval(first_lps_arr)
        beams = sorted(
            [(float(lp), ch, [tid]) for (ch, tid), lp in zip(syl_cands[0], first_lps_arr.tolist())],
            key=lambda x: x[0],
            reverse=True,
        )[: widths[0]]

        if can_batch_kv:
            batch_cache = self._replicate_mlx_batch_cache(prefix_cache, base_len, len(beams))

            try:
                for step in range(1, L):
                    self._check_cancelled(cancel_event)
                    last_tids = [[b_item[2][-1]] for b_item in beams]
                    step_logits = self._forward_batch_last_logit(
                        mx.array(last_tids, dtype=mx.int32),
                        cache=batch_cache,
                    ).astype(mx.float32)
                    step_lps = step_logits - mx.logsumexp(step_logits, axis=-1)[..., None]
                    ct = syl_cands[step]
                    ct_arr = mx.array([tid for _, tid in ct], dtype=mx.int32)
                    cand_scores_arr = step_lps[:, ct_arr]
                    mx.eval(cand_scores_arr)
                    cand_scores_mat = cand_scores_arr.tolist()

                    cands: List[tuple[float, str, List[int], int]] = []
                    for i, (sc_i, txt_i, tids_i) in enumerate(beams):
                        row_scores = cand_scores_mat[i]
                        stem_exts = [
                            (sc_i + float(row_scores[k]), txt_i + ct[k][0], tids_i + [ct[k][1]], i)
                            for k in range(len(ct))
                        ]
                        stem_exts.sort(key=lambda x: x[0], reverse=True)
                        cands.extend(stem_exts[:max_per_stem])

                    cands.sort(key=lambda x: x[0], reverse=True)
                    if step == L - 1:
                        return self._prune_final_beam_candidates([(c[0], c[1]) for c in cands[:top_final]])

                    w = widths[min(step, len(widths) - 1)]
                    best_sc = cands[0][0] if cands else -1e9
                    kept = [c for c in cands[:w] if c[0] >= best_sc - prune_margin] or cands[:1]
                    parent_idx_arr = mx.array([c[3] for c in kept], dtype=mx.int32)
                    eval_tensors: List[Any] = []
                    for bc in batch_cache:
                        bc.keys = bc.keys[parent_idx_arr]
                        bc.values = bc.values[parent_idx_arr]
                        eval_tensors.extend((bc.keys, bc.values))
                    if eval_tensors:
                        mx.eval(*eval_tensors)
                    beams = [(c[0], c[1], c[2]) for c in kept]
            finally:
                del batch_cache

            return self._prune_final_beam_candidates([(b_item[0], b_item[1]) for b_item in beams[:top_final]])

        # Clean non-KVCache fallback
        for step in range(1, L):
            self._check_cancelled(cancel_event)
            cands_fb: List[tuple[float, str, List[int]]] = []
            ct = syl_cands[step]
            ct_arr = mx.array([tid for _, tid in ct], dtype=mx.int32)
            for sc_i, txt_i, tids_i in beams:
                self._check_cancelled(cancel_event)
                last_logit = self._forward_last_logit(
                    mx.array([left_toks + tids_i], dtype=mx.int32)
                ).astype(mx.float32)
                row_lps = last_logit - mx.logsumexp(last_logit, axis=-1)
                sel = row_lps[ct_arr]
                mx.eval(sel)
                stem_exts = [
                    (sc_i + float(lp), txt_i + ct[k][0], tids_i + [ct[k][1]])
                    for k, lp in enumerate(sel.tolist())
                ]
                stem_exts.sort(key=lambda x: x[0], reverse=True)
                cands_fb.extend(stem_exts[:max_per_stem])
            cands_fb.sort(key=lambda x: x[0], reverse=True)
            if step == L - 1:
                return self._prune_final_beam_candidates([(c[0], c[1]) for c in cands_fb[:top_final]])
            w = widths[min(step, len(widths) - 1)]
            best_sc = cands_fb[0][0] if cands_fb else -1e9
            beams = [c for c in cands_fb[:w] if c[0] >= best_sc - prune_margin] or cands_fb[:1]
        return self._prune_final_beam_candidates([(b_item[0], b_item[1]) for b_item in beams[:top_final]])

    def _ensure_span_token_lps(
        self,
        full_toks: List[int],
        span_start: int,
        span_end: int,
        token_lps: Dict[int, float],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[int, float]:
        if all(pos in token_lps for pos in range(span_start, span_end)):
            return token_lps
        return self._measure_mlx_option_token_lps(
            full_toks, span_start, span_end, cancel_event=cancel_event
        )

    def _score_choice_sequences(
        self,
        tokenized_opts: List[List[int]],
        lcp: int,
        has_syllables: bool,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[List[float], List[Dict[int, float]]]:
        mx = self._mx
        per_pos_lps: List[Dict[int, float]] = [{} for _ in tokenized_opts] if has_syllables else []

        if lcp == 0:
            raw_scores: List[float] = []
            for opt_idx, toks in enumerate(tokenized_opts):
                self._check_cancelled(cancel_event)
                if len(toks) <= 1:
                    raw_scores.append(0.0)
                    continue
                logits = self._forward_all_logits(mx.array([toks[:-1]], dtype=mx.int32))
                rows = logits[0].astype(mx.float32)
                if has_syllables:
                    step_vals = self._eval_rows_logprobs(rows, toks[1:])
                    raw_scores.append(sum(step_vals))
                    per_pos_lps[opt_idx] = {1 + i: val for i, val in enumerate(step_vals)}
                else:
                    lp_arr = self._sum_sequence_logprobs(rows, toks[1:])
                    mx.eval(lp_arr)
                    raw_scores.append(float(lp_arr.item()))
            return raw_scores, per_pos_lps

        # Reuse persistent cross-question / cross-request prefix KV cache cleanly.
        shared_prefix = tokenized_opts[0][:lcp]
        L = len(shared_prefix)
        prefix_cache, prefix_last_logit = self._ensure_prefix_cache(shared_prefix)
        self._check_cancelled(cancel_event)

        prefix_log_probs = prefix_last_logit - mx.logsumexp(prefix_last_logit, axis=-1)
        first_tokens = [toks[lcp] for toks in tokenized_opts]
        first_lps_arr = prefix_log_probs[mx.array(first_tokens, dtype=mx.int32)]

        multi_indices = [i for i, toks in enumerate(tokenized_opts) if len(toks) - lcp > 1]
        if not multi_indices:
            mx.eval(first_lps_arr)
            first_vals = [float(x) for x in first_lps_arr.tolist()]
            if has_syllables:
                for opt_idx, val in enumerate(first_vals):
                    per_pos_lps[opt_idx][lcp] = val
            return first_vals, per_pos_lps

        can_batch_kv = self._check_can_batch_mlx_kv(prefix_cache, L)

        if can_batch_kv:
            K = len(multi_indices)
            max_feed = max(len(tokenized_opts[i]) - lcp - 1 for i in multi_indices)
            batch_inputs: List[List[int]] = []
            targets: List[List[int]] = []
            mask: List[List[float]] = []
            valid_lens: List[int] = []
            for idx in multi_indices:
                tail = tokenized_opts[idx][lcp:]
                feed = tail[:-1]
                tgt = tail[1:]
                pad_len = max_feed - len(feed)
                batch_inputs.append(feed + [self._pad_token_id] * pad_len)
                targets.append(tgt + [0] * pad_len)
                mask.append([1.0] * len(tgt) + [0.0] * pad_len)
                valid_lens.append(len(tgt))

            batch_cache = self._replicate_mlx_batch_cache(prefix_cache, L, K)

            tail_logits = self._forward_all_logits(
                mx.array(batch_inputs, dtype=mx.int32),
                cache=batch_cache,
            )
            tail_logits_f32 = tail_logits.astype(mx.float32)
            lse = mx.logsumexp(tail_logits_f32, axis=-1)
            chosen = mx.take_along_axis(
                tail_logits_f32,
                mx.array(targets, dtype=mx.int32)[..., None],
                axis=-1,
            )[..., 0]
            step_lps_mat = (chosen - lse) * mx.array(mask, dtype=mx.float32)
            tail_sums = mx.sum(step_lps_mat, axis=-1)
            if has_syllables:
                mx.eval(first_lps_arr, tail_sums, step_lps_mat)
                step_mat_vals = step_lps_mat.tolist()
            else:
                mx.eval(first_lps_arr, tail_sums)
                step_mat_vals = []
            self._check_cancelled(cancel_event)

            raw_scores = [float(x) for x in first_lps_arr.tolist()]
            if has_syllables:
                for opt_idx, first_val in enumerate(raw_scores):
                    per_pos_lps[opt_idx][lcp] = first_val
            tail_sum_vals = [float(x) for x in tail_sums.tolist()]
            for pos_in_multi, opt_idx in enumerate(multi_indices):
                raw_scores[opt_idx] += tail_sum_vals[pos_in_multi]
                if has_syllables:
                    n_valid = valid_lens[pos_in_multi]
                    row_vals = step_mat_vals[pos_in_multi]
                    for step_off in range(n_valid):
                        per_pos_lps[opt_idx][lcp + 1 + step_off] = float(row_vals[step_off])
            del batch_cache, tail_logits, tail_logits_f32, lse, chosen, step_lps_mat, tail_sums
            return raw_scores, per_pos_lps

        # Safe fallback for non-trimmable or non-KVCache models (RotatingKVCache / ArraysCache).
        mx.eval(first_lps_arr)
        raw_scores = [float(x) for x in first_lps_arr.tolist()]
        if has_syllables:
            for opt_idx, first_val in enumerate(raw_scores):
                per_pos_lps[opt_idx][lcp] = first_val

        def score_tail_rows(opt_idx: int, rows: Any, tail_targets: List[int]) -> None:
            if has_syllables:
                step_vals = self._eval_rows_logprobs(rows, tail_targets)
                raw_scores[opt_idx] += sum(step_vals)
                for step_off, val in enumerate(step_vals):
                    per_pos_lps[opt_idx][lcp + 1 + step_off] = val
            else:
                tail_lp = self._sum_sequence_logprobs(rows, tail_targets)
                mx.eval(tail_lp)
                raw_scores[opt_idx] += float(tail_lp.item())

        trimmable = bool(prefix_cache) and self._can_trim_prompt_cache(prefix_cache)
        if trimmable:
            work_cache = prefix_cache
            self._reset_kv_cache()
            for opt_idx in multi_indices:
                self._check_cancelled(cancel_event)
                toks = tokenized_opts[opt_idx]
                tail = toks[lcp:]
                n_feed = len(tail) - 1
                if trimmable:
                    tail_logits = self._forward_all_logits(
                        mx.array([tail[:-1]], dtype=mx.int32),
                        cache=work_cache,
                    )
                    rows = tail_logits[0].astype(mx.float32)
                    score_tail_rows(opt_idx, rows, tail[1:])
                    trimmed = (
                        self._trim_prompt_cache(work_cache, n_feed)
                        if self._can_trim_prompt_cache(work_cache)
                        else 0
                    )
                    if trimmed != n_feed:
                        work_cache = self._make_prompt_cache(self.model)
                        rebuild_logit = self._forward_last_logit(
                            mx.array([shared_prefix], dtype=mx.int32),
                            cache=work_cache,
                        )
                        self._eval_cache_and_logit(rebuild_logit, work_cache)
                        trimmable = self._can_trim_prompt_cache(work_cache)
                else:
                    cand_logits = self._forward_all_logits(mx.array([toks[:-1]], dtype=mx.int32))
                    rows = cand_logits[0, lcp:, :].astype(mx.float32)
                    score_tail_rows(opt_idx, rows, tail[1:])
            if trimmable:
                self._cached_tokens = list(shared_prefix)
                self._cached_cache = work_cache
                self._cached_last_logit = prefix_last_logit
        else:
            for opt_idx in multi_indices:
                self._check_cancelled(cancel_event)
                toks = tokenized_opts[opt_idx]
                tail = toks[lcp:]
                cand_logits = self._forward_all_logits(mx.array([toks[:-1]], dtype=mx.int32))
                rows = cand_logits[0, lcp:, :].astype(mx.float32)
                score_tail_rows(opt_idx, rows, tail[1:])

        return raw_scores, per_pos_lps

    def _tokenize_with_char_offsets(self, text: str) -> tuple[List[int], List[tuple[int, int]]]:
        """Return (tokens, [(start_char, end_char), ...]) using HF fast offset_mapping when available."""
        inner = getattr(self.tokenizer, "_tokenizer", self.tokenizer)
        if getattr(inner, "is_fast", False) and callable(inner):
            try:
                enc = inner(text, add_special_tokens=True, return_offsets_mapping=True)
                tokens = [int(t) for t in enc["input_ids"]]
                offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
                if len(tokens) == len(offsets) and tokens:
                    return tokens, offsets
            except Exception:
                pass

        # Universal incremental-decode fallback for non-fast tokenizers
        tokens = self._tokenize(text, add_bos=True)
        offsets = []
        prev_len = 0
        for i in range(len(tokens)):
            decoded = self.tokenizer.decode(tokens[: i + 1], skip_special_tokens=True)
            cur_len = len(decoded)
            if cur_len > prev_len:
                offsets.append((prev_len, cur_len))
                prev_len = cur_len
            else:
                offsets.append((prev_len, prev_len))
        return tokens, offsets

    def _audit_spans_surprisal(
        self,
        full_prompt: str,
        span_char_ranges: List[tuple[int, int]],
        cancel_event: Optional[threading.Event] = None,
    ) -> Optional[List[float]]:
        """Single-pass MLX full-sentence surprisal audit that also warms KV cache for Stage 2."""
        self._check_cancelled(cancel_event)
        mx = self._mx
        tokens, tok_offsets = self._tokenize_with_char_offsets(full_prompt)
        max_tokens = max(128, self.n_ctx - 8)
        if len(tokens) < 2 or len(tokens) > max_tokens:
            return None

        min_valid_char = len(full_prompt)
        for s_ch, e_ch in span_char_ranges:
            if 0 <= s_ch < e_ch <= len(full_prompt) and s_ch < min_valid_char:
                min_valid_char = s_ch

        first_span_tok = len(tokens)
        for i in range(1, len(tokens)):
            ts, te = tok_offsets[i]
            if te > ts and te > min_valid_char:
                first_span_tok = i
                break
        if first_span_tok >= len(tokens):
            return None

        # Reuse cached shared prefix up to first_span_tok - 1 so all scored tokens get fresh logits
        eval_start = max(0, first_span_tok - 1)
        keep = 0
        if (
            self._cached_cache is not None
            and self._cached_tokens
            and self._can_trim_prompt_cache(self._cached_cache)
        ):
            max_match = min(len(self._cached_tokens), eval_start)
            while keep < max_match and self._cached_tokens[keep] == tokens[keep]:
                keep += 1

        audit_cache: Any = None
        if keep > 0 and self._cached_cache is not None:
            drop = len(self._cached_tokens) - keep
            candidate_cache = self._cached_cache
            self._reset_kv_cache()
            trimmed = self._trim_prompt_cache(candidate_cache, drop) if drop > 0 else 0
            if drop == 0 or trimmed == drop:
                audit_cache = candidate_cache
            else:
                keep = 0

        if audit_cache is None:
            self._reset_kv_cache()
            audit_cache = self._make_prompt_cache(self.model)
            keep = 0

        delta = tokens[keep:]
        logits = self._forward_all_logits(
            mx.array([delta], dtype=mx.int32),
            cache=audit_cache,
        )[0].astype(mx.float32)

        pred_rows = logits[:-1]
        target_ids = mx.array(tokens[keep + 1 :], dtype=mx.int32)
        lse = mx.logsumexp(pred_rows, axis=-1)
        chosen = mx.take_along_axis(pred_rows, target_ids[:, None], axis=-1)[..., 0]
        surp_arr = -(chosen - lse)
        last_logit = logits[-1]

        eval_items: List[Any] = [surp_arr, last_logit]
        for c in audit_cache:
            if hasattr(c, "state"):
                self._collect_mx_arrays(c.state, eval_items)
            else:
                self._collect_mx_arrays(
                    (getattr(c, "keys", None), getattr(c, "values", None)),
                    eval_items,
                )
        mx.eval(*eval_items)

        # Keep full audited prompt warm in KV cache so Stage-2 slots trim in O(1)
        self._cached_tokens = list(tokens)
        self._cached_cache = audit_cache
        self._cached_last_logit = last_logit
        self._check_cancelled(cancel_event)

        n = len(tokens)
        begin = keep + 1
        norm_surp_by_tok = [0.0] * n
        for offset, val in enumerate(surp_arr.tolist()):
            t = begin + offset
            ts, te = tok_offsets[t]
            tok_text = full_prompt[ts:te] if te > ts else ""
            norm_surp_by_tok[t] = self._normalize_token_surprisal(float(val), tok_text)

        return self._compute_span_suspicions(
            begin, n, tok_offsets, span_char_ranges, norm_surp_by_tok
        )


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


DEFAULT_CORRECTIONS_LOG = os.path.expanduser("~/voidinput-openjev/corrections.jsonl")
MAX_CORRECTION_BODY_BYTES = 65536


def _is_loopback_host(host: str) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or (
        isinstance(ip, ipaddress.IPv6Address)
        and ip.ipv4_mapped is not None
        and ip.ipv4_mapped.is_loopback
    )


def _is_trusted_correction_origin(origin: Optional[str]) -> bool:
    return origin is None or origin.startswith("chrome-extension://")


def create_app(
    engine: BaseOpenJevEngine,
    quiet: bool = False,
    corrections_log_path: Optional[str] = None,
) -> Any:
    import anyio
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel as PydanticBaseModel

    if not issubclass(SystemOneRequest, PydanticBaseModel):
        raise RuntimeError("pydantic is required to run the FastAPI server.")

    app = FastAPI(title="VoidInput Local OpenJev Server", version="0.1.0")
    in_flight_by_clause: Dict[str, threading.Event] = {}
    corrections_lock = threading.Lock()
    resolved_corrections_path = os.path.expanduser(
        corrections_log_path or DEFAULT_CORRECTIONS_LOG
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    class PrivateNetworkMiddleware:
        def __init__(self, asgi_app: Any) -> None:
            self.asgi_app = asgi_app

        async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
            if scope.get("type") != "http":
                await self.asgi_app(scope, receive, send)
                return

            raw_headers = scope.get("headers") or ()
            path = scope.get("path") or ""
            origin_val: Optional[str] = None
            for k, v in raw_headers:
                if k.lower() == b"origin":
                    origin_val = v.decode("latin-1", errors="ignore")
                    break
            is_untrusted_correction_origin = (
                path == "/v1/corrections" and not _is_trusted_correction_origin(origin_val)
            )
            has_pna_or_origin = scope.get("method") == "OPTIONS" or any(
                k.lower() in (b"access-control-request-private-network", b"origin")
                for k, _ in raw_headers
            )
            if not has_pna_or_origin or is_untrusted_correction_origin:
                await self.asgi_app(scope, receive, send)
                return

            async def send_with_pna(message: Any) -> None:
                if message.get("type") == "http.response.start":
                    headers = list(message.get("headers") or [])
                    if not any(k.lower() == b"access-control-allow-private-network" for k, _ in headers):
                        headers.append((b"access-control-allow-private-network", b"true"))
                    message = {**message, "headers": headers}
                await send(message)

            await self.asgi_app(scope, receive, send_with_pna)

    app.add_middleware(PrivateNetworkMiddleware)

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
    async def system_one(req: SystemOneRequest, request: Request) -> Any:
        cancel_event = threading.Event()
        clause_key = req.clause_id.strip() if req.clause_id else ""
        if clause_key:
            prev_event = in_flight_by_clause.get(clause_key)
            if prev_event is not None:
                prev_event.set()
            in_flight_by_clause[clause_key] = cancel_event

        async def watch_disconnect() -> None:
            try:
                while not cancel_event.is_set():
                    if await request.is_disconnected():
                        cancel_event.set()
                        return
                    await asyncio.sleep(0.02)
            except asyncio.CancelledError:
                return
            except Exception:
                cancel_event.set()
                return

        watcher = asyncio.create_task(watch_disconnect())
        try:
            result = await anyio.to_thread.run_sync(
                lambda: engine.evaluate(req, cancel_event=cancel_event)
            )
        except RequestCancelledError:
            if not quiet:
                ts = time.strftime("%H:%M:%S")
                print(
                    f"[{ts}] [OpenJev] /v1/systemone cancelled clause_id={clause_key or '-'}",
                    flush=True,
                )
            return JSONResponse({"cancelled": True}, status_code=499)
        finally:
            cancel_event.set()
            watcher.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await watcher
            if clause_key and in_flight_by_clause.get(clause_key) is cancel_event:
                in_flight_by_clause.pop(clause_key, None)

        if not quiet:
            print(format_system_one_log_line(result, len(req.questions)), flush=True)
        return result

    @app.post("/v1/corrections")
    async def log_correction(request: Request) -> Any:
        client_host = request.client.host if request.client else ""
        if not _is_loopback_host(client_host):
            return JSONResponse({"ok": False, "error": "loopback_only"}, status_code=403)
        origin = request.headers.get("origin")
        if not _is_trusted_correction_origin(origin):
            return JSONResponse({"ok": False, "error": "origin_forbidden"}, status_code=403)

        content_length_hdr = request.headers.get("content-length")
        if content_length_hdr:
            try:
                if int(content_length_hdr) > MAX_CORRECTION_BODY_BYTES:
                    return JSONResponse({"ok": False, "error": "payload_too_large"}, status_code=413)
            except ValueError:
                return JSONResponse({"ok": False, "error": "invalid_content_length"}, status_code=400)

        chunks: List[bytes] = []
        total_bytes = 0
        async for chunk in request.stream():
            total_bytes += len(chunk)
            if total_bytes > MAX_CORRECTION_BODY_BYTES:
                return JSONResponse({"ok": False, "error": "payload_too_large"}, status_code=413)
            chunks.append(chunk)
        body = b"".join(chunks)

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
        if not isinstance(payload, dict):
            return JSONResponse({"ok": False, "error": "invalid_payload"}, status_code=400)

        source = payload.get("source")
        initial_text = payload.get("initialText")
        final_text = payload.get("finalText")
        initial_segments = payload.get("initialSegments")
        final_segments = payload.get("finalSegments")
        edits = payload.get("edits")
        if (
            source != "reselect"
            or not isinstance(initial_text, str)
            or not isinstance(final_text, str)
            or not initial_text
            or not final_text
            or initial_text == final_text
            or not isinstance(initial_segments, list)
            or not isinstance(final_segments, list)
            or not isinstance(edits, list)
        ):
            return JSONResponse({"ok": False, "error": "invalid_fields"}, status_code=400)

        try:
            line = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
            ) + "\n"
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "invalid_json"}, status_code=400)
        line_bytes = line.encode("utf-8")

        def _append_line() -> None:
            parent = os.path.dirname(resolved_corrections_path)
            if parent:
                if os.path.islink(parent):
                    raise OSError("refusing symlink parent directory")
                os.makedirs(parent, mode=0o700, exist_ok=True)
                os.chmod(parent, 0o700)
            with corrections_lock:
                flags = os.O_CREAT | os.O_APPEND | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
                fd = os.open(resolved_corrections_path, flags, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                    st = os.fstat(fd)
                    if not stat.S_ISREG(st.st_mode) or (st.st_mode & 0o077) != 0:
                        raise OSError("unsafe corrections log file")
                    view = memoryview(line_bytes)
                    written = 0
                    while written < len(view):
                        n = os.write(fd, view[written:])
                        if n <= 0:
                            raise OSError("short write to corrections log")
                        written += n
                finally:
                    os.close(fd)

        try:
            await anyio.to_thread.run_sync(_append_line)
        except OSError:
            return JSONResponse({"ok": False, "error": "write_failed"}, status_code=500)
        return {"ok": True}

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
    parser.add_argument(
        "--no-triage",
        action="store_true",
        help="Disable Stage-1 surprisal audit triage (score every question unconditionally)",
    )
    parser.add_argument(
        "--corrections-log",
        default=DEFAULT_CORRECTIONS_LOG,
        help="Path to local 0600 JSONL file for opt-in POST /v1/corrections logging",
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

    triage_enabled = not args.no_triage
    if backend == "mlx":
        model_source, model_name = resolve_mlx_model(args)
        print(
            f"[OpenJev] Loading {model_name} (backend=mlx, mode={args.mode}, n_ctx={args.n_ctx}, triage={triage_enabled})...",
            flush=True,
        )
        engine: BaseOpenJevEngine = MlxOpenJevEngine(
            model_source=model_source,
            model_name=model_name,
            default_mode=args.mode,
            temperature=args.temperature,
            n_ctx=args.n_ctx,
            triage_enabled=triage_enabled,
        )
    else:
        model_path, model_name = resolve_model_path(args)
        print(
            f"[OpenJev] Loading {model_name} (backend=llama-cpp, mode={args.mode}, threads={args.threads}, n_ctx={args.n_ctx}, n_gpu_layers={args.n_gpu_layers}, triage={triage_enabled})...",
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
            triage_enabled=triage_enabled,
        )

    print(f"[OpenJev] Ready on http://{args.host}:{args.port} (/v1/systemone, /v1/corrections, /health)", flush=True)
    app = create_app(engine, quiet=args.quiet, corrections_log_path=args.corrections_log)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
