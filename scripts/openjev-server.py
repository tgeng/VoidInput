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
import contextlib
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
    MAX_TRIAGE_SLOTS: int = 6
    MAX_TRIAGE_SPANS: int = 2
    MAX_TRIAGE_TOTAL: int = 8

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
        raw_prefix = q.prefix or ""
        raw_suffix = q.suffix or ""
        prefix_had_space = bool(raw_prefix) and raw_prefix[-1].isspace()
        suffix_had_space = bool(raw_suffix) and raw_suffix[0].isspace()
        prefix = raw_prefix.rstrip()
        suffix = raw_suffix.lstrip()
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

        if not tokenized_opts:
            return tokenized_opts, 0
        min_len = min(len(t) for t in tokenized_opts)
        lcp = min(self._longest_common_prefix(tokenized_opts), max(0, min_len - 1))
        return tokenized_opts, lcp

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

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
        cancel_event: Optional[threading.Event] = None,
        prepared: Optional[tuple[List[List[int]], int]] = None,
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

        skipped = [choice_items[i] for i in range(n) if i not in kept]
        return kept, skipped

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
        cancel_event: Optional[threading.Event] = None,
        prepared: Optional[tuple[List[List[int]], int]] = None,
    ) -> Dict[str, Any]:
        options = list(q.options)
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        tokenized_opts, lcp = (
            prepared if prepared is not None else self._prepare_logprob_candidates(state, options, q)
        )

        if lcp == 0:
            raw_scores: List[float] = []
            kv_tokens: List[int] = []
            for toks in tokenized_opts:
                self._check_cancelled(cancel_event)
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
        self._cached_tokens = list(shared_prefix)
        self._check_cancelled(cancel_event)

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
                lp += self._sum_logprobs_vectorized(self.llm.scores, toks, lcp + 1)
            raw_scores.append(lp)

        self._cached_tokens = list(kv_tokens)
        return self._format_choice_result(options, raw_scores, temperature)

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

    def _forward_last_logit(self, arr: Any, cache: Any = None) -> Any:
        mx = self._mx
        if self._can_slice_last_logit():
            hidden = self.model.model(arr, cache=cache)[:, -1:, :]
            return self._project_hidden(hidden)[0, 0, :].astype(mx.float32)
        return self.model(arr, cache=cache)[0, -1, :].astype(mx.float32)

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

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
        cancel_event: Optional[threading.Event] = None,
        prepared: Optional[tuple[List[List[int]], int]] = None,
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
        tokenized_opts, lcp = (
            prepared if prepared is not None else self._prepare_logprob_candidates(state, options, q)
        )

        if lcp == 0:
            raw_scores: List[float] = []
            for toks in tokenized_opts:
                self._check_cancelled(cancel_event)
                if len(toks) <= 1:
                    raw_scores.append(0.0)
                    continue
                logits = self._forward_all_logits(mx.array([toks[:-1]], dtype=mx.int32))
                rows = logits[0].astype(mx.float32)
                lp_arr = self._sum_sequence_logprobs(rows, toks[1:])
                mx.eval(lp_arr)
                raw_scores.append(float(lp_arr.item()))
            return self._format_choice_result(options, raw_scores, temperature)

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
            raw_scores = [float(x) for x in first_lps_arr.tolist()]
            return self._format_choice_result(options, raw_scores, temperature)

        kv_cls = self._kv_cache_cls
        can_batch_kv = (
            kv_cls is not None
            and bool(prefix_cache)
            and L > 0
            and all(
                type(c) is kv_cls
                and getattr(c, "keys", None) is not None
                and getattr(c, "values", None) is not None
                and getattr(c, "offset", None) == L
                and getattr(c.keys, "ndim", 0) == 4
                and c.keys.shape[0] == 1
                and c.keys.shape[2] >= L
                and getattr(c.values, "ndim", 0) == 4
                and c.values.shape[0] == 1
                and c.values.shape[2] >= L
                for c in prefix_cache
            )
        )

        if can_batch_kv:
            K = len(multi_indices)
            max_feed = max(len(tokenized_opts[i]) - lcp - 1 for i in multi_indices)
            batch_inputs: List[List[int]] = []
            targets: List[List[int]] = []
            mask: List[List[float]] = []
            for idx in multi_indices:
                tail = tokenized_opts[idx][lcp:]
                feed = tail[:-1]
                tgt = tail[1:]
                pad_len = max_feed - len(feed)
                batch_inputs.append(feed + [self._pad_token_id] * pad_len)
                targets.append(tgt + [0] * pad_len)
                mask.append([1.0] * len(tgt) + [0.0] * pad_len)

            batch_cache = []
            for c in prefix_cache:
                bc = kv_cls()
                bc.keys = mx.repeat(c.keys[:, :, :L, :], K, axis=0)
                bc.values = mx.repeat(c.values[:, :, :L, :], K, axis=0)
                bc.offset = L
                batch_cache.append(bc)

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
            tail_sums = mx.sum(
                (chosen - lse) * mx.array(mask, dtype=mx.float32),
                axis=-1,
            )
            mx.eval(first_lps_arr, tail_sums)

            raw_scores = [float(x) for x in first_lps_arr.tolist()]
            tail_sum_vals = [float(x) for x in tail_sums.tolist()]
            for pos_in_multi, opt_idx in enumerate(multi_indices):
                raw_scores[opt_idx] += tail_sum_vals[pos_in_multi]
            del batch_cache, tail_logits, tail_logits_f32, lse, chosen, tail_sums
            return self._format_choice_result(options, raw_scores, temperature)

        # Safe fallback for non-trimmable or non-KVCache models (RotatingKVCache / ArraysCache).
        mx.eval(first_lps_arr)
        raw_scores = [float(x) for x in first_lps_arr.tolist()]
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
                    tail_lp = self._sum_sequence_logprobs(rows, tail[1:])
                    mx.eval(tail_lp)
                    raw_scores[opt_idx] += float(tail_lp.item())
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
                    tail_lp = self._sum_sequence_logprobs(rows, tail[1:])
                    mx.eval(tail_lp)
                    raw_scores[opt_idx] += float(tail_lp.item())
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
                tail_lp = self._sum_sequence_logprobs(rows, tail[1:])
                mx.eval(tail_lp)
                raw_scores[opt_idx] += float(tail_lp.item())

        return self._format_choice_result(options, raw_scores, temperature)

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


def create_app(engine: BaseOpenJevEngine, quiet: bool = False) -> Any:
    import anyio
    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel as PydanticBaseModel

    if not issubclass(SystemOneRequest, PydanticBaseModel):
        raise RuntimeError("pydantic is required to run the FastAPI server.")

    app = FastAPI(title="VoidInput Local OpenJev Server", version="0.1.0")
    in_flight_by_clause: Dict[str, threading.Event] = {}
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
            has_pna_or_origin = scope.get("method") == "OPTIONS" or any(
                k.lower() in (b"access-control-request-private-network", b"origin")
                for k, _ in raw_headers
            )
            if not has_pna_or_origin:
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

    print(f"[OpenJev] Ready on http://{args.host}:{args.port} (/v1/systemone, /health)", flush=True)
    app = create_app(engine, quiet=args.quiet)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
