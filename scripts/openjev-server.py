#!/usr/bin/env python3
"""
VoidInput Local OpenJev Server (System One Direct-Readout Engine)
=================================================================
Zero-generation, calibrated probabilistic decision server speaking the
TypeSafe Jev / OpenJev `/v1/systemone` and `/v1/decisions` wire protocol.

Powered by `llama-cpp-python` on local CPU / Apple Metal / CUDA with open GGUF
weights (default: `Qwen/Qwen2.5-0.5B-Instruct-GGUF` Q4_K_M, ~400 MB).

Two direct-readout modes (zero autoregressive text decoding in both):
  1. `logprob` (default for IME):
     Computes exact conditional sequence log-likelihood
     log P(option + suffix | prefix) via a single batched prefill per candidate,
     then normalizes with softmax(scores / temperature). Gives true bidirectional
     left+right context scoring with zero option-order bias and calibrated posteriors.
  2. `direct_letter` (classic OpenJev A/B/C single-pass readout):
     Runs ONE forward pass per question ending before the option letter (`A`..`F`),
     reads raw next-token logits at those exact letter token IDs, and applies softmax.

Usage:
  python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765
  python3 scripts/openjev-server.py --preset qwen2.5-1.5b --port 8765 --mode logprob
"""

from __future__ import annotations

import argparse
import math
import os
import re
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from llama_cpp import Llama
from pydantic import BaseModel, Field

MODEL_PRESETS: Dict[str, Dict[str, str]] = {
    "qwen2.5-0.5b": {
        "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "file": "qwen2.5-0.5b-instruct-q4_k_m.gguf",
    },
    "qwen2.5-1.5b": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        "file": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    },
    "qwen3-0.6b": {
        "repo": "Qwen/Qwen3-0.6B-GGUF",
        "file": "Qwen3-0.6B-Q8_0.gguf",
    },
}

LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H"]
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]")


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


def softmax_scores(values: List[float], temperature: float = 1.0) -> List[float]:
    if not values:
        return []
    t = max(1e-4, float(temperature))
    scaled = [v / t for v in values]
    m = max(scaled)
    exps = [math.exp(v - m) for v in scaled]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def log_softmax_at_index(logits_row: np.ndarray, token_id: int) -> float:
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


class OpenJevEngine:
    def __init__(
        self,
        model_path: str,
        model_name: str,
        default_mode: str = "logprob",
        temperature: float = 1.0,
        n_threads: int = 1,
        n_ctx: int = 1024,
    ) -> None:
        self.model_path = model_path
        self.model_name = model_name
        self.default_mode = default_mode
        self.temperature = temperature
        self.n_ctx = n_ctx
        self.lock = threading.Lock()
        self.llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_threads_batch=n_threads,
            logits_all=True,
            verbose=False,
        )
        # Pre-resolve single-token IDs for A..H for direct_letter mode
        self.letter_token_ids: Dict[str, int] = {}
        for ch in LETTERS:
            toks = self.llm.tokenize(ch.encode("utf-8"), add_bos=False)
            if toks:
                self.letter_token_ids[ch] = toks[-1]

        # Pre-resolve Yes/No token IDs for `noul` questions
        yes_toks = self.llm.tokenize(b"Yes", add_bos=False)
        no_toks = self.llm.tokenize(b"No", add_bos=False)
        self.yes_token_id = yes_toks[-1] if yes_toks else 0
        self.no_token_id = no_toks[-1] if no_toks else 0

    def _sum_logprobs_vectorized(self, scores_mat: np.ndarray, tokens: List[int], start_pos: int) -> float:
        """Vectorized float32 log-softmax over only the scored token positions."""
        begin = max(1, start_pos)
        n = len(tokens)
        if begin >= n:
            return 0.0
        rows = scores_mat[begin - 1 : n - 1].astype(np.float32, copy=False)
        targets = np.asarray(tokens[begin:n], dtype=np.int64)
        max_vals = np.max(rows, axis=1, keepdims=True)
        lse = max_vals[:, 0] + np.log(np.sum(np.exp(rows - max_vals), axis=1))
        chosen = rows[np.arange(len(targets)), targets]
        return float(np.sum(chosen - lse))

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

    def score_choice_logprob(
        self,
        state: str,
        q: QuestionSpec,
        temperature: float,
    ) -> Dict[str, Any]:
        options = q.options[: len(LETTERS)]
        if len(options) == 1:
            return {
                "type": "choice",
                "answer": options[0],
                "confidence": 1.0,
                "probabilities": {options[0]: 1.0},
            }

        prefix = (q.prefix or "").rstrip()
        suffix = (q.suffix or "").lstrip()

        # Build shared context prefix (evaluated ONCE in KV cache across all candidates!)
        base_prefix_text = self._build_shared_context_prefix(state)
        max_tokens = max(128, self.n_ctx - 8)

        def tokenize_all(prefix_header: str) -> List[List[int]]:
            out: List[List[int]] = []
            for opt in options:
                sentence = join_with_natural_space(prefix, opt, suffix)
                full_text = f"{prefix_header}{sentence}"
                out.append(self.llm.tokenize(full_text.encode("utf-8"), add_bos=True))
            return out

        tokenized_opts = tokenize_all(base_prefix_text)
        # Safety clamp: if an unusually long input approaches n_ctx, gracefully drop header context
        if max(len(t) for t in tokenized_opts) > max_tokens:
            tokenized_opts = tokenize_all("用户输入：")
        if max(len(t) for t in tokenized_opts) > max_tokens:
            tokenized_opts = [t[-max_tokens:] for t in tokenized_opts]

        # Find exact longest common token prefix across all candidate sentences
        common_len = min(len(t) for t in tokenized_opts)
        lcp = 1
        while lcp < common_len and all(t[lcp] == tokenized_opts[0][lcp] for t in tokenized_opts[1:]):
            lcp += 1

        # Evaluate shared prefix ONCE and reuse its KV cache for every candidate!
        shared_prefix = tokenized_opts[0][:lcp]
        self.llm.reset()
        self.llm.eval(shared_prefix)
        # Save logit row at lcp-1 so we can score the first diverging token at index lcp
        prefix_last_logit = self.llm.scores[lcp - 1].copy()

        raw_scores: List[float] = []
        for toks in tokenized_opts:
            tail = toks[lcp:]
            if not tail:
                raw_scores.append(0.0)
                continue
            # Truncate KV cache back to lcp (instant, zero recomputation of shared prefix!)
            self.llm._ctx.kv_cache_seq_rm(0, lcp, -1)
            self.llm.n_tokens = lcp
            self.llm.eval(tail)

            # First diverging token scored against saved prefix_last_logit
            lp = log_softmax_at_index(prefix_last_logit, tail[0])
            # Remaining tail tokens scored against self.llm.scores[lcp .. len-2]
            if len(tail) > 1:
                lp += self._sum_logprobs_vectorized(self.llm.scores, toks, lcp + 1)
            raw_scores.append(lp)

        probs = softmax_scores(raw_scores, temperature=temperature)
        best_idx = int(np.argmax(probs))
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
        tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        self.llm.reset()
        self.llm.eval(tokens)
        last_logits = self.llm.scores[len(tokens) - 1]

        letter_logits: List[float] = []
        for i in range(len(options)):
            tid = self.letter_token_ids[LETTERS[i]]
            letter_logits.append(float(last_logits[tid]))

        probs = softmax_scores(letter_logits, temperature=temperature)
        best_idx = int(np.argmax(probs))
        return {
            "type": "choice",
            "answer": options[best_idx],
            "confidence": round(float(probs[best_idx]), 4),
            "probabilities": {opt: round(float(p), 4) for opt, p in zip(options, probs)},
        }

    def score_noul(self, state: str, q: QuestionSpec, temperature: float) -> Dict[str, Any]:
        prompt = f"{state}\nQuestion: {q.instructions}\nAnswer (Yes or No): "
        tokens = self.llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        self.llm.reset()
        self.llm.eval(tokens)
        last_logits = self.llm.scores[len(tokens) - 1]
        probs = softmax_scores(
            [float(last_logits[self.yes_token_id]), float(last_logits[self.no_token_id])],
            temperature=temperature,
        )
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


def resolve_model_path(args: argparse.Namespace) -> tuple[str, str]:
    if args.model_path:
        return args.model_path, os.path.basename(args.model_path)
    preset = MODEL_PRESETS[args.preset]
    repo = args.repo or preset["repo"]
    filename = args.file or preset["file"]
    print(f"[OpenJev] Ensuring GGUF weights {repo} / {filename} ...", flush=True)
    path = hf_hub_download(repo_id=repo, filename=filename)
    return path, f"{args.preset} ({filename})"


def create_app(engine: OpenJevEngine) -> FastAPI:
    app = FastAPI(title="VoidInput Local OpenJev Server", version="0.1.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "openjev",
            "ready": True,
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
        return engine.evaluate(req)

    return app


def main() -> None:
    cpu_cnt = os.cpu_count() or 1
    default_threads = 1 if cpu_cnt <= 2 else max(2, cpu_cnt // 2)
    parser = argparse.ArgumentParser(description="VoidInput Local OpenJev System One Server")
    parser.add_argument("--preset", choices=list(MODEL_PRESETS.keys()), default="qwen2.5-0.5b")
    parser.add_argument("--repo", default=None, help="Optional custom Hugging Face GGUF repo")
    parser.add_argument("--file", default=None, help="Optional custom GGUF filename inside repo")
    parser.add_argument("--model-path", default=None, help="Optional local path to a .gguf file")
    parser.add_argument("--mode", choices=["logprob", "direct_letter"], default="logprob")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--threads", type=int, default=default_threads)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    model_path, model_name = resolve_model_path(args)
    print(f"[OpenJev] Loading {model_name} (mode={args.mode}, threads={args.threads}, n_ctx={args.n_ctx})...", flush=True)
    engine = OpenJevEngine(
        model_path=model_path,
        model_name=model_name,
        default_mode=args.mode,
        temperature=args.temperature,
        n_threads=args.threads,
        n_ctx=args.n_ctx,
    )
    print(f"[OpenJev] Ready on http://{args.host}:{args.port} (/v1/systemone, /health)", flush=True)
    app = create_app(engine)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
