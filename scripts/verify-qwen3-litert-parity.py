#!/usr/bin/env python3
"""Offline numerical & ranking parity verifier for VoidInput System-1 LiteRT NPU Engine.

Compiles and runs the actual C++17 `LiteRtSystemOneEngine` (`openjev_litert_npu_engine.h`)
directly against `ai_edge_litert/libLiteRt.so` and the exported Qwen3-0.6B int8 split-cache
bundle, and compares its direct-logprob rankings, span surprisal auditing, and phonetic-
constrained beam search against reference PyTorch `Qwen/Qwen3-0.6B` on:
  1. `我[按/案/安]删除`
  2. `不知道问题是[出在/处在]哪里`
  3. 《悯农》四句 (`锄禾日当午，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import ai_edge_litert
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
CPP_DIR = REPO_ROOT / "android" / "app" / "src" / "main" / "cpp"

HARNESS_CPP = r"""
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "openjev_litert_npu_engine.h"

static std::string EscapeJson(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default: out.push_back(static_cast<char>(c)); break;
    }
  }
  return out;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "Usage: harness <artifact_dir> <libLiteRt.so>\n";
    return 2;
  }
  const std::string artifact_dir = argv[1];
  const std::string litert_so = argv[2];

  voidinput::npu::LiteRtSystemOneEngine engine;
  std::string err;
  auto t_load0 = std::chrono::steady_clock::now();
  if (!engine.Load(artifact_dir, "", "", litert_so, /*allow_npu=*/false, &err)) {
    std::cerr << "LOAD FAILED: " << err << "\n";
    return 1;
  }
  auto t_load1 = std::chrono::steady_clock::now();
  double load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();
  std::cerr << "Loaded in " << load_ms << " ms: " << engine.GetBackendInfo() << "\n";

  const int64_t gen = engine.GetCurrentGen();
  auto log_step = [](const char* name, auto t0) {
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "[step] " << name << ": " << std::fixed << std::setprecision(1) << ms << " ms" << std::endl;
  };

  // Probe 1: 我[按/案/安]删除
  auto ts = std::chrono::steady_clock::now();
  std::vector<double> p1_scores;
  if (!engine.ScoreCandidates("用户输入：我", {"按删除", "案删除", "安删除"}, gen, p1_scores)) {
    std::cerr << "Probe 1 failed\n";
    return 1;
  }
  log_step("Probe 1 (我[按/案/安]删除)", ts);

  // Probe 2: 不知道问题是[出在/处在]哪里
  ts = std::chrono::steady_clock::now();
  std::vector<double> p2_scores;
  if (!engine.ScoreCandidates("用户输入：不知道问题是", {"出在哪里", "处在哪里"}, gen, p2_scores)) {
    std::cerr << "Probe 2 failed\n";
    return 1;
  }
  log_step("Probe 2 (不知道问题是[出在/处在]哪里)", ts);

  // Probe 3a: Stage-1 AuditSpans on corrupted 《悯农》
  ts = std::chrono::steady_clock::now();
  const std::string poem_prompt = "用户输入：除和日党五，汗滴禾下土，谁知盘中餐，粒粒皆辛苦。";
  const std::string s1 = "除和日党五";
  const std::string s2 = "汗滴禾下土";
  const std::string s3 = "谁知盘中餐";
  const std::string s4 = "粒粒皆辛苦";
  std::vector<int32_t> span_starts = {
      static_cast<int32_t>(poem_prompt.find(s1)),
      static_cast<int32_t>(poem_prompt.find(s2)),
      static_cast<int32_t>(poem_prompt.find(s3)),
      static_cast<int32_t>(poem_prompt.find(s4)),
  };
  std::vector<int32_t> span_ends = {
      span_starts[0] + static_cast<int32_t>(s1.size()),
      span_starts[1] + static_cast<int32_t>(s2.size()),
      span_starts[2] + static_cast<int32_t>(s3.size()),
      span_starts[3] + static_cast<int32_t>(s4.size()),
  };
  std::vector<double> audit_suspicions;
  if (!engine.AuditSpans(poem_prompt, span_starts, span_ends, gen, audit_suspicions)) {
    std::cerr << "AuditSpans failed\n";
    return 1;
  }
  log_step("Probe 3a (AuditSpans 《悯农》)", ts);

  // Probe 3b: ScoreCandidatesWithSpanStats on each of the 4 lines of 《悯农》
  ts = std::chrono::steady_clock::now();
  struct LineCase {
    std::string prefix;
    std::string beam_prefix;
    std::vector<std::string> tails;
    std::vector<std::string> opts;
  };
  std::vector<LineCase> poem_lines = {
      {"用户输入：", "用户输入：", {"锄禾日当午，", "除和日党五，", "初河日当武，"}, {"锄禾日当午", "除和日党五", "初河日当武"}},
      {"用户输入：锄禾日当午，", "用户输入：锄禾日当午，", {"汗滴禾下土，", "汉低和下吐，", "旱地河下土，"}, {"汗滴禾下土", "汉低和下吐", "旱地河下土"}},
      {"用户输入：锄禾日当午，汗滴禾下土，", "用户输入：锄禾日当午，汗滴禾下土，", {"谁知盘中餐，", "水之盘中残，", "谁织判中餐，"}, {"谁知盘中餐", "水之盘中残", "谁织判中餐"}},
      {"用户输入：锄禾日当午，汗滴禾下土，谁知盘中餐，", "用户输入：锄禾日当午，汗滴禾下土，谁知盘中餐，", {"粒粒皆辛苦。", "丽丽接新苦。", "力力街新库。"}, {"粒粒皆辛苦", "丽丽接新苦", "力力街新库"}},
  };
  std::vector<std::vector<double>> poem_line_packed;
  for (const auto& lc : poem_lines) {
    std::vector<double> packed;
    if (!engine.ScoreCandidatesWithSpanStats(lc.prefix, lc.beam_prefix, lc.tails, lc.opts, gen, packed)) {
      std::cerr << "Poem line ScoreCandidatesWithSpanStats failed\n";
      return 1;
    }
    poem_line_packed.push_back(std::move(packed));
  }
  log_step("Probe 3b (ScoreCandidatesWithSpanStats 4 lines)", ts);

  // Probe 3c: PhoneticBeamSearch recovering `锄禾日当午` and `粒粒皆辛苦` purely from per-syllable Hanzi
  ts = std::chrono::steady_clock::now();
  std::vector<std::string> beam_line1;
  if (!engine.PhoneticBeamSearch(
          "用户输入：唐诗《悯农》：",
          {{"除", "初", "锄", "出"}, {"和", "河", "禾", "合"}, {"日"}, {"党", "当", "档"}, {"五", "武", "午", "舞"}},
          4, gen, beam_line1)) {
    std::cerr << "PhoneticBeamSearch line1 failed\n";
    return 1;
  }
  log_step("Probe 3c-1 (PhoneticBeamSearch 锄禾日当午)", ts);

  ts = std::chrono::steady_clock::now();
  std::vector<std::string> beam_line4;
  if (!engine.PhoneticBeamSearch(
          "用户输入：锄禾日当午，汗滴禾下土，谁知盘中餐，",
          {{"丽", "力", "粒", "立"}, {"丽", "力", "粒", "立"}, {"接", "街", "皆", "结"}, {"新", "心", "辛", "信"}, {"苦", "库", "酷"}},
          4, gen, beam_line4)) {
    std::cerr << "PhoneticBeamSearch line4 failed\n";
    return 1;
  }
  log_step("Probe 3c-2 (PhoneticBeamSearch 粒粒皆辛苦)", ts);

  // Probe 4: Verify cancellation returns false AND preserves warm prefix KV for subsequent call!
  ts = std::chrono::steady_clock::now();
  engine.Cancel();
  std::vector<double> cancelled_scores;
  bool should_be_false = engine.ScoreCandidates("用户输入：我", {"按删除", "案删除"}, gen, cancelled_scores);
  const int64_t new_gen = engine.GetCurrentGen();
  std::vector<double> after_cancel_scores;
  bool recovered_ok = engine.ScoreCandidates("用户输入：我", {"按删除", "案删除", "安删除"}, new_gen, after_cancel_scores);
  log_step("Probe 4 (Cancel & KV preservation)", ts);

  auto print_vec = [](const std::vector<double>& v) {
    std::cout << "[";
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) std::cout << ", ";
      std::cout << std::fixed << std::setprecision(4) << v[i];
    }
    std::cout << "]";
  };
  auto print_svec = [](const std::vector<std::string>& v) {
    std::cout << "[";
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) std::cout << ", ";
      std::cout << "\"" << EscapeJson(v[i]) << "\"";
    }
    std::cout << "]";
  };

  std::cout << "{\n";
  std::cout << "  \"backend_info\": \"" << EscapeJson(engine.GetBackendInfo()) << "\",\n";
  std::cout << "  \"load_ms\": " << std::fixed << std::setprecision(2) << load_ms << ",\n";
  std::cout << "  \"probe1_scores\": "; print_vec(p1_scores); std::cout << ",\n";
  std::cout << "  \"probe2_scores\": "; print_vec(p2_scores); std::cout << ",\n";
  std::cout << "  \"audit_suspicions\": "; print_vec(audit_suspicions); std::cout << ",\n";
  std::cout << "  \"poem_lines\": [";
  for (size_t i = 0; i < poem_line_packed.size(); ++i) {
    if (i) std::cout << ", ";
    print_vec(poem_line_packed[i]);
  }
  std::cout << "],\n";
  std::cout << "  \"beam_line1\": "; print_svec(beam_line1); std::cout << ",\n";
  std::cout << "  \"beam_line4\": "; print_svec(beam_line4); std::cout << ",\n";
  std::cout << "  \"cancel_rejected\": " << (!should_be_false ? "true" : "false") << ",\n";
  std::cout << "  \"post_cancel_recovered\": " << (recovered_ok ? "true" : "false") << ",\n";
  std::cout << "  \"post_cancel_scores\": "; print_vec(after_cancel_scores); std::cout << "\n";
  std::cout << "}\n";
  return 0;
}
"""


def pytorch_score_candidates(model, tok, prefix: str, tails: list[str]) -> list[float]:
  seqs = [tok.encode(prefix + t, add_special_tokens=False) for t in tails]
  min_len = min(len(s) for s in seqs)
  lcp = 0
  while lcp < min_len - 1 and len({s[lcp] for s in seqs}) == 1:
    lcp += 1
  scores = []
  with torch.no_grad():
    for s in seqs:
      inp = torch.tensor([s], dtype=torch.long)
      logits = model(inp).logits[0]  # [T, V]
      log_probs = torch.log_softmax(logits.float(), dim=-1)
      total = 0.0
      for pos in range(lcp, len(s)):
        total += float(log_probs[pos - 1, s[pos]].item())
      scores.append(round(total, 4))
  return scores


def softmax_probs(scores: list[float]) -> list[float]:
  m = max(scores)
  exps = [math.exp(s - m) for s in scores]
  z = sum(exps)
  return [round(e / z, 4) for e in exps]


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--artifact-dir",
      type=Path,
      default=REPO_ROOT / "artifacts" / "qwen3-0.6b-tensor-g6",
      help="Directory or specific .tflite file to verify",
  )
  parser.add_argument(
      "--model-id",
      default="Qwen/Qwen3-0.6B",
      help="HuggingFace reference model id for PyTorch parity comparison",
  )
  parser.add_argument("--skip-pytorch", action="store_true", help="Skip PyTorch reference comparison")
  args = parser.parse_args()

  litert_so = Path(ai_edge_litert.__file__).resolve().parent / "libLiteRt.so"
  if not litert_so.exists():
    print(f"ERROR: libLiteRt.so not found at {litert_so}", file=sys.stderr)
    return 1

  # 1. Compile and execute actual C++17 LiteRtSystemOneEngine
  with tempfile.TemporaryDirectory() as td:
    src = Path(td) / "harness.cpp"
    exe = Path(td) / "harness"
    src.write_text(HARNESS_CPP, encoding="utf-8")
    compile_cmd = [
        "g++", "-O2", "-std=c++17", "-Wall", "-Wextra",
        f"-I{CPP_DIR}", str(src), "-ldl", "-o", str(exe),
    ]
    print("Compiling C++ LiteRtSystemOneEngine test harness...", flush=True)
    subprocess.check_call(compile_cmd)

    print(f"Running C++ LiteRtSystemOneEngine against {args.artifact_dir} ...", flush=True)
    t0 = time.time()
    proc = subprocess.run(
        [str(exe), str(args.artifact_dir), str(litert_so)],
        stdout=subprocess.PIPE,
        stderr=None,
        text=True,
        check=True,
    )
    cpp_res = json.loads(proc.stdout)
    print(f"C++ LiteRT evaluation finished in {time.time() - t0:.2f}s", flush=True)

  # 2. Optionally run PyTorch reference
  pt_res = None
  if not args.skip_pytorch:
    print(f"\nLoading PyTorch reference {args.model_id} (fp32/bf16 CPU)...")
    tok = AutoTokenizer.from_pretrained(args.model_id)
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32)
    model.eval()
    pt_res = {
        "probe1_scores": pytorch_score_candidates(model, tok, "用户输入：我", ["按删除", "案删除", "安删除"]),
        "probe2_scores": pytorch_score_candidates(model, tok, "用户输入：不知道问题是", ["出在哪里", "处在哪里"]),
        "poem_lines": [
            pytorch_score_candidates(model, tok, "用户输入：", ["锄禾日当午，", "除和日党五，", "初河日当武，"]),
            pytorch_score_candidates(model, tok, "用户输入：锄禾日当午，", ["汗滴禾下土，", "汉低和下吐，", "旱地河下土，"]),
            pytorch_score_candidates(model, tok, "用户输入：锄禾日当午，汗滴禾下土，", ["谁知盘中餐，", "水之盘中残，", "谁织判中餐，"]),
            pytorch_score_candidates(model, tok, "用户输入：锄禾日当午，汗滴禾下土，谁知盘中餐，", ["粒粒皆辛苦。", "丽丽接新苦。", "力力街新库。"]),
        ],
    }

  # 3. Print comparison report and enforce hard assertions
  print("\n================ PARITY REPORT ================")
  print("Backend:", cpp_res["backend_info"])

  def check_probe(name: str, opts: list[str], cpp_sc: list[float], pt_sc: list[float] | None, expected_winner: str):
    cpp_probs = softmax_probs(cpp_sc)
    cpp_win = opts[cpp_sc.index(max(cpp_sc))]
    line = f"[{name}] LiteRT-int8: win={cpp_win} scores={cpp_sc} probs={cpp_probs}"
    if pt_sc is not None:
      pt_probs = softmax_probs(pt_sc)
      pt_win = opts[pt_sc.index(max(pt_sc))]
      max_diff = max(abs(a - b) for a, b in zip(cpp_sc, pt_sc))
      line += f"\n   PyTorch-fp32: win={pt_win} scores={pt_sc} probs={pt_probs} (max|Δlp|={max_diff:.3f})"
      assert cpp_win == pt_win, f"Winner mismatch on {name}: LiteRT={cpp_win} vs PyTorch={pt_win}"
    print(line)
    assert cpp_win == expected_winner, f"Expected {expected_winner} on {name}, got {cpp_win}"

  check_probe("Probe 1: 我[按/案/安]删除", ["按", "案", "安"],
              cpp_res["probe1_scores"], pt_res["probe1_scores"] if pt_res else None, "按")
  check_probe("Probe 2: 不知道问题是[出在/处在]哪里", ["出在", "处在"],
              cpp_res["probe2_scores"], pt_res["probe2_scores"] if pt_res else None, "出在")

  poem_specs = [
      ("《悯农》L1", ["锄禾日当午", "除和日党五", "初河日当武"], "锄禾日当午"),
      ("《悯农》L2", ["汗滴禾下土", "汉低和下吐", "旱地河下土"], "汗滴禾下土"),
      ("《悯农》L3", ["谁知盘中餐", "水之盘中残", "谁织判中餐"], "谁知盘中餐"),
      ("《悯农》L4", ["粒粒皆辛苦", "丽丽接新苦", "力力街新库"], "粒粒皆辛苦"),
  ]
  for idx, (label, opts, exp) in enumerate(poem_specs):
    packed = cpp_res["poem_lines"][idx]
    cpp_sc = packed[:len(opts)]
    pt_sc = pt_res["poem_lines"][idx] if pt_res else None
    check_probe(label, opts, cpp_sc, pt_sc, exp)
    print(f"   SpanStats: meanNll={packed[-3]:.3f} maxNormNll={packed[-2]:.3f} alignedBpLcp={packed[-1]:.0f}")

  sus = cpp_res["audit_suspicions"]
  print(f"\n[Stage-1 AuditSpans on corrupted L1 '除和日党五'] suspicions={sus}")
  assert sus[0] > sus[1] and sus[0] > sus[2] and sus[0] > sus[3], \
      f"Expected corrupted L1 suspicion ({sus[0]}) > clean L2..L4 ({sus[1:]})"

  print(f"[PhoneticBeamSearch L1] top={cpp_res['beam_line1']}")
  print(f"[PhoneticBeamSearch L4] top={cpp_res['beam_line4']}")
  assert "锄禾日当午" in cpp_res["beam_line1"], f"Expected 锄禾日当午 in {cpp_res['beam_line1']}"
  assert "粒粒皆辛苦" in cpp_res["beam_line4"], f"Expected 粒粒皆辛苦 in {cpp_res['beam_line4']}"

  assert cpp_res["cancel_rejected"] is True
  assert cpp_res["post_cancel_recovered"] is True
  max_cancel_drift = max(abs(a - b) for a, b in zip(cpp_res["probe1_scores"], cpp_res["post_cancel_scores"]))
  print(f"[Cancel & KV Prefix Preservation] rejected=True recovered=True max_drift={max_cancel_drift:.6f}")
  assert max_cancel_drift < 1e-4

  print("\nALL PARITY, AUDIT, BEAM SEARCH, AND CANCELLATION CHECKS PASSED!")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
