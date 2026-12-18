#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "litert_c_api_loader.h"
#include "qwen_bpe_tokenizer.h"

#ifdef __ANDROID__
#include <android/log.h>
#define VI_NPU_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "VoidInputLiteRtNpu", __VA_ARGS__)
#define VI_NPU_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "VoidInputLiteRtNpu", __VA_ARGS__)
#define VI_NPU_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "VoidInputLiteRtNpu", __VA_ARGS__)
#else
#include <cstdio>
#define VI_NPU_LOGI(...) do { std::fprintf(stderr, "[LiteRtNpu INFO] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define VI_NPU_LOGW(...) do { std::fprintf(stderr, "[LiteRtNpu WARN] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#define VI_NPU_LOGE(...) do { std::fprintf(stderr, "[LiteRtNpu ERR ] " __VA_ARGS__); std::fprintf(stderr, "\n"); } while (0)
#endif

namespace voidinput {
namespace npu {

namespace fs = std::filesystem;

// Pure C++17 LiteRT CompiledModel System-1 Direct-Logprob NPU Engine.
//
// Drives split-cache + externalized-embedder Qwen3 `.tflite` models (AOT-compiled
// for Google Tensor G6 EdgeTPU NPU, or uncompiled CPU/JIT fallback) directly via
// LiteRT C `CompiledModel` API, bypassing LiteRT-LM's generative chat/regex wrapper.
//
// Exposes the exact System-1 primitives required by VoidInput:
//   1. AuditSpans: single-pass prefill (when prefill emits [1, L, V] logits) or
//      decode stepping to compute CJK-normalized per-token surprisal & warm KV cache.
//   2. ScoreCandidates / ScoreCandidatesWithSpanStats: zero-copy shared prefix KV
//      scoring returning exact log P(opt + suffix | prefix), meanNll, maxNormNll,
//      and alignedBpLcp.
//   3. PhoneticBeamSearch: raw-logit decode beam search strictly constrained to
//      `syllables[step]` (0% hallucination) using lightweight per-token KV slices
//      that never mutate the warmed prefix KV slots.
//   4. Lock-free `Cancel()` via atomic `cancel_gen` + LiteRtSetCompiledModelCancellationFunction,
//      strictly preserving committed prefix KV on interruption.
class LiteRtSystemOneEngine {
 public:
  struct TensorSpec {
    std::string name;
    litert::LiteRtParamIndex index = 0;
    litert::LiteRtRankedTensorType type{};
    size_t num_elements = 0;
    size_t byte_size = 0;
  };

  struct SignatureInfo {
    std::string key;
    litert::LiteRtParamIndex sig_index = 0;
    litert::LiteRtCompiledModel owner_compiled = nullptr;
    bool is_non_cpu_fully_accel = false;
    bool is_fully_accel = false;
    int64_t owner_load_ms = 0;
    mutable double ema_run_us = 0.0;
    mutable int32_t run_count = 0;
    std::vector<TensorSpec> inputs;
    std::vector<TensorSpec> outputs;
    std::unordered_map<std::string, size_t> input_by_name;
    std::unordered_map<std::string, size_t> output_by_name;

    // Pre-allocated TensorBuffers aligned to signature order (reused across runs).
    std::vector<litert::LiteRtTensorBuffer> input_buffers;
    std::vector<litert::LiteRtTensorBuffer> output_buffers;
    // Ownership mask: false for shared KV cache buffers owned at engine level.
    std::vector<bool> owns_input_buffer;

    // Decoded properties for prefill/decode signatures.
    int32_t seq_len = 0;
    bool has_logits = false;
    int32_t logits_seq_len = 0;
    int32_t vocab_size = 0;
    int input_embeddings_idx = -1;
    int input_tokens_idx = -1;
    int input_pos_idx = -1;
    int input_cos_idx = -1;
    int input_sin_idx = -1;
    int input_mask_idx = -1;
    int output_logits_idx = -1;
    std::vector<int> input_kv_k_idx;   // [num_layers]
    std::vector<int> input_kv_v_idx;   // [num_layers]
    std::vector<int> output_kv_k_idx;  // [num_layers] (kv_slice_k_* or kv_cache_k_*)
    std::vector<int> output_kv_v_idx;  // [num_layers]
  };

  struct KvLayerMeta {
    int32_t num_heads = 0;
    int32_t head_dim = 0;
    int32_t cache_len = 0;
    int32_t k_ts_idx = 2;  // 2 => [1, H, S, D], 3 => [1, H, D, S]
    int32_t v_ts_idx = 3;
    size_t k_elem_bytes = 4;
    size_t v_elem_bytes = 4;
    litert::LiteRtElementType k_dtype = litert::kLiteRtElementTypeFloat32;
    litert::LiteRtElementType v_dtype = litert::kLiteRtElementTypeFloat32;
  };

  // Compact single-token KV slice across all layers (used for beam search backtracking
  // without ever mutating the warmed prefix KV slots [0 .. base_len - 1]).
  struct TokenKvSlice {
    std::vector<std::vector<uint8_t>> k_bytes;  // [num_layers], each = num_heads * head_dim * elem_bytes
    std::vector<std::vector<uint8_t>> v_bytes;
  };

  LiteRtSystemOneEngine() = default;
  ~LiteRtSystemOneEngine() { Release(); }

  LiteRtSystemOneEngine(const LiteRtSystemOneEngine&) = delete;
  LiteRtSystemOneEngine& operator=(const LiteRtSystemOneEngine&) = delete;

  bool Load(const std::string& model_path,
            const std::string& native_lib_dir = "",
            const std::string& cache_dir = "",
            const std::string& litert_so_override = "",
            bool allow_npu = true,
            std::string* err_out = nullptr) {
    std::lock_guard<std::mutex> lock(mu_);
    ReleaseLocked();

    const auto t_load_start = std::chrono::steady_clock::now();
    std::string err;
    if (!api_.Load(litert_so_override.empty() ? nullptr : litert_so_override.c_str(), &err)) {
      SetErr(err_out, err);
      return false;
    }

    // Resolve bundle paths (prefers split model_prefill_*.tflite + model_decode.tflite for ODC NPU,
    // falling back to single-file model_quantized.tflite / direct .tflite path).
    if (!ResolveBundleFiles(model_path, &err)) {
      SetErr(err_out, err);
      return false;
    }

    // Load Qwen3 BPE tokenizer first (fast sanity check before allocating NPU buffers).
    if (!tokenizer_.LoadFromFile(tokenizer_path_, &err)) {
      SetErr(err_out, "Tokenizer load failed: " + err);
      return false;
    }

    // Create LiteRT environment with Tensor G6 dispatch & compiler plugin library paths.
    std::vector<litert::LiteRtEnvOption> env_opts;
    std::string lib_dir_copy = native_lib_dir;
    std::string cache_dir_copy = cache_dir;
    if (!lib_dir_copy.empty()) {
      litert::LiteRtEnvOption o1{};
      o1.tag = litert::kLiteRtEnvOptionTagDispatchLibraryDir;
      o1.value.type = litert::kLiteRtAnyTypeString;
      o1.value.str_value = lib_dir_copy.c_str();
      env_opts.push_back(o1);

      litert::LiteRtEnvOption o2{};
      o2.tag = litert::kLiteRtEnvOptionTagCompilerPluginLibraryDir;
      o2.value.type = litert::kLiteRtAnyTypeString;
      o2.value.str_value = lib_dir_copy.c_str();
      env_opts.push_back(o2);
    }
    if (!cache_dir_copy.empty()) {
      litert::LiteRtEnvOption o3{};
      o3.tag = litert::kLiteRtEnvOptionTagCompilerCacheDir;
      o3.value.type = litert::kLiteRtAnyTypeString;
      o3.value.str_value = cache_dir_copy.c_str();
      env_opts.push_back(o3);
    }

    auto st = api_.CreateEnvironment(
        static_cast<int>(env_opts.size()),
        env_opts.empty() ? nullptr : env_opts.data(),
        &env_);
    if (st != litert::kLiteRtStatusOk || !env_) {
      SetErr(err_out, "LiteRtCreateEnvironment failed: " + api_.StatusString(st));
      ReleaseLocked();
      return false;
    }

    // Compile each main transformer `.tflite` file independently so Google Tensor ODC sees
    // `num_partitions == 1` per model when split into `model_prefill_*.tflite` + `model_decode.tflite`.
    // Each slot independently tries NPU+CPU and falls back to CPU-only if needed.
    const litert::LiteRtHwAcceleratorSet main_accels =
        allow_npu ? (litert::kLiteRtHwAcceleratorNpu | litert::kLiteRtHwAcceleratorCpu)
                  : litert::kLiteRtHwAcceleratorCpu;
    main_models_.reserve(main_model_paths_.size());
    for (const auto& mpath : main_model_paths_) {
      ModelSlot slot;
      slot.path = mpath;
      std::vector<SignatureInfo> slot_sigs;
      const auto t_slot = std::chrono::steady_clock::now();
      if (!LoadSubModel(mpath, main_accels, slot.model, slot.compiled, slot_sigs, &err)) {
        if (allow_npu) {
          VI_NPU_LOGW("NPU|CPU compilation failed for %s (%s), retrying CPU-only",
                      fs::path(mpath).filename().string().c_str(), err.c_str());
          if (!LoadSubModel(mpath, litert::kLiteRtHwAcceleratorCpu,
                            slot.model, slot.compiled, slot_sigs, &err)) {
            SetErr(err_out, "Main model load failed (" + mpath + "): " + err);
            ReleaseLocked();
            return false;
          }
        } else {
          SetErr(err_out, "Main model load failed (" + mpath + "): " + err);
          ReleaseLocked();
          return false;
        }
      }
      slot.load_ms = ElapsedMs(t_slot);

      // Register lock-free cancellation callback on this compiled model.
      api_.SetCompiledModelCancellationFunction(slot.compiled, this, &CheckCancelledTrampoline);

      if (api_.CompiledModelIsNonCpuFullyAccelerated) {
        bool non_cpu = false;
        if (api_.CompiledModelIsNonCpuFullyAccelerated(slot.compiled, &non_cpu) == litert::kLiteRtStatusOk) {
          slot.non_cpu_full = non_cpu;
        }
      }
      if (api_.CompiledModelIsFullyAccelerated) {
        bool fully = false;
        if (api_.CompiledModelIsFullyAccelerated(slot.compiled, &fully) == litert::kLiteRtStatusOk) {
          slot.full_accel = fully;
        }
      }

      VI_NPU_LOGI("Compiled slot %s in %lldms (sigs=%zu, nonCpuFull=%d, fullAccel=%d)",
                  fs::path(mpath).filename().string().c_str(),
                  static_cast<long long>(slot.load_ms),
                  slot_sigs.size(),
                  slot.non_cpu_full ? 1 : 0,
                  slot.full_accel ? 1 : 0);

      for (auto& sig : slot_sigs) {
        sig.owner_compiled = slot.compiled;
        sig.is_non_cpu_fully_accel = slot.non_cpu_full;
        sig.is_fully_accel = slot.full_accel;
        sig.owner_load_ms = slot.load_ms;
        main_sigs_.push_back(std::move(sig));
      }
      main_models_.push_back(std::move(slot));
    }

    // Inspect main model signatures, discover decode, prefill_*, KV layout, and allocate shared buffers.
    if (!AnalyzeAndBindMainModel(&err)) {
      SetErr(err_out, err);
      ReleaseLocked();
      return false;
    }

    // Load optional externalized embedder on CPU.
    if (!embedder_model_path_.empty()) {
      const auto t_emb = std::chrono::steady_clock::now();
      if (!LoadSubModel(embedder_model_path_, litert::kLiteRtHwAcceleratorCpu,
                        emb_model_, emb_compiled_, emb_sigs_, &err)) {
        SetErr(err_out, "Embedder model load failed: " + err);
        ReleaseLocked();
        return false;
      }
      if (!BindEmbedderModel(&err)) {
        SetErr(err_out, err);
        ReleaseLocked();
        return false;
      }
      VI_NPU_LOGI("Loaded embedder %s in %lldms",
                  fs::path(embedder_model_path_).filename().string().c_str(),
                  static_cast<long long>(ElapsedMs(t_emb)));
    }

    // Precompute exact RoPE table [0 .. cache_length - 1] from auxiliary.tflite (if present)
    // or analytically using Qwen3's rope_theta (read from config.json if available).
    if (!InitRopeTable(&err)) {
      SetErr(err_out, err);
      ReleaseLocked();
      return false;
    }

    total_load_ms_ = ElapsedMs(t_load_start);
    loaded_ = true;
    VI_NPU_LOGI("Loaded LiteRT System-1 engine: %s", GetBackendInfoUnlocked().c_str());
    LogTensorDiagnostics();
    return true;
  }

  void Release() {
    std::lock_guard<std::mutex> lock(mu_);
    ReleaseLocked();
  }

  // Lock-free cancellation safe from UI thread on every keystroke.
  void Cancel() {
    cancel_gen_.fetch_add(1, std::memory_order_acq_rel);
  }

  int64_t GetCurrentGen() const {
    return cancel_gen_.load(std::memory_order_acquire);
  }

  bool IsLoaded() const {
    std::lock_guard<std::mutex> lock(mu_);
    return loaded_;
  }

  std::string GetBackendInfo() const {
    std::lock_guard<std::mutex> lock(mu_);
    return GetBackendInfoUnlocked();
  }

  const QwenBpeTokenizer& Tokenizer() const { return tokenizer_; }

  // =========================================================================
  // 1. Stage-1 Single-Pass Full-Sentence Surprisal Audit (`nativeNpuAuditSpans`)
  // =========================================================================
  // Returns `true` on success with `out_suspicions` of length `span_starts.size()`,
  // or `false` on cancellation / error (preserving committed warm KV prefix!).
  bool AuditSpans(const std::string& full_prompt,
                  const std::vector<int32_t>& span_starts,
                  const std::vector<int32_t>& span_ends,
                  int64_t expected_gen,
                  std::vector<double>& out_suspicions) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_start = std::chrono::steady_clock::now();
    out_suspicions.clear();
    if (!loaded_ || IsCancelled(expected_gen)) return false;

    const size_t n_spans = span_starts.size();
    if (n_spans == 0 || span_ends.size() != n_spans) {
      out_suspicions.clear();
      return true;
    }

    std::vector<int32_t> tokens = tokenizer_.Encode(full_prompt);
    if (tokens.size() <= 1) {
      out_suspicions.assign(n_spans, 0.0);
      return true;
    }

    // Map each token to its exact UTF-8 byte span inside `full_prompt`.
    std::vector<int32_t> tok_start(tokens.size(), 0);
    std::vector<int32_t> tok_end(tokens.size(), 0);
    int32_t byte_cursor = 0;
    for (size_t t = 0; t < tokens.size(); ++t) {
      const int32_t plen = static_cast<int32_t>(tokenizer_.TokenBytes(tokens[t]).size());
      tok_start[t] = byte_cursor;
      byte_cursor += plen;
      tok_end[t] = byte_cursor;
    }
    if (byte_cursor != static_cast<int32_t>(full_prompt.size())) {
      VI_NPU_LOGW("Audit byte alignment mismatch: pieces=%d prompt=%zu", byte_cursor, full_prompt.size());
      return false;
    }

    // Context overflow guard: keep trailing window fitting safely within cache_length_.
    const size_t max_tokens = MaxSafePromptTokens();
    if (tokens.size() > max_tokens) {
      const size_t drop = tokens.size() - max_tokens;
      tokens.erase(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(drop));
      tok_start.erase(tok_start.begin(), tok_start.begin() + static_cast<std::ptrdiff_t>(drop));
      tok_end.erase(tok_end.begin(), tok_end.begin() + static_cast<std::ptrdiff_t>(drop));
    }

    int32_t min_span_byte = std::numeric_limits<int32_t>::max();
    for (size_t q = 0; q < n_spans; ++q) {
      if (span_starts[q] >= 0 && span_ends[q] > span_starts[q]) {
        min_span_byte = std::min(min_span_byte, span_starts[q]);
      }
    }
    if (min_span_byte == std::numeric_limits<int32_t>::max()) {
      out_suspicions.assign(n_spans, 0.0);
      return true;
    }

    // Earliest token overlapping any span (clamped >= 1 so token t - 1 predicts it).
    size_t first_audit_tok = tokens.size();
    for (size_t t = 1; t < tokens.size(); ++t) {
      if (tok_end[t] > min_span_byte) {
        first_audit_tok = t;
        break;
      }
    }
    if (first_audit_tok >= tokens.size()) {
      out_suspicions.assign(n_spans, 0.0);
      return true;
    }

    ActiveGenGuard gen_guard(this, expected_gen);
    prof_ = {};

    // Reuse cached KV prefix up to `first_audit_tok - 1` so we still obtain logits at `first_audit_tok - 1`.
    const size_t max_reusable = first_audit_tok - 1;
    const size_t shared = CommonPrefixLen(cached_tokens_, tokens, max_reusable);
    cached_tokens_.resize(shared);
    base_logprobs_.clear();

    std::vector<double> surprisal(tokens.size(), 0.0);
    size_t offset = shared;

    // Evaluate [offset .. tokens.size() - 1] using prefill (when prefill outputs full logits)
    // or decode stepping, updating `cached_tokens_` incrementally so cancellation preserves warm KV!
    while (offset < tokens.size()) {
      if (IsCancelled(expected_gen)) return false;
      const size_t remaining = tokens.size() - offset;
      const int prefill_sig = ChoosePrefillSigForFullLogits(remaining);

      if (prefill_sig >= 0) {
        const auto& sig = main_sigs_[prefill_sig];
        const size_t chunk = std::min(remaining, static_cast<size_t>(sig.seq_len));
        if (!RunPrefillAndCommit(prefill_sig, tokens.data() + offset, chunk, offset, expected_gen)) {
          return false;
        }
        // Read logits for every position in this chunk predicting next token.
        if (!ReadOutputLogits(sig, chunk, logits_scratch_)) return false;
        const auto t_lse = std::chrono::steady_clock::now();
        for (size_t k = 0; k < chunk; ++k) {
          const size_t next_idx = offset + k + 1;
          if (next_idx >= first_audit_tok && next_idx < tokens.size()) {
            const float* row = logits_scratch_.data() + k * static_cast<size_t>(vocab_size_);
            const double lp = LogSoftmaxAt(row, vocab_size_, tokens[next_idx]);
            const double raw_nll = std::max(0.0, -lp);
            surprisal[next_idx] = NormalizeTokenSurprisal(raw_nll, tokens[next_idx]);
          }
        }
        // Cache base_logprobs from the very last token of the full prompt!
        if (offset + chunk == tokens.size()) {
          const float* last_row = logits_scratch_.data() + (chunk - 1) * static_cast<size_t>(vocab_size_);
          ComputeLogSoftmax(last_row, vocab_size_, base_logprobs_);
        }
        prof_.lse_us += ElapsedUs(t_lse);
        offset += chunk;
      } else {
        // Fallback when prefill signature lacks full per-position logits:
        // Use fast prefill (without logits) for the un-audited prefix BEFORE `first_audit_tok - 1`,
        // then step `decode` for the audited suffix tokens.
        if (offset + 1 < first_audit_tok) {
          const size_t skip_len = (first_audit_tok - 1) - offset;
          const int fast_prefill = ChooseAnyPrefillSig(skip_len);
          if (fast_prefill >= 0 && skip_len >= 4) {
            const size_t chunk = std::min(skip_len, static_cast<size_t>(main_sigs_[fast_prefill].seq_len));
            if (!RunPrefillAndCommit(fast_prefill, tokens.data() + offset, chunk, offset, expected_gen)) {
              return false;
            }
            offset += chunk;
            continue;
          }
        }

        // Single-token decode step at `offset`.
        if (!RunDecodeAndCommit(tokens[offset], offset, expected_gen, &logits_scratch_)) {
          return false;
        }
        const auto t_lse = std::chrono::steady_clock::now();
        const size_t next_idx = offset + 1;
        if (next_idx >= first_audit_tok && next_idx < tokens.size()) {
          const double lp = LogSoftmaxAt(logits_scratch_.data(), vocab_size_, tokens[next_idx]);
          const double raw_nll = std::max(0.0, -lp);
          surprisal[next_idx] = NormalizeTokenSurprisal(raw_nll, tokens[next_idx]);
        }
        if (offset + 1 == tokens.size()) {
          ComputeLogSoftmax(logits_scratch_.data(), vocab_size_, base_logprobs_);
        }
        prof_.lse_us += ElapsedUs(t_lse);
        offset += 1;
      }
    }

    out_suspicions.assign(n_spans, 0.0);
    for (size_t q = 0; q < n_spans; ++q) {
      const int32_t sb = span_starts[q];
      const int32_t eb = span_ends[q];
      if (sb < 0 || eb <= sb) {
        out_suspicions[q] = 0.0;
        continue;
      }
      double own_max = 0.0;
      double next_tok_surp = 0.0;
      bool found_next = false;
      for (size_t t = first_audit_tok; t < tokens.size(); ++t) {
        if (tok_end[t] > sb && tok_start[t] < eb) {
          if (surprisal[t] > own_max) own_max = surprisal[t];
        } else if (!found_next && tok_start[t] >= eb) {
          next_tok_surp = surprisal[t];
          found_next = true;
        }
      }
      if (!found_next) {
        next_tok_surp = 4.0;
      }
      out_suspicions[q] = own_max + 0.50 * next_tok_surp;
    }
    VI_NPU_LOGI("AuditSpans(toks=%zu, spans=%zu) -> %lldms [%s]",
                tokens.size(), n_spans, static_cast<long long>(ElapsedMs(t_start)),
                FormatProf(prof_).c_str());
    return true;
  }

  // =========================================================================
  // 2. Direct Conditional Logprob Scoring (`nativeNpuScoreCandidates`)
  // =========================================================================
  bool ScoreCandidates(const std::string& prefix,
                       const std::vector<std::string>& tails,
                       int64_t expected_gen,
                       std::vector<double>& out_scores) {
    const auto t_start = std::chrono::steady_clock::now();
    std::vector<std::string> empty_opts;
    std::vector<double> packed;
    StepProf call_prof{};
    if (!ScoreCandidatesInternal(prefix, "", tails, empty_opts, /*with_span_stats=*/false,
                                 expected_gen, packed, &call_prof)) {
      return false;
    }
    out_scores = std::move(packed);
    VI_NPU_LOGI("ScoreCandidates(n=%zu) -> %lldms [%s]",
                tails.size(), static_cast<long long>(ElapsedMs(t_start)),
                FormatProf(call_prof).c_str());
    return true;
  }

  // =========================================================================
  // 3. Direct Conditional Logprob Scoring + Span Stats (`nativeNpuScoreCandidatesWithSpanStats`)
  //    Output has length `tails.size() + 3`: [score_0..score_{n-1}, bestMeanNll, bestMaxNormNll, alignedBpLcp]
  // =========================================================================
  bool ScoreCandidatesWithSpanStats(const std::string& prefix,
                                    const std::string& beam_prefix,
                                    const std::vector<std::string>& tails,
                                    const std::vector<std::string>& opt_texts,
                                    int64_t expected_gen,
                                    std::vector<double>& out_packed) {
    const auto t_start = std::chrono::steady_clock::now();
    StepProf call_prof{};
    const bool ok = ScoreCandidatesInternal(prefix, beam_prefix, tails, opt_texts, /*with_span_stats=*/true,
                                            expected_gen, out_packed, &call_prof);
    if (ok) {
      VI_NPU_LOGI("ScoreCandidatesWithSpanStats(n=%zu) -> %lldms [%s]",
                  tails.size(), static_cast<long long>(ElapsedMs(t_start)),
                  FormatProf(call_prof).c_str());
    }
    return ok;
  }

  // =========================================================================
  // 4. Phonetic-Constrained Beam Search (`nativeNpuPhoneticBeamSearch`)
  //    0% hallucination: every character strictly drawn from `syllables[step]`.
  //    Uses lightweight per-token KV slices so warmed prefix [0..base_len-1] is
  //    NEVER mutated (even on mid-beam cancellation).
  // =========================================================================
  bool PhoneticBeamSearch(const std::string& beam_prefix,
                          const std::vector<std::vector<std::string>>& syllables,
                          int32_t top_final,
                          int64_t expected_gen,
                          std::vector<std::string>& out_results) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_start = std::chrono::steady_clock::now();
    out_results.clear();
    if (!loaded_ || IsCancelled(expected_gen)) return false;

    const size_t L = syllables.size();
    if (L < 2 || L > 12) return true;

    struct CharCand {
      std::string ch;
      int32_t tid;
    };
    std::vector<std::vector<CharCand>> syl_cands(L);
    for (size_t s = 0; s < L; ++s) {
      std::unordered_set<int32_t> seen;
      for (const auto& ch : syllables[s]) {
        if (ch.empty()) continue;
        auto ids = tokenizer_.Encode(ch);
        if (ids.size() == 1 && seen.insert(ids[0]).second) {
          syl_cands[s].push_back({ch, ids[0]});
        }
      }
      if (syl_cands[s].empty()) {
        VI_NPU_LOGW("Beam early exit: empty single-token candidates at syl=%zu", s);
        return true;
      }
    }

    std::vector<int32_t> left_tokens = tokenizer_.Encode(beam_prefix);
    const size_t max_tokens = MaxSafePromptTokens();
    if (left_tokens.size() > max_tokens) {
      left_tokens.erase(left_tokens.begin(),
                        left_tokens.begin() + static_cast<std::ptrdiff_t>(left_tokens.size() - max_tokens));
    }
    const size_t base_len = left_tokens.size();
    if (base_len == 0 || base_len + L + 2 > static_cast<size_t>(cache_length_)) {
      return true;
    }

    ActiveGenGuard gen_guard(this, expected_gen);
    prof_ = {};

    // Warm prefix KV cache up to `base_len` and obtain `base_logprobs_` at `base_len - 1`.
    if (!EnsureWarmPrefix(left_tokens, expected_gen)) {
      return false;
    }

    static constexpr int32_t kBeamWidths[4] = {10, 6, 4, 3};
    static constexpr int32_t kMaxPerStem = 3;
    static constexpr double kPruneMargin = 7.0;
    static constexpr double kFinalOutputMargin = 6.0;
    const int32_t max_final = std::clamp<int32_t>(top_final, 1, 16);

    struct BeamItem {
      double score = 0.0;
      std::string text;
      int32_t last_tid = -1;
      // Token sequence placed at positions [base_len .. base_len + token_ids.size() - 1].
      std::vector<int32_t> token_ids;
      // KV slices for tokens placed at positions [base_len .. base_len + trail.size() - 1]
      // (used only on non-packed decode fallback).
      std::vector<TokenKvSlice> trail;
    };

    const int max_pf_idx = FindMaxPackedPrefillSig();
    const size_t max_pf_len = (max_pf_idx >= 0) ? static_cast<size_t>(main_sigs_[max_pf_idx].seq_len) : 0;
    const bool use_packed_beam = (max_pf_len >= 4 && max_pf_len >= L);

    // Step 0: O(1) directly from warmed `base_logprobs_` (0 forward passes!).
    std::vector<BeamItem> beams;
    beams.reserve(syl_cands[0].size());
    for (const auto& c : syl_cands[0]) {
      const double sc = (c.tid >= 0 && static_cast<size_t>(c.tid) < base_logprobs_.size())
                            ? static_cast<double>(base_logprobs_[static_cast<size_t>(c.tid)])
                            : -1e9;
      beams.push_back(BeamItem{sc, c.ch, c.tid, {c.tid}, {}});
    }
    std::sort(beams.begin(), beams.end(),
              [](const BeamItem& a, const BeamItem& b) { return a.score > b.score; });
    if (static_cast<int32_t>(beams.size()) > kBeamWidths[0]) {
      beams.resize(static_cast<size_t>(kBeamWidths[0]));
    }
    if (!beams.empty()) {
      const double best0 = beams[0].score;
      size_t keep0 = 1;
      while (keep0 < beams.size() && beams[keep0].score >= best0 - kPruneMargin) ++keep0;
      beams.resize(keep0);
    }

    // Steps 1 .. L - 1: Tree-Attention packed prefill (1 NPU pass per step when fitting `prefill_32`,
    // zero KV scatter/capture!) or single-token decode fallback per surviving beam.
    // Note: prefix slots [0 .. base_len - 1] remain completely untouched in `kv_cache`!
    std::vector<int32_t> slot_tokens;
    std::vector<int32_t> slot_pos;
    std::vector<int32_t> slot_group_start;
    std::vector<size_t> row_indices;
    for (size_t step = 1; step < L; ++step) {
      if (IsCancelled(expected_gen)) return false;

      std::vector<BeamItem> next_cands;
      next_cands.reserve(beams.size() * static_cast<size_t>(kMaxPerStem));

      if (use_packed_beam) {
        const size_t max_beams_per_batch = std::max<size_t>(1, max_pf_len / step);
        for (size_t b_start = 0; b_start < beams.size(); b_start += max_beams_per_batch) {
          if (IsCancelled(expected_gen)) return false;
          const size_t b_end = std::min(beams.size(), b_start + max_beams_per_batch);
          const size_t count = b_end - b_start;
          const size_t total_valid = count * step;

          slot_tokens.resize(total_valid);
          slot_pos.resize(total_valid);
          slot_group_start.resize(total_valid);
          row_indices.resize(count);
          for (size_t bi = 0; bi < count; ++bi) {
            const auto& b = beams[b_start + bi];
            const size_t g_start = bi * step;
            for (size_t k = 0; k < step; ++k) {
              slot_tokens[g_start + k] = b.token_ids[k];
              slot_pos[g_start + k] = static_cast<int32_t>(base_len + k);
              slot_group_start[g_start + k] = static_cast<int32_t>(g_start);
            }
            row_indices[bi] = g_start + step - 1;
          }

          const int pf_idx = ChoosePackedPrefillSig(total_valid);
          if (pf_idx < 0) return false;
          const auto& sig = main_sigs_[pf_idx];
          if (!RunPackedTransientPrefill(sig, slot_tokens.data(), slot_pos.data(),
                                         slot_group_start.data(), total_valid, base_len,
                                         expected_gen)) {
            return false;
          }
          if (!ReadOutputLogitsRows(sig, row_indices, logits_scratch_)) {
            return false;
          }

          for (size_t bi = 0; bi < count; ++bi) {
            const auto& b = beams[b_start + bi];
            const float* row = logits_scratch_.data() + bi * static_cast<size_t>(vocab_size_);
            const auto t_lse = std::chrono::steady_clock::now();
            const double lse = ComputeLogSumExp(row, vocab_size_);
            prof_.lse_us += ElapsedUs(t_lse);

            std::vector<BeamItem> stem_exts;
            stem_exts.reserve(syl_cands[step].size());
            const bool need_toks = (step + 1 < L);
            for (const auto& c : syl_cands[step]) {
              const double lp = (c.tid >= 0 && c.tid < vocab_size_)
                                    ? (static_cast<double>(row[c.tid]) - lse)
                                    : -1e9;
              BeamItem ext;
              ext.score = b.score + lp;
              ext.text = b.text + c.ch;
              ext.last_tid = c.tid;
              if (need_toks) {
                ext.token_ids = b.token_ids;
                ext.token_ids.push_back(c.tid);
              }
              stem_exts.push_back(std::move(ext));
            }
            std::sort(stem_exts.begin(), stem_exts.end(),
                      [](const BeamItem& a, const BeamItem& c) { return a.score > c.score; });
            const size_t take = std::min<size_t>(stem_exts.size(), static_cast<size_t>(kMaxPerStem));
            for (size_t k = 0; k < take; ++k) {
              next_cands.push_back(std::move(stem_exts[k]));
            }
          }
        }
      } else {
        const size_t pos = base_len + step - 1;
        for (auto& b : beams) {
          if (IsCancelled(expected_gen)) return false;

          // Restore this beam's short KV trail into slots [base_len .. pos - 1].
          for (size_t t = 0; t < b.trail.size(); ++t) {
            ScatterSavedTokenSlice(b.trail[t], base_len + t);
          }

          // Run single-token `decode` at `pos` WITHOUT mutating `cached_tokens_`.
          TokenKvSlice new_slice;
          const bool need_slice = (step + 1 < L);
          if (!RunDecodeTransient(b.last_tid, pos, expected_gen, logits_scratch_,
                                  need_slice ? &new_slice : nullptr)) {
            return false;
          }

          const auto t_lse = std::chrono::steady_clock::now();
          const double lse = ComputeLogSumExp(logits_scratch_.data(), vocab_size_);
          prof_.lse_us += ElapsedUs(t_lse);
          std::vector<BeamItem> stem_exts;
          stem_exts.reserve(syl_cands[step].size());
          for (const auto& c : syl_cands[step]) {
            const double lp = (c.tid >= 0 && c.tid < vocab_size_)
                                  ? (static_cast<double>(logits_scratch_[c.tid]) - lse)
                                  : -1e9;
            BeamItem ext;
            ext.score = b.score + lp;
            ext.text = b.text + c.ch;
            ext.last_tid = c.tid;
            if (need_slice) {
              ext.trail = b.trail;
              ext.trail.push_back(new_slice);
            }
            stem_exts.push_back(std::move(ext));
          }
          std::sort(stem_exts.begin(), stem_exts.end(),
                    [](const BeamItem& a, const BeamItem& c) { return a.score > c.score; });
          const size_t take = std::min<size_t>(stem_exts.size(), static_cast<size_t>(kMaxPerStem));
          for (size_t k = 0; k < take; ++k) {
            next_cands.push_back(std::move(stem_exts[k]));
          }
        }
      }

      std::sort(next_cands.begin(), next_cands.end(),
                [](const BeamItem& a, const BeamItem& b) { return a.score > b.score; });

      if (step == L - 1) {
        if (!next_cands.empty()) {
          const double best_final = next_cands[0].score;
          const size_t cap = std::min<size_t>(next_cands.size(), static_cast<size_t>(max_final));
          size_t pruned_n = 1;
          while (pruned_n < cap && next_cands[pruned_n].score >= best_final - kFinalOutputMargin) {
            ++pruned_n;
          }
          out_results.reserve(pruned_n);
          for (size_t i = 0; i < pruned_n; ++i) {
            out_results.push_back(next_cands[i].text);
          }
        }
        VI_NPU_LOGI("PhoneticBeamSearch(L=%zu, out=%zu, packed=%d, top=\"%s\") -> %lldms [%s]",
                    L, out_results.size(), use_packed_beam ? 1 : 0,
                    out_results.empty() ? "" : out_results[0].c_str(),
                    static_cast<long long>(ElapsedMs(t_start)), FormatProf(prof_).c_str());
        return true;
      }

      const int32_t w_cap = kBeamWidths[std::min<size_t>(step, 3)];
      std::vector<BeamItem> kept;
      if (!next_cands.empty()) {
        const double best_sc = next_cands[0].score;
        const size_t lim = std::min<size_t>(next_cands.size(), static_cast<size_t>(w_cap));
        kept.reserve(lim);
        for (size_t j = 0; j < lim; ++j) {
          if (j == 0 || next_cands[j].score >= best_sc - kPruneMargin) {
            kept.push_back(std::move(next_cands[j]));
          }
        }
      }
      beams = std::move(kept);
      if (beams.empty()) break;
    }

    const size_t out_n = std::min<size_t>(beams.size(), static_cast<size_t>(max_final));
    for (size_t i = 0; i < out_n; ++i) {
      out_results.push_back(beams[i].text);
    }
    VI_NPU_LOGI("PhoneticBeamSearch(L=%zu, out=%zu, packed=%d) -> %lldms [%s]",
                L, out_results.size(), use_packed_beam ? 1 : 0,
                static_cast<long long>(ElapsedMs(t_start)), FormatProf(prof_).c_str());
    return true;
  }

 private:
  struct ModelSlot {
    std::string path;
    litert::LiteRtModel model = nullptr;
    litert::LiteRtCompiledModel compiled = nullptr;
    bool non_cpu_full = false;
    bool full_accel = false;
    int64_t load_ms = 0;
  };

  struct StepProf {
    int32_t n_prefill = 0;
    int32_t n_decode = 0;
    int32_t n_packed = 0;
    int64_t emb_us = 0;
    int64_t mask_us = 0;
    int64_t run_pf_us = 0;
    int64_t run_dec_us = 0;
    int64_t read_logits_us = 0;
    int64_t scatter_us = 0;
    int64_t lse_us = 0;
  };

  static int64_t ElapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
  }

  static int64_t ElapsedUs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now() - start)
        .count();
  }

  static std::string FormatProf(const StepProf& p) {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "pf=%d dec=%d pack=%d runPf=%.1f runDec=%.1f emb=%.1f mask=%.1f logits=%.1f scatter=%.1f lse=%.1f",
                  p.n_prefill, p.n_decode, p.n_packed,
                  p.run_pf_us / 1000.0, p.run_dec_us / 1000.0,
                  p.emb_us / 1000.0, p.mask_us / 1000.0,
                  p.read_logits_us / 1000.0, p.scatter_us / 1000.0,
                  p.lse_us / 1000.0);
    return std::string(buf);
  }

  static const char* ElemTypeName(litert::LiteRtElementType t) {
    switch (t) {
      case litert::kLiteRtElementTypeFloat32: return "fp32";
      case litert::kLiteRtElementTypeFloat16: return "fp16";
      case litert::kLiteRtElementTypeBFloat16: return "bf16";
      case litert::kLiteRtElementTypeInt8: return "i8";
      case litert::kLiteRtElementTypeUInt8: return "u8";
      case litert::kLiteRtElementTypeInt16: return "i16";
      case litert::kLiteRtElementTypeInt32: return "i32";
      default: return "other";
    }
  }

  std::string BufTypeName(litert::LiteRtTensorBuffer buf) const {
    if (!buf || !api_.GetTensorBufferType) return "?";
    litert::LiteRtTensorBufferType bt = litert::kLiteRtTensorBufferTypeUnknown;
    if (api_.GetTensorBufferType(buf, &bt) != litert::kLiteRtStatusOk) return "err";
    switch (static_cast<int>(bt)) {
      case 0: return "unknown";
      case 1: return "host";
      case 2: return "ahwb";
      default: return "bt(" + std::to_string(static_cast<int>(bt)) + ")";
    }
  }

  void LogTensorDiagnostics() const {
    if (!kv_meta_.empty() && !kv_cache_k_bufs_.empty() && !kv_cache_v_bufs_.empty()) {
      const auto& m = kv_meta_[0];
      const auto& dec = main_sigs_[decode_sig_index_];
      const size_t k_bytes = dec.inputs[dec.input_kv_k_idx[0]].byte_size;
      const size_t v_bytes = dec.inputs[dec.input_kv_v_idx[0]].byte_size;
      const double total_mb = static_cast<double>(num_layers_) * (k_bytes + v_bytes) / (1024.0 * 1024.0);
      VI_NPU_LOGI("Diag KV: H=%d D=%d S=%d k=%s(ts=%d,%s) v=%s(ts=%d,%s) total=%.1fMB",
                  m.num_heads, m.head_dim, m.cache_len,
                  ElemTypeName(m.k_dtype), m.k_ts_idx, BufTypeName(kv_cache_k_bufs_[0]).c_str(),
                  ElemTypeName(m.v_dtype), m.v_ts_idx, BufTypeName(kv_cache_v_bufs_[0]).c_str(),
                  total_mb);
    }
    auto log_sig = [&](const SignatureInfo& s) {
      const std::string emb_bt = (s.input_embeddings_idx >= 0) ? BufTypeName(s.input_buffers[s.input_embeddings_idx]) : "-";
      const std::string mask_bt = (s.input_mask_idx >= 0) ? BufTypeName(s.input_buffers[s.input_mask_idx]) : "-";
      const std::string log_bt = (s.output_logits_idx >= 0) ? BufTypeName(s.output_buffers[s.output_logits_idx]) : "-";
      const char* log_dt = (s.output_logits_idx >= 0) ? ElemTypeName(s.outputs[s.output_logits_idx].type.element_type) : "-";
      const double log_mb = (s.output_logits_idx >= 0) ? (s.outputs[s.output_logits_idx].byte_size / (1024.0 * 1024.0)) : 0.0;
      const std::string kv_out_bt = (!s.output_kv_k_idx.empty() && s.output_kv_k_idx[0] >= 0)
                                        ? BufTypeName(s.output_buffers[s.output_kv_k_idx[0]])
                                        : "-";
      VI_NPU_LOGI("Diag sig=%s L=%d emb=%s mask=%s logits=%s(%.1fMB,%s) kvOut=%s",
                  s.key.c_str(), s.seq_len, emb_bt.c_str(), mask_bt.c_str(),
                  log_dt, log_mb, log_bt.c_str(), kv_out_bt.c_str());
    };
    if (decode_sig_index_ >= 0) log_sig(main_sigs_[decode_sig_index_]);
    for (int idx : prefill_sig_indices_) log_sig(main_sigs_[idx]);
    std::ostringstream emb_ss;
    for (const auto& kv : emb_prefill_sigs_) {
      if (emb_ss.tellp() > 0) emb_ss << ",";
      emb_ss << kv.first;
    }
    VI_NPU_LOGI("Diag emb: decode=%d prefillLens=[%s]", emb_decode_sig_, emb_ss.str().c_str());
  }

  struct ActiveGenGuard {
    LiteRtSystemOneEngine* self;
    ActiveGenGuard(LiteRtSystemOneEngine* s, int64_t expected_gen) : self(s) {
      self->active_expected_gen_.store(expected_gen, std::memory_order_release);
      self->in_flight_.store(true, std::memory_order_release);
    }
    ~ActiveGenGuard() {
      self->in_flight_.store(false, std::memory_order_release);
    }
  };

  static bool CheckCancelledTrampoline(void* user_data) {
    auto* self = static_cast<LiteRtSystemOneEngine*>(user_data);
    if (!self || !self->in_flight_.load(std::memory_order_acquire)) return false;
    return self->cancel_gen_.load(std::memory_order_acquire) !=
           self->active_expected_gen_.load(std::memory_order_acquire);
  }

  bool IsCancelled(int64_t expected_gen) const {
    return cancel_gen_.load(std::memory_order_acquire) != expected_gen;
  }

  static void SetErr(std::string* out, const std::string& msg) {
    if (out) *out = msg;
    VI_NPU_LOGE("%s", msg.c_str());
  }

  size_t MaxSafePromptTokens() const {
    const int32_t reserved = std::min<int32_t>(128, cache_length_ / 4);
    return static_cast<size_t>(std::max<int32_t>(32, cache_length_ - reserved));
  }

  void AttachTomlOpaqueOption(litert::LiteRtOptions opts,
                              const char* identifier,
                              const std::string& toml_body) {
    if (!api_.CreateOpaqueOptions || !api_.AddOpaqueOptions || !opts || !identifier || toml_body.empty()) {
      return;
    }
    char* copy = static_cast<char*>(std::malloc(toml_body.size() + 1));
    if (!copy) return;
    std::memcpy(copy, toml_body.data(), toml_body.size() + 1);
    litert::LiteRtOpaqueOptions opaque = nullptr;
    auto st = api_.CreateOpaqueOptions(identifier, copy, &std::free, &opaque);
    if (st != litert::kLiteRtStatusOk || !opaque) {
      std::free(copy);
      VI_NPU_LOGW("LiteRtCreateOpaqueOptions(%s) failed: %s", identifier, api_.StatusString(st).c_str());
      return;
    }
    st = api_.AddOpaqueOptions(opts, opaque);
    if (st != litert::kLiteRtStatusOk) {
      if (api_.DestroyOpaqueOptions) api_.DestroyOpaqueOptions(opaque);
      VI_NPU_LOGW("LiteRtAddOpaqueOptions(%s) failed: %s", identifier, api_.StatusString(st).c_str());
    }
  }

  std::string GetBackendInfoUnlocked() const {
    std::ostringstream oss;
    oss << "LiteRT-CompiledModel("
        << "split=" << (is_split_model_ ? 1 : 0);
    if (decode_sig_index_ >= 0 && static_cast<size_t>(decode_sig_index_) < main_sigs_.size()) {
      const auto& d = main_sigs_[decode_sig_index_];
      oss << ", decode(nonCpuFull=" << (d.is_non_cpu_fully_accel ? 1 : 0)
          << ",fullAccel=" << (d.is_fully_accel ? 1 : 0)
          << ",loadMs=" << d.owner_load_ms << ")";
    }
    oss << ", prefill=[";
    for (size_t i = 0; i < prefill_sig_indices_.size(); ++i) {
      if (i) oss << ",";
      const auto& s = main_sigs_[prefill_sig_indices_[i]];
      oss << s.key << "(L=" << s.seq_len
          << ",logits=" << (s.has_logits ? s.logits_seq_len : 0)
          << ",nonCpuFull=" << (s.is_non_cpu_fully_accel ? 1 : 0)
          << ",fullAccel=" << (s.is_fully_accel ? 1 : 0)
          << ",loadMs=" << s.owner_load_ms << ")";
    }
    oss << "], totalLoadMs=" << total_load_ms_
        << ", layers=" << num_layers_
        << ", cacheLen=" << cache_length_
        << ", vocab=" << vocab_size_
        << ", extEmb=" << (emb_compiled_ ? 1 : 0)
        << ")";
    return oss.str();
  }

  bool ResolveBundleFiles(const std::string& model_path, std::string* err_out) {
    main_model_paths_.clear();
    is_split_model_ = false;
    embedder_model_path_.clear();
    aux_model_path_.clear();
    tokenizer_path_.clear();
    config_path_.clear();

    fs::path p(model_path);
    if (!fs::exists(p)) {
      SetErr(err_out, "Model path does not exist: " + model_path);
      return false;
    }

    fs::path dir;
    if (fs::is_directory(p)) {
      dir = p;
      // Priority 1: Split single-signature models for Google Tensor G6 (prefer pre-compiled AOT `_aot_g6`).
      const fs::path split_decode_aot = dir / "model_decode_aot_g6.tflite";
      const fs::path split_decode_jit = dir / "model_decode.tflite";
      const fs::path split_decode = fs::exists(split_decode_aot) ? split_decode_aot : split_decode_jit;
      if (fs::exists(split_decode)) {
        std::vector<fs::path> split_prefills_aot;
        std::vector<fs::path> split_prefills_jit;
        for (const auto& entry : fs::directory_iterator(dir)) {
          if (!entry.is_regular_file()) continue;
          const auto fname = entry.path().filename().string();
          if (fname.rfind("model_prefill_", 0) == 0 && entry.path().extension() == ".tflite") {
            if (fname.size() > 14 && fname.compare(fname.size() - 14, 14, "_aot_g6.tflite") == 0) {
              split_prefills_aot.push_back(entry.path());
            } else {
              split_prefills_jit.push_back(entry.path());
            }
          }
        }
        auto& chosen_prefills = !split_prefills_aot.empty() ? split_prefills_aot : split_prefills_jit;
        std::sort(chosen_prefills.begin(), chosen_prefills.end());
        for (const auto& pf : chosen_prefills) {
          main_model_paths_.push_back(pf.string());
        }
        main_model_paths_.push_back(split_decode.string());
        is_split_model_ = true;
      }

      // Priority 2: Backward-compatible monolithic `.tflite` bundle.
      if (main_model_paths_.empty()) {
        const char* main_candidates[] = {
            "model_quantized_aot_compiled.tflite",
            "model_aot_compiled.tflite",
            "model_quantized.tflite",
            "model.tflite",
        };
        for (const char* name : main_candidates) {
          if (fs::exists(dir / name)) {
            main_model_paths_.push_back((dir / name).string());
            break;
          }
        }
      }
      if (main_model_paths_.empty()) {
        // Fallback: pick largest .tflite that is not embedder/auxiliary.
        uintmax_t best_sz = 0;
        std::string best_path;
        for (const auto& entry : fs::directory_iterator(dir)) {
          if (!entry.is_regular_file()) continue;
          const auto ext = entry.path().extension().string();
          const auto fname = entry.path().filename().string();
          if (ext != ".tflite") continue;
          if (fname.find("embedder") != std::string::npos || fname.find("aux") != std::string::npos) continue;
          if (entry.file_size() > best_sz) {
            best_sz = entry.file_size();
            best_path = entry.path().string();
          }
        }
        if (!best_path.empty()) {
          main_model_paths_.push_back(std::move(best_path));
        }
      }
    } else {
      main_model_paths_.push_back(p.string());
      dir = p.parent_path();
    }

    if (main_model_paths_.empty()) {
      SetErr(err_out, "No main .tflite model found at: " + model_path);
      return false;
    }

    for (const char* name : {"embedder_quantized.tflite", "embedder.tflite"}) {
      if (fs::exists(dir / name)) {
        embedder_model_path_ = (dir / name).string();
        break;
      }
    }
    for (const char* name : {"auxiliary.tflite", "aux.tflite"}) {
      if (fs::exists(dir / name)) {
        aux_model_path_ = (dir / name).string();
        break;
      }
    }
    for (const fs::path& cand : {dir / "tokenizer.json", dir.parent_path() / "tokenizer.json"}) {
      if (fs::exists(cand)) {
        tokenizer_path_ = cand.string();
        break;
      }
    }
    if (fs::exists(dir / "config.json")) {
      config_path_ = (dir / "config.json").string();
    }

    if (tokenizer_path_.empty()) {
      SetErr(err_out, "tokenizer.json not found near: " + main_model_paths_.front());
      return false;
    }
    return true;
  }

  bool LoadSubModel(const std::string& path,
                    litert::LiteRtHwAcceleratorSet accels,
                    litert::LiteRtModel& out_model,
                    litert::LiteRtCompiledModel& out_compiled,
                    std::vector<SignatureInfo>& out_sigs,
                    std::string* err_out) {
    if (out_compiled) {
      api_.DestroyCompiledModel(out_compiled);
      out_compiled = nullptr;
    }
    if (out_model) {
      api_.DestroyModel(out_model);
      out_model = nullptr;
    }
    out_sigs.clear();

    auto st = api_.CreateModelFromFile(env_, path.c_str(), &out_model);
    if (st != litert::kLiteRtStatusOk || !out_model) {
      if (err_out) *err_out = "LiteRtCreateModelFromFile(" + path + ") failed: " + api_.StatusString(st);
      return false;
    }

    litert::LiteRtOptions opts = nullptr;
    st = api_.CreateOptions(&opts);
    if (st != litert::kLiteRtStatusOk || !opts) {
      api_.DestroyModel(out_model);
      out_model = nullptr;
      if (err_out) *err_out = "LiteRtCreateOptions failed: " + api_.StatusString(st);
      return false;
    }
    api_.SetOptionsHardwareAccelerators(opts, accels);

    // Pass vendor-specific TOML opaque options (verified against LiteRT v2.4.1 & Tensor_G6 SDK):
    //   - "google_tensor":
    //       performance_mode = 5 (Burst; applied via edgetpu_performance_mode annotation at runtime)
    //       sharding_intensity = 2 (Extensive; matches AOT compile for decode, 1=moderate for prefill)
    //       float_truncation_type = 2 (Bfloat16)
    //     Avoid enable_large_model_support=true on Qwen3-0.6B (triggers INTERNAL abort in compiler_worker).
    //     Note: inference_power_state lives in internal google_tensor_privileged_options (not public API).
    //   - "cpu_options": num_threads = 4 so XNNPACK CPU fallback / embedder runs multi-threaded.
    if ((accels & litert::kLiteRtHwAcceleratorNpu) != 0) {
      AttachTomlOpaqueOption(
          opts,
          "google_tensor",
          "performance_mode = 5\nsharding_intensity = 2\nfloat_truncation_type = 2\nenable_four_bit_compilation = true\n");
    }
    if ((accels & litert::kLiteRtHwAcceleratorCpu) != 0) {
      AttachTomlOpaqueOption(opts, "cpu_options", "num_threads = 4\n");
    }

    st = api_.CreateCompiledModel(env_, out_model, opts, &out_compiled);
    api_.DestroyOptions(opts);
    if (st != litert::kLiteRtStatusOk || !out_compiled) {
      api_.DestroyModel(out_model);
      out_model = nullptr;
      if (err_out) *err_out = "LiteRtCreateCompiledModel(" + path + ") failed: " + api_.StatusString(st);
      return false;
    }

    // Enumerate all signatures and tensor metadata.
    litert::LiteRtParamIndex num_sigs = 0;
    st = api_.GetNumModelSignatures(out_model, &num_sigs);
    if (st != litert::kLiteRtStatusOk || num_sigs == 0) {
      if (err_out) *err_out = "No signatures in model: " + path;
      return false;
    }

    out_sigs.clear();
    out_sigs.resize(num_sigs);
    for (litert::LiteRtParamIndex s = 0; s < num_sigs; ++s) {
      litert::LiteRtSignature sig_h = nullptr;
      if (api_.GetModelSignature(out_model, s, &sig_h) != litert::kLiteRtStatusOk) continue;
      const char* key = "";
      api_.GetSignatureKey(sig_h, &key);
      auto& info = out_sigs[s];
      info.key = key ? key : "";
      info.sig_index = s;

      litert::LiteRtParamIndex n_in = 0;
      api_.GetNumSignatureInputs(sig_h, &n_in);
      info.inputs.resize(n_in);
      for (litert::LiteRtParamIndex i = 0; i < n_in; ++i) {
        const char* tname = "";
        litert::LiteRtTensor t = nullptr;
        api_.GetSignatureInputName(sig_h, i, &tname);
        api_.GetSignatureInputTensorByIndex(sig_h, i, &t);
        TensorSpec spec;
        spec.name = tname ? tname : "";
        spec.index = i;
        if (t) {
          api_.GetRankedTensorType(t, &spec.type);
          spec.num_elements = litert::LayoutNumElements(spec.type.layout);
          spec.byte_size = spec.num_elements * litert::ElementByteSize(spec.type.element_type);
        }
        info.input_by_name[spec.name] = i;
        info.inputs[i] = std::move(spec);
      }

      litert::LiteRtParamIndex n_out = 0;
      api_.GetNumSignatureOutputs(sig_h, &n_out);
      info.outputs.resize(n_out);
      for (litert::LiteRtParamIndex o = 0; o < n_out; ++o) {
        const char* tname = "";
        litert::LiteRtTensor t = nullptr;
        api_.GetSignatureOutputName(sig_h, o, &tname);
        api_.GetSignatureOutputTensorByIndex(sig_h, o, &t);
        TensorSpec spec;
        spec.name = tname ? tname : "";
        spec.index = o;
        if (t) {
          api_.GetRankedTensorType(t, &spec.type);
          spec.num_elements = litert::LayoutNumElements(spec.type.layout);
          spec.byte_size = spec.num_elements * litert::ElementByteSize(spec.type.element_type);
        }
        info.output_by_name[spec.name] = o;
        info.outputs[o] = std::move(spec);
      }
    }
    return true;
  }

  static bool ParseTrailingLayerIndex(const std::string& name, const std::string& prefix, int32_t& out_idx) {
    if (name.rfind(prefix, 0) != 0) return false;
    const std::string tail = name.substr(prefix.size());
    if (tail.empty()) return false;
    for (char c : tail) {
      if (c < '0' || c > '9') return false;
    }
    out_idx = std::stoi(tail);
    return true;
  }

  litert::LiteRtTensorBuffer AllocManagedBuffer(litert::LiteRtCompiledModel cm,
                                                litert::LiteRtParamIndex sig_idx,
                                                const TensorSpec& spec,
                                                bool is_input,
                                                std::string* err_out) {
    litert::LiteRtTensorBufferRequirements req = nullptr;
    auto st = is_input
                  ? api_.GetCompiledModelInputBufferRequirements(cm, sig_idx, spec.index, &req)
                  : api_.GetCompiledModelOutputBufferRequirements(cm, sig_idx, spec.index, &req);
    litert::LiteRtTensorBuffer buf = nullptr;
    if (st == litert::kLiteRtStatusOk && req != nullptr) {
      st = api_.CreateManagedTensorBufferFromRequirements(env_, &spec.type, req, &buf);
      if (st == litert::kLiteRtStatusOk && buf != nullptr) {
        return buf;
      }
    }
    // Fallback to host-memory managed tensor buffer.
    st = api_.CreateManagedTensorBuffer(
        env_, litert::kLiteRtTensorBufferTypeHostMemory, &spec.type, spec.byte_size, &buf);
    if (st != litert::kLiteRtStatusOk || !buf) {
      if (err_out) {
        *err_out = "Failed allocating TensorBuffer for " + spec.name + ": " + api_.StatusString(st);
      }
      return nullptr;
    }
    return buf;
  }

  bool AnalyzeAndBindMainModel(std::string* err_out) {
    decode_sig_index_ = -1;
    prefill_sig_indices_.clear();
    num_layers_ = 0;

    // First pass: discover decode/prefill signatures and layer count.
    for (size_t s = 0; s < main_sigs_.size(); ++s) {
      auto& sig = main_sigs_[s];
      int32_t max_layer = -1;
      for (const auto& inp : sig.inputs) {
        int32_t layer_idx = -1;
        if (ParseTrailingLayerIndex(inp.name, "kv_cache_k_", layer_idx)) {
          max_layer = std::max(max_layer, layer_idx);
        }
      }
      if (max_layer + 1 > num_layers_) num_layers_ = max_layer + 1;

      if (sig.key == "decode" || sig.key.rfind("decode_", 0) == 0) {
        if (decode_sig_index_ < 0 || sig.key == "decode") {
          decode_sig_index_ = static_cast<int>(s);
        }
      } else if (sig.key.rfind("prefill", 0) == 0) {
        prefill_sig_indices_.push_back(static_cast<int>(s));
      }
    }

    if (decode_sig_index_ < 0) {
      SetErr(err_out, "Main model missing `decode` signature");
      return false;
    }
    if (num_layers_ <= 0) {
      SetErr(err_out, "Main model missing `kv_cache_k_*` tensors");
      return false;
    }

    // Analyze each signature's tensor slots.
    for (auto& sig : main_sigs_) {
      sig.input_kv_k_idx.assign(static_cast<size_t>(num_layers_), -1);
      sig.input_kv_v_idx.assign(static_cast<size_t>(num_layers_), -1);
      sig.output_kv_k_idx.assign(static_cast<size_t>(num_layers_), -1);
      sig.output_kv_v_idx.assign(static_cast<size_t>(num_layers_), -1);

      for (size_t i = 0; i < sig.inputs.size(); ++i) {
        const auto& inp = sig.inputs[i];
        int32_t layer = -1;
        if (ParseTrailingLayerIndex(inp.name, "kv_cache_k_", layer) && layer < num_layers_) {
          sig.input_kv_k_idx[layer] = static_cast<int>(i);
        } else if (ParseTrailingLayerIndex(inp.name, "kv_cache_v_", layer) && layer < num_layers_) {
          sig.input_kv_v_idx[layer] = static_cast<int>(i);
        } else if (inp.name == "embeddings" || inp.name == "inputs_embeds") {
          sig.input_embeddings_idx = static_cast<int>(i);
          if (inp.type.layout.rank >= 3) {
            sig.seq_len = inp.type.layout.dimensions[1];
            hidden_size_ = inp.type.layout.dimensions[2];
          }
        } else if (inp.name == "tokens" || inp.name == "token_ids") {
          sig.input_tokens_idx = static_cast<int>(i);
          if (inp.type.layout.rank >= 2) {
            sig.seq_len = inp.type.layout.dimensions[1];
          }
        } else if (inp.name == "input_pos") {
          sig.input_pos_idx = static_cast<int>(i);
        } else if (inp.name == "pos_emb_cos") {
          sig.input_cos_idx = static_cast<int>(i);
          if (inp.type.layout.rank >= 4) {
            head_dim_ = inp.type.layout.dimensions[3];
          }
        } else if (inp.name == "pos_emb_sin") {
          sig.input_sin_idx = static_cast<int>(i);
        } else if (inp.name == "mask_global" || inp.name == "mask") {
          sig.input_mask_idx = static_cast<int>(i);
        }
      }

      for (size_t o = 0; o < sig.outputs.size(); ++o) {
        const auto& out = sig.outputs[o];
        int32_t layer = -1;
        if (ParseTrailingLayerIndex(out.name, "kv_slice_k_", layer) && layer < num_layers_) {
          sig.output_kv_k_idx[layer] = static_cast<int>(o);
        } else if (ParseTrailingLayerIndex(out.name, "kv_slice_v_", layer) && layer < num_layers_) {
          sig.output_kv_v_idx[layer] = static_cast<int>(o);
        } else if (ParseTrailingLayerIndex(out.name, "kv_cache_k_", layer) && layer < num_layers_) {
          sig.output_kv_k_idx[layer] = static_cast<int>(o);
        } else if (ParseTrailingLayerIndex(out.name, "kv_cache_v_", layer) && layer < num_layers_) {
          sig.output_kv_v_idx[layer] = static_cast<int>(o);
        } else if (out.name == "logits") {
          sig.output_logits_idx = static_cast<int>(o);
          sig.has_logits = true;
          if (out.type.layout.rank == 3) {
            sig.logits_seq_len = out.type.layout.dimensions[1];
            sig.vocab_size = out.type.layout.dimensions[2];
          } else if (out.type.layout.rank == 2) {
            sig.logits_seq_len = out.type.layout.dimensions[0];
            sig.vocab_size = out.type.layout.dimensions[1];
          }
        }
      }
    }

    const auto& dec = main_sigs_[decode_sig_index_];
    if (!dec.has_logits || dec.vocab_size <= 0) {
      SetErr(err_out, "`decode` signature missing `logits` output");
      return false;
    }
    vocab_size_ = dec.vocab_size;

    // Sort prefill signatures ascending by seq_len.
    std::sort(prefill_sig_indices_.begin(), prefill_sig_indices_.end(),
              [this](int a, int b) { return main_sigs_[a].seq_len < main_sigs_[b].seq_len; });

    // Infer KV layout (`k_ts_idx`, `v_ts_idx`, `cache_length_`, `num_heads`, `head_dim`) from `decode`.
    kv_meta_.resize(static_cast<size_t>(num_layers_));
    for (int32_t l = 0; l < num_layers_; ++l) {
      const int ik = dec.input_kv_k_idx[l];
      const int iv = dec.input_kv_v_idx[l];
      const int ok = dec.output_kv_k_idx[l];
      const int ov = dec.output_kv_v_idx[l];
      if (ik < 0 || iv < 0 || ok < 0 || ov < 0) {
        SetErr(err_out, "Incomplete KV cache tensors at layer " + std::to_string(l));
        return false;
      }
      const auto& tk_in = dec.inputs[ik].type;
      const auto& tv_in = dec.inputs[iv].type;
      const auto& tk_out = dec.outputs[ok].type;
      const auto& tv_out = dec.outputs[ov].type;

      KvLayerMeta meta;
      meta.k_dtype = tk_in.element_type;
      meta.v_dtype = tv_in.element_type;
      meta.k_elem_bytes = litert::ElementByteSize(meta.k_dtype);
      meta.v_elem_bytes = litert::ElementByteSize(meta.v_dtype);
      meta.num_heads = tk_in.layout.dimensions[1];

      // Determine whether dim 2 or dim 3 is the time-step axis by comparing cache vs decode slice (T=1).
      if (tk_out.layout.dimensions[2] == 1 && tk_in.layout.dimensions[2] > 1) {
        meta.k_ts_idx = 2;
        meta.cache_len = tk_in.layout.dimensions[2];
        meta.head_dim = tk_in.layout.dimensions[3];
      } else {
        meta.k_ts_idx = 3;
        meta.cache_len = tk_in.layout.dimensions[3];
        meta.head_dim = tk_in.layout.dimensions[2];
      }

      if (tv_out.layout.dimensions[2] == 1 && tv_in.layout.dimensions[2] > 1) {
        meta.v_ts_idx = 2;
      } else {
        meta.v_ts_idx = 3;
      }

      kv_meta_[l] = meta;
      if (l == 0) {
        cache_length_ = meta.cache_len;
        if (head_dim_ <= 0) head_dim_ = meta.head_dim;
      }
    }

    // Allocate shared KV cache TensorBuffers ONCE (owned by engine, bound to ALL signatures!).
    // Prefer an NPU-accelerated CompiledModel's buffer requirements so AHWB/DMA-BUF alignment
    // satisfies zero-copy cross-CompiledModel sharing on Tensor G6.
    int kv_owner_sig_idx = decode_sig_index_;
    if (!main_sigs_[kv_owner_sig_idx].is_non_cpu_fully_accel) {
      for (int pf_idx : prefill_sig_indices_) {
        if (main_sigs_[pf_idx].is_non_cpu_fully_accel) {
          kv_owner_sig_idx = pf_idx;
          break;
        }
      }
    }
    const auto& kv_owner = main_sigs_[kv_owner_sig_idx];
    kv_cache_k_bufs_.assign(static_cast<size_t>(num_layers_), nullptr);
    kv_cache_v_bufs_.assign(static_cast<size_t>(num_layers_), nullptr);
    for (int32_t l = 0; l < num_layers_; ++l) {
      kv_cache_k_bufs_[l] = AllocManagedBuffer(
          kv_owner.owner_compiled, kv_owner.sig_index, kv_owner.inputs[kv_owner.input_kv_k_idx[l]], true, err_out);
      kv_cache_v_bufs_[l] = AllocManagedBuffer(
          kv_owner.owner_compiled, kv_owner.sig_index, kv_owner.inputs[kv_owner.input_kv_v_idx[l]], true, err_out);
      if (!kv_cache_k_bufs_[l] || !kv_cache_v_bufs_[l]) return false;
      ZeroTensorBuffer(kv_cache_k_bufs_[l], kv_owner.inputs[kv_owner.input_kv_k_idx[l]].byte_size);
      ZeroTensorBuffer(kv_cache_v_bufs_[l], kv_owner.inputs[kv_owner.input_kv_v_idx[l]].byte_size);
    }

    // Allocate per-signature non-KV input/output buffers and bind shared KV buffers.
    for (size_t s = 0; s < main_sigs_.size(); ++s) {
      auto& sig = main_sigs_[s];
      // Only allocate buffers for decode and prefill signatures we actually execute.
      const bool is_active = (static_cast<int>(s) == decode_sig_index_) ||
                             (std::find(prefill_sig_indices_.begin(), prefill_sig_indices_.end(),
                                        static_cast<int>(s)) != prefill_sig_indices_.end());
      if (!is_active) continue;

      sig.input_buffers.assign(sig.inputs.size(), nullptr);
      sig.owns_input_buffer.assign(sig.inputs.size(), true);
      for (size_t i = 0; i < sig.inputs.size(); ++i) {
        int32_t layer = -1;
        if (ParseTrailingLayerIndex(sig.inputs[i].name, "kv_cache_k_", layer) && layer < num_layers_) {
          sig.input_buffers[i] = kv_cache_k_bufs_[layer];
          sig.owns_input_buffer[i] = false;
        } else if (ParseTrailingLayerIndex(sig.inputs[i].name, "kv_cache_v_", layer) && layer < num_layers_) {
          sig.input_buffers[i] = kv_cache_v_bufs_[layer];
          sig.owns_input_buffer[i] = false;
        } else {
          sig.input_buffers[i] = AllocManagedBuffer(sig.owner_compiled, sig.sig_index, sig.inputs[i], true, err_out);
          if (!sig.input_buffers[i]) return false;
        }
      }

      sig.output_buffers.assign(sig.outputs.size(), nullptr);
      for (size_t o = 0; o < sig.outputs.size(); ++o) {
        sig.output_buffers[o] = AllocManagedBuffer(sig.owner_compiled, sig.sig_index, sig.outputs[o], false, err_out);
        if (!sig.output_buffers[o]) return false;
      }
    }

    return true;
  }

  bool BindEmbedderModel(std::string* err_out) {
    emb_decode_sig_ = -1;
    emb_prefill_sigs_.clear();
    for (size_t s = 0; s < emb_sigs_.size(); ++s) {
      auto& sig = emb_sigs_[s];
      if (sig.inputs.empty() || sig.outputs.empty()) continue;
      sig.input_buffers.resize(sig.inputs.size(), nullptr);
      sig.owns_input_buffer.assign(sig.inputs.size(), true);
      sig.output_buffers.resize(sig.outputs.size(), nullptr);
      for (size_t i = 0; i < sig.inputs.size(); ++i) {
        sig.input_buffers[i] = AllocManagedBuffer(emb_compiled_, sig.sig_index, sig.inputs[i], true, err_out);
        if (!sig.input_buffers[i]) return false;
      }
      for (size_t o = 0; o < sig.outputs.size(); ++o) {
        sig.output_buffers[o] = AllocManagedBuffer(emb_compiled_, sig.sig_index, sig.outputs[o], false, err_out);
        if (!sig.output_buffers[o]) return false;
      }
      const int32_t t_len = (sig.inputs[0].type.layout.rank >= 2) ? sig.inputs[0].type.layout.dimensions[1] : 1;
      sig.seq_len = t_len;
      if (sig.key == "decode_embedder" || sig.key == "embedder" || t_len == 1) {
        emb_decode_sig_ = static_cast<int>(s);
      } else {
        emb_prefill_sigs_[t_len] = static_cast<int>(s);
      }
    }
    if (emb_decode_sig_ < 0) {
      SetErr(err_out, "Embedder model missing single-token decode signature");
      return false;
    }
    return true;
  }

  bool InitRopeTable(std::string* err_out) {
    if (head_dim_ <= 0 || cache_length_ <= 0) return true;
    const size_t table_elems = static_cast<size_t>(cache_length_) * static_cast<size_t>(head_dim_);
    rope_cos_.assign(table_elems, 1.0f);
    rope_sin_.assign(table_elems, 0.0f);

    // Prefer auxiliary.tflite's exact RoPE subgraph (run once at startup, then release auxiliary.tflite!).
    if (!aux_model_path_.empty()) {
      litert::LiteRtModel aux_m = nullptr;
      litert::LiteRtCompiledModel aux_cm = nullptr;
      std::vector<SignatureInfo> aux_sigs;
      std::string aux_err;
      if (LoadSubModel(aux_model_path_, litert::kLiteRtHwAcceleratorCpu, aux_m, aux_cm, aux_sigs, &aux_err)) {
        int best_rope_sig = -1;
        int32_t best_rope_len = 0;
        for (size_t s = 0; s < aux_sigs.size(); ++s) {
          const auto& sig = aux_sigs[s];
          if (sig.key.find("rope") == std::string::npos) continue;
          if (sig.output_by_name.count("pos_emb_cos") && sig.output_by_name.count("pos_emb_sin") &&
              !sig.inputs.empty()) {
            const int32_t len = sig.inputs[0].type.layout.rank >= 1 ? sig.inputs[0].type.layout.dimensions[0] : 1;
            if (len > best_rope_len) {
              best_rope_len = len;
              best_rope_sig = static_cast<int>(s);
            }
          }
        }

        if (best_rope_sig >= 0) {
          auto& sig = aux_sigs[best_rope_sig];
          std::vector<litert::LiteRtTensorBuffer> in_bufs(sig.inputs.size(), nullptr);
          std::vector<litert::LiteRtTensorBuffer> out_bufs(sig.outputs.size(), nullptr);
          bool alloc_ok = true;
          for (size_t i = 0; i < sig.inputs.size() && alloc_ok; ++i) {
            in_bufs[i] = AllocManagedBuffer(aux_cm, sig.sig_index, sig.inputs[i], true, &aux_err);
            alloc_ok = (in_bufs[i] != nullptr);
          }
          for (size_t o = 0; o < sig.outputs.size() && alloc_ok; ++o) {
            out_bufs[o] = AllocManagedBuffer(aux_cm, sig.sig_index, sig.outputs[o], false, &aux_err);
            alloc_ok = (out_bufs[o] != nullptr);
          }

          bool populated = false;
          if (alloc_ok) {
            const size_t cos_out_idx = sig.output_by_name.at("pos_emb_cos");
            const size_t sin_out_idx = sig.output_by_name.at("pos_emb_sin");
            populated = true;
            for (int32_t pos = 0; pos < cache_length_; pos += best_rope_len) {
              const int32_t chunk = std::min(best_rope_len, cache_length_ - pos);
              std::vector<int32_t> pos_vec(static_cast<size_t>(best_rope_len), 0);
              for (int32_t k = 0; k < chunk; ++k) pos_vec[k] = pos + k;
              if (!WriteBuffer(in_bufs[0], pos_vec.data(), pos_vec.size() * sizeof(int32_t)) ||
                  api_.RunCompiledModel(aux_cm, sig.sig_index, in_bufs.size(), in_bufs.data(),
                                        out_bufs.size(), out_bufs.data()) != litert::kLiteRtStatusOk) {
                populated = false;
                break;
              }
              void* cos_ptr = nullptr;
              void* sin_ptr = nullptr;
              if (api_.LockTensorBuffer(out_bufs[cos_out_idx], &cos_ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk ||
                  api_.LockTensorBuffer(out_bufs[sin_out_idx], &sin_ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
                populated = false;
                break;
              }
              std::memcpy(rope_cos_.data() + static_cast<size_t>(pos) * head_dim_,
                          cos_ptr, static_cast<size_t>(chunk) * head_dim_ * sizeof(float));
              std::memcpy(rope_sin_.data() + static_cast<size_t>(pos) * head_dim_,
                          sin_ptr, static_cast<size_t>(chunk) * head_dim_ * sizeof(float));
              api_.UnlockTensorBuffer(out_bufs[cos_out_idx]);
              api_.UnlockTensorBuffer(out_bufs[sin_out_idx]);
            }
          }

          for (auto b : in_bufs) if (b) api_.DestroyTensorBuffer(b);
          for (auto b : out_bufs) if (b) api_.DestroyTensorBuffer(b);
          api_.DestroyCompiledModel(aux_cm);
          api_.DestroyModel(aux_m);

          if (populated) {
            VI_NPU_LOGI("Precomputed %d RoPE positions from auxiliary.tflite (%s)", cache_length_, sig.key.c_str());
            return true;
          }
        } else {
          if (aux_cm) api_.DestroyCompiledModel(aux_cm);
          if (aux_m) api_.DestroyModel(aux_m);
        }
      }
    }

    // Analytical fallback using Qwen3 default rope_theta = 1,000,000.0 (or config.json value).
    double theta = 1000000.0;
    if (!config_path_.empty()) {
      std::ifstream cfs(config_path_);
      std::ostringstream oss;
      oss << cfs.rdbuf();
      const std::string cfg = oss.str();
      const size_t k = cfg.find("\"rope_theta\"");
      if (k != std::string::npos) {
        size_t colon = cfg.find(':', k);
        if (colon != std::string::npos) {
          try {
            theta = std::stod(cfg.substr(colon + 1));
          } catch (...) {
          }
        }
      }
    }
    const int32_t half = head_dim_ / 2;
    std::vector<double> inv_freq(static_cast<size_t>(half));
    for (int32_t i = 0; i < half; ++i) {
      inv_freq[i] = 1.0 / std::pow(theta, (2.0 * i) / static_cast<double>(head_dim_));
    }
    for (int32_t pos = 0; pos < cache_length_; ++pos) {
      float* c_row = rope_cos_.data() + static_cast<size_t>(pos) * head_dim_;
      float* s_row = rope_sin_.data() + static_cast<size_t>(pos) * head_dim_;
      for (int32_t i = 0; i < half; ++i) {
        const double angle = static_cast<double>(pos) * inv_freq[i];
        const float cv = static_cast<float>(std::cos(angle));
        const float sv = static_cast<float>(std::sin(angle));
        c_row[i] = cv;
        c_row[i + half] = cv;
        s_row[i] = sv;
        s_row[i + half] = sv;
      }
    }
    (void)err_out;
    VI_NPU_LOGI("Precomputed %d RoPE positions analytically (theta=%.1f)", cache_length_, theta);
    return true;
  }

  // ---- Low-level TensorBuffer helpers ----
  bool WriteBuffer(litert::LiteRtTensorBuffer buf, const void* src, size_t nbytes) {
    void* dst = nullptr;
    if (api_.LockTensorBuffer(buf, &dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
      return false;
    }
    std::memcpy(dst, src, nbytes);
    api_.UnlockTensorBuffer(buf);
    return true;
  }

  void ZeroTensorBuffer(litert::LiteRtTensorBuffer buf, size_t nbytes) {
    if (!buf) return;
    if (api_.ClearTensorBuffer && api_.ClearTensorBuffer(buf) == litert::kLiteRtStatusOk) {
      return;
    }
    void* dst = nullptr;
    if (api_.LockTensorBuffer(buf, &dst, litert::kLiteRtTensorBufferLockModeWrite) == litert::kLiteRtStatusOk) {
      std::memset(dst, 0, nbytes);
      api_.UnlockTensorBuffer(buf);
    }
  }

  bool ReadOutputLogitsSlice(const SignatureInfo& sig,
                             size_t start_row,
                             size_t num_rows,
                             std::vector<float>& out_logits) {
    if (sig.output_logits_idx < 0 || num_rows == 0) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& buf = sig.output_buffers[sig.output_logits_idx];
    const size_t v = static_cast<size_t>(vocab_size_);
    const size_t need_floats = num_rows * v;
    out_logits.resize(need_floats);
    void* ptr = nullptr;
    if (api_.LockTensorBuffer(buf, &ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
      return false;
    }
    const auto* src = static_cast<const float*>(ptr) + start_row * v;
    std::memcpy(out_logits.data(), src, need_floats * sizeof(float));
    api_.UnlockTensorBuffer(buf);
    prof_.read_logits_us += ElapsedUs(t0);
    return true;
  }

  bool ReadOutputLogitsRows(const SignatureInfo& sig,
                            const std::vector<size_t>& row_indices,
                            std::vector<float>& out_logits) {
    if (sig.output_logits_idx < 0 || row_indices.empty()) return false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto& buf = sig.output_buffers[sig.output_logits_idx];
    const size_t v = static_cast<size_t>(vocab_size_);
    const size_t row_bytes = v * sizeof(float);
    out_logits.resize(row_indices.size() * v);
    void* ptr = nullptr;
    if (api_.LockTensorBuffer(buf, &ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
      return false;
    }
    const auto* src = static_cast<const float*>(ptr);
    for (size_t i = 0; i < row_indices.size(); ++i) {
      std::memcpy(out_logits.data() + i * v, src + row_indices[i] * v, row_bytes);
    }
    api_.UnlockTensorBuffer(buf);
    prof_.read_logits_us += ElapsedUs(t0);
    return true;
  }

  bool ReadOutputLogits(const SignatureInfo& sig, size_t valid_len, std::vector<float>& out_logits) {
    return ReadOutputLogitsSlice(sig, 0, valid_len, out_logits);
  }

  // Fill embeddings input buffer (running externalized embedder on CPU if present).
  bool FillEmbeddingsInput(const SignatureInfo& main_sig,
                           const int32_t* token_ids,
                           size_t valid_len) {
    const auto t_emb_start = std::chrono::steady_clock::now();
    const int32_t seq_len = main_sig.seq_len;
    if (main_sig.input_embeddings_idx >= 0 && emb_compiled_ != nullptr) {
      auto dst_buf = main_sig.input_buffers[main_sig.input_embeddings_idx];
      void* dst_ptr = nullptr;
      if (api_.LockTensorBuffer(dst_buf, &dst_ptr, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        return false;
      }
      auto* dst_f = static_cast<float*>(dst_ptr);
      const size_t row_bytes = static_cast<size_t>(hidden_size_) * sizeof(float);

      auto it = emb_prefill_sigs_.find(seq_len);
      if (seq_len > 1 && it != emb_prefill_sigs_.end()) {
        const auto& esig = emb_sigs_[it->second];
        std::vector<int32_t> padded(static_cast<size_t>(seq_len), 0);
        for (size_t i = 0; i < valid_len; ++i) padded[i] = std::max<int32_t>(0, token_ids[i]);
        if (!WriteBuffer(esig.input_buffers[0], padded.data(), padded.size() * sizeof(int32_t)) ||
            api_.RunCompiledModel(emb_compiled_, esig.sig_index, esig.input_buffers.size(),
                                  const_cast<litert::LiteRtTensorBuffer*>(esig.input_buffers.data()),
                                  esig.output_buffers.size(),
                                  const_cast<litert::LiteRtTensorBuffer*>(esig.output_buffers.data())) != litert::kLiteRtStatusOk) {
          api_.UnlockTensorBuffer(dst_buf);
          return false;
        }
        void* src_ptr = nullptr;
        if (api_.LockTensorBuffer(esig.output_buffers[0], &src_ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
          api_.UnlockTensorBuffer(dst_buf);
          return false;
        }
        std::memcpy(dst_f, src_ptr, static_cast<size_t>(seq_len) * row_bytes);
        api_.UnlockTensorBuffer(esig.output_buffers[0]);
      } else {
        // Run single-token embedder for valid_len tokens and zero-pad the rest.
        const auto& esig = emb_sigs_[emb_decode_sig_];
        for (size_t i = 0; i < valid_len; ++i) {
          int32_t tid = std::max<int32_t>(0, token_ids[i]);
          if (!WriteBuffer(esig.input_buffers[0], &tid, sizeof(int32_t)) ||
              api_.RunCompiledModel(emb_compiled_, esig.sig_index, esig.input_buffers.size(),
                                    const_cast<litert::LiteRtTensorBuffer*>(esig.input_buffers.data()),
                                    esig.output_buffers.size(),
                                    const_cast<litert::LiteRtTensorBuffer*>(esig.output_buffers.data())) != litert::kLiteRtStatusOk) {
            api_.UnlockTensorBuffer(dst_buf);
            return false;
          }
          void* src_ptr = nullptr;
          if (api_.LockTensorBuffer(esig.output_buffers[0], &src_ptr, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
            api_.UnlockTensorBuffer(dst_buf);
            return false;
          }
          std::memcpy(dst_f + i * static_cast<size_t>(hidden_size_), src_ptr, row_bytes);
          api_.UnlockTensorBuffer(esig.output_buffers[0]);
        }
        if (static_cast<int32_t>(valid_len) < seq_len) {
          std::memset(dst_f + valid_len * static_cast<size_t>(hidden_size_), 0,
                      (static_cast<size_t>(seq_len) - valid_len) * row_bytes);
        }
      }

      api_.UnlockTensorBuffer(dst_buf);
      prof_.emb_us += ElapsedUs(t_emb_start);
      return true;
    }

    if (main_sig.input_tokens_idx >= 0) {
      std::vector<int32_t> padded(static_cast<size_t>(seq_len), 0);
      for (size_t i = 0; i < valid_len; ++i) padded[i] = std::max<int32_t>(0, token_ids[i]);
      const bool ok = WriteBuffer(main_sig.input_buffers[main_sig.input_tokens_idx],
                                  padded.data(), padded.size() * sizeof(int32_t));
      prof_.emb_us += ElapsedUs(t_emb_start);
      return ok;
    }
    return false;
  }

  // Fill RoPE (`pos_emb_cos` / `pos_emb_sin`) and split-cache causal mask (`mask_global`)
  // matching `litert_torch/generative/export_hf/core/split_cache/attention_mask.py` bit-for-bit!
  bool FillPosAndMaskInputs(const SignatureInfo& sig, size_t start_pos, size_t valid_len) {
    const auto t_mask_start = std::chrono::steady_clock::now();
    const int32_t L = sig.seq_len;
    if (sig.input_pos_idx >= 0) {
      std::vector<int32_t> pos_vec(static_cast<size_t>(L), 0);
      for (size_t i = 0; i < valid_len; ++i) {
        pos_vec[i] = static_cast<int32_t>(start_pos + i);
      }
      if (!WriteBuffer(sig.input_buffers[sig.input_pos_idx], pos_vec.data(), pos_vec.size() * sizeof(int32_t))) {
        return false;
      }
    }

    if (sig.input_cos_idx >= 0 && sig.input_sin_idx >= 0) {
      void* cos_dst = nullptr;
      void* sin_dst = nullptr;
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_cos_idx], &cos_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        return false;
      }
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_sin_idx], &sin_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        api_.UnlockTensorBuffer(sig.input_buffers[sig.input_cos_idx]);
        return false;
      }
      auto* cf = static_cast<float*>(cos_dst);
      auto* sf = static_cast<float*>(sin_dst);
      const size_t row_bytes = static_cast<size_t>(head_dim_) * sizeof(float);
      for (int32_t i = 0; i < L; ++i) {
        const size_t p = (static_cast<size_t>(i) < valid_len)
                             ? std::min<size_t>(start_pos + static_cast<size_t>(i), static_cast<size_t>(cache_length_ - 1))
                             : 0;
        std::memcpy(cf + static_cast<size_t>(i) * head_dim_,
                    rope_cos_.data() + p * head_dim_, row_bytes);
        std::memcpy(sf + static_cast<size_t>(i) * head_dim_,
                    rope_sin_.data() + p * head_dim_, row_bytes);
      }
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_cos_idx]);
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_sin_idx]);
    }

    if (sig.input_mask_idx >= 0) {
      // Mask shape: [1, 1, L, S + L], allowed = 0.0f, masked = -100.0f.
      const int32_t S = cache_length_;
      const int32_t cols = S + L;
      void* mask_dst = nullptr;
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_mask_idx], &mask_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        return false;
      }
      auto* mf = static_cast<float*>(mask_dst);
      constexpr float kMaskVal = -100.0f;
      const int32_t ts = static_cast<int32_t>(start_pos);
      for (int32_t r = 0; r < L; ++r) {
        float* row = mf + static_cast<size_t>(r) * static_cast<size_t>(cols);
        // Left mask [0 .. S - 1]: attend to committed prefix slots < ts.
        for (int32_t c = 0; c < S; ++c) {
          row[c] = (c < ts) ? 0.0f : kMaskVal;
        }
        // Right mask [S .. S + L - 1]: causal within valid chunk tokens.
        const bool row_valid = (static_cast<size_t>(r) < valid_len);
        for (int32_t c = 0; c < L; ++c) {
          const bool col_valid = (static_cast<size_t>(c) < valid_len);
          const bool allow = row_valid && col_valid && (c <= r);
          row[S + c] = allow ? 0.0f : kMaskVal;
        }
      }
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_mask_idx]);
    }
    prof_.mask_us += ElapsedUs(t_mask_start);
    return true;
  }

  // Tree-Attention packed RoPE & mask builder: packs multiple independent candidate/beam
  // sequences into one `prefill` signature. Each valid slot `r` uses `slot_pos[r]` and attends
  // only to the shared KV prefix `[0 .. kv_prefix_len - 1]` plus its own causal group
  // `[slot_group_start[r] .. r]`.
  bool FillPackedPosAndMaskInputs(const SignatureInfo& sig,
                                  const int32_t* slot_pos,
                                  const int32_t* slot_group_start,
                                  size_t total_valid,
                                  size_t kv_prefix_len) {
    const auto t_mask_start = std::chrono::steady_clock::now();
    const int32_t L = sig.seq_len;
    if (sig.input_pos_idx >= 0) {
      std::vector<int32_t> pos_vec(static_cast<size_t>(L), 0);
      for (size_t i = 0; i < total_valid; ++i) {
        pos_vec[i] = slot_pos[i];
      }
      if (!WriteBuffer(sig.input_buffers[sig.input_pos_idx], pos_vec.data(), pos_vec.size() * sizeof(int32_t))) {
        return false;
      }
    }

    if (sig.input_cos_idx >= 0 && sig.input_sin_idx >= 0) {
      void* cos_dst = nullptr;
      void* sin_dst = nullptr;
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_cos_idx], &cos_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        return false;
      }
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_sin_idx], &sin_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        api_.UnlockTensorBuffer(sig.input_buffers[sig.input_cos_idx]);
        return false;
      }
      auto* cf = static_cast<float*>(cos_dst);
      auto* sf = static_cast<float*>(sin_dst);
      const size_t row_bytes = static_cast<size_t>(head_dim_) * sizeof(float);
      for (int32_t i = 0; i < L; ++i) {
        const size_t p = (static_cast<size_t>(i) < total_valid && slot_pos[i] >= 0)
                             ? std::min<size_t>(static_cast<size_t>(slot_pos[i]), static_cast<size_t>(cache_length_ - 1))
                             : 0;
        std::memcpy(cf + static_cast<size_t>(i) * head_dim_,
                    rope_cos_.data() + p * head_dim_, row_bytes);
        std::memcpy(sf + static_cast<size_t>(i) * head_dim_,
                    rope_sin_.data() + p * head_dim_, row_bytes);
      }
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_cos_idx]);
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_sin_idx]);
    }

    if (sig.input_mask_idx >= 0) {
      const int32_t S = cache_length_;
      const int32_t cols = S + L;
      void* mask_dst = nullptr;
      if (api_.LockTensorBuffer(sig.input_buffers[sig.input_mask_idx], &mask_dst, litert::kLiteRtTensorBufferLockModeWrite) != litert::kLiteRtStatusOk) {
        return false;
      }
      auto* mf = static_cast<float*>(mask_dst);
      constexpr float kMaskVal = -100.0f;
      const int32_t ts = static_cast<int32_t>(kv_prefix_len);
      for (int32_t r = 0; r < L; ++r) {
        float* row = mf + static_cast<size_t>(r) * static_cast<size_t>(cols);
        for (int32_t c = 0; c < S; ++c) {
          row[c] = (c < ts) ? 0.0f : kMaskVal;
        }
        const bool row_valid = (static_cast<size_t>(r) < total_valid);
        const int32_t g_start = row_valid ? slot_group_start[r] : L;
        for (int32_t c = 0; c < L; ++c) {
          const bool allow = row_valid && (c >= g_start) && (c <= r);
          row[S + c] = allow ? 0.0f : kMaskVal;
        }
      }
      api_.UnlockTensorBuffer(sig.input_buffers[sig.input_mask_idx]);
    }
    prof_.mask_us += ElapsedUs(t_mask_start);
    return true;
  }

  // Scatter `valid_len` tokens from `sig`'s `kv_slice_k_*` / `kv_slice_v_*` outputs into
  // the shared `kv_cache` buffers starting at `dst_pos`.
  bool ScatterOutputKvSlicesToCache(const SignatureInfo& sig, size_t dst_pos, size_t valid_len) {
    const auto t_sc = std::chrono::steady_clock::now();
    const int32_t slice_T = sig.seq_len;
    for (int32_t l = 0; l < num_layers_; ++l) {
      const auto& meta = kv_meta_[l];
      // Keys
      {
        void* src_p = nullptr;
        void* dst_p = nullptr;
        if (api_.LockTensorBuffer(sig.output_buffers[sig.output_kv_k_idx[l]], &src_p, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
          return false;
        }
        if (api_.LockTensorBuffer(kv_cache_k_bufs_[l], &dst_p, litert::kLiteRtTensorBufferLockModeReadWrite) != litert::kLiteRtStatusOk) {
          api_.UnlockTensorBuffer(sig.output_buffers[sig.output_kv_k_idx[l]]);
          return false;
        }
        CopyKvSliceBytes(static_cast<const uint8_t*>(src_p), static_cast<uint8_t*>(dst_p),
                         meta.num_heads, meta.head_dim, meta.cache_len, slice_T,
                         meta.k_ts_idx, meta.k_elem_bytes, dst_pos, valid_len);
        api_.UnlockTensorBuffer(kv_cache_k_bufs_[l]);
        api_.UnlockTensorBuffer(sig.output_buffers[sig.output_kv_k_idx[l]]);
      }
      // Values
      {
        void* src_p = nullptr;
        void* dst_p = nullptr;
        if (api_.LockTensorBuffer(sig.output_buffers[sig.output_kv_v_idx[l]], &src_p, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
          return false;
        }
        if (api_.LockTensorBuffer(kv_cache_v_bufs_[l], &dst_p, litert::kLiteRtTensorBufferLockModeReadWrite) != litert::kLiteRtStatusOk) {
          api_.UnlockTensorBuffer(sig.output_buffers[sig.output_kv_v_idx[l]]);
          return false;
        }
        CopyKvSliceBytes(static_cast<const uint8_t*>(src_p), static_cast<uint8_t*>(dst_p),
                         meta.num_heads, meta.head_dim, meta.cache_len, slice_T,
                         meta.v_ts_idx, meta.v_elem_bytes, dst_pos, valid_len);
        api_.UnlockTensorBuffer(kv_cache_v_bufs_[l]);
        api_.UnlockTensorBuffer(sig.output_buffers[sig.output_kv_v_idx[l]]);
      }
    }
    prof_.scatter_us += ElapsedUs(t_sc);
    return true;
  }

  static void CopyKvSliceBytes(const uint8_t* src,
                               uint8_t* dst,
                               int32_t num_heads,
                               int32_t head_dim,
                               int32_t cache_len,
                               int32_t slice_T,
                               int32_t ts_idx,
                               size_t elem_bytes,
                               size_t dst_pos,
                               size_t valid_len) {
    if (ts_idx == 2) {
      // Layout: [1, H, S, D] <- [1, H, T, D]
      const size_t row_bytes = valid_len * static_cast<size_t>(head_dim) * elem_bytes;
      const size_t src_head_stride = static_cast<size_t>(slice_T) * static_cast<size_t>(head_dim) * elem_bytes;
      const size_t dst_head_stride = static_cast<size_t>(cache_len) * static_cast<size_t>(head_dim) * elem_bytes;
      const size_t dst_off = dst_pos * static_cast<size_t>(head_dim) * elem_bytes;
      for (int32_t h = 0; h < num_heads; ++h) {
        std::memcpy(dst + h * dst_head_stride + dst_off, src + h * src_head_stride, row_bytes);
      }
    } else {
      // Layout: [1, H, D, S] <- [1, H, D, T]
      const size_t copy_bytes = valid_len * elem_bytes;
      const int32_t hd = num_heads * head_dim;
      const size_t src_stride = static_cast<size_t>(slice_T) * elem_bytes;
      const size_t dst_stride = static_cast<size_t>(cache_len) * elem_bytes;
      const size_t dst_off = dst_pos * elem_bytes;
      for (int32_t r = 0; r < hd; ++r) {
        std::memcpy(dst + r * dst_stride + dst_off, src + r * src_stride, copy_bytes);
      }
    }
  }

  // Extract a single-token (T=1) KV slice from `decode` outputs into a compact TokenKvSlice.
  bool CaptureDecodeTokenSlice(const SignatureInfo& dec_sig, TokenKvSlice& out_slice) {
    const auto t_sc = std::chrono::steady_clock::now();
    out_slice.k_bytes.resize(static_cast<size_t>(num_layers_));
    out_slice.v_bytes.resize(static_cast<size_t>(num_layers_));
    for (int32_t l = 0; l < num_layers_; ++l) {
      const auto& meta = kv_meta_[l];
      const size_t k_sz = static_cast<size_t>(meta.num_heads) * meta.head_dim * meta.k_elem_bytes;
      const size_t v_sz = static_cast<size_t>(meta.num_heads) * meta.head_dim * meta.v_elem_bytes;
      out_slice.k_bytes[l].resize(k_sz);
      out_slice.v_bytes[l].resize(v_sz);

      void* p = nullptr;
      if (api_.LockTensorBuffer(dec_sig.output_buffers[dec_sig.output_kv_k_idx[l]], &p, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
        return false;
      }
      std::memcpy(out_slice.k_bytes[l].data(), p, k_sz);
      api_.UnlockTensorBuffer(dec_sig.output_buffers[dec_sig.output_kv_k_idx[l]]);

      if (api_.LockTensorBuffer(dec_sig.output_buffers[dec_sig.output_kv_v_idx[l]], &p, litert::kLiteRtTensorBufferLockModeRead) != litert::kLiteRtStatusOk) {
        return false;
      }
      std::memcpy(out_slice.v_bytes[l].data(), p, v_sz);
      api_.UnlockTensorBuffer(dec_sig.output_buffers[dec_sig.output_kv_v_idx[l]]);
    }
    prof_.scatter_us += ElapsedUs(t_sc);
    return true;
  }

  // Scatter a saved single-token slice into `kv_cache` at `dst_pos`.
  void ScatterSavedTokenSlice(const TokenKvSlice& slice, size_t dst_pos) {
    const auto t_sc = std::chrono::steady_clock::now();
    for (int32_t l = 0; l < num_layers_; ++l) {
      const auto& meta = kv_meta_[l];
      void* p = nullptr;
      if (api_.LockTensorBuffer(kv_cache_k_bufs_[l], &p, litert::kLiteRtTensorBufferLockModeReadWrite) == litert::kLiteRtStatusOk) {
        CopyKvSliceBytes(slice.k_bytes[l].data(), static_cast<uint8_t*>(p),
                         meta.num_heads, meta.head_dim, meta.cache_len, 1,
                         meta.k_ts_idx, meta.k_elem_bytes, dst_pos, 1);
        api_.UnlockTensorBuffer(kv_cache_k_bufs_[l]);
      }
      if (api_.LockTensorBuffer(kv_cache_v_bufs_[l], &p, litert::kLiteRtTensorBufferLockModeReadWrite) == litert::kLiteRtStatusOk) {
        CopyKvSliceBytes(slice.v_bytes[l].data(), static_cast<uint8_t*>(p),
                         meta.num_heads, meta.head_dim, meta.cache_len, 1,
                         meta.v_ts_idx, meta.v_elem_bytes, dst_pos, 1);
        api_.UnlockTensorBuffer(kv_cache_v_bufs_[l]);
      }
    }
    prof_.scatter_us += ElapsedUs(t_sc);
  }

  // ---- Signature selection & execution ----
  size_t MinPrefillWorth(const SignatureInfo& sig) const {
    if (!sig.is_non_cpu_fully_accel) return 16;
    if (decode_sig_index_ >= 0 && static_cast<size_t>(decode_sig_index_) < main_sigs_.size()) {
      const auto& dec = main_sigs_[decode_sig_index_];
      if (dec.ema_run_us > 100.0 && sig.ema_run_us > 100.0) {
        return std::clamp<size_t>(
            static_cast<size_t>(std::ceil(sig.ema_run_us / dec.ema_run_us)),
            2,
            static_cast<size_t>(std::max<int32_t>(2, sig.seq_len)));
      }
    }
    // Cold-start prior before both decode & prefill EMA timings are observed:
    // L=16 -> 2, L=32 -> 2, L=64 -> 4, L=128 -> 8.
    return std::clamp<size_t>(static_cast<size_t>((sig.seq_len + 15) / 16), 2, 8);
  }

  int ChoosePrefillSigForFullLogits(size_t needed_len) const {
    if (needed_len <= 1) return -1;
    int best = -1;
    for (int idx : prefill_sig_indices_) {
      const auto& s = main_sigs_[idx];
      if (!s.has_logits || s.logits_seq_len < s.seq_len) continue;
      const size_t min_prefill_worth = MinPrefillWorth(s);
      if (static_cast<size_t>(s.seq_len) >= needed_len) {
        if (needed_len >= min_prefill_worth) {
          return idx;
        }
        return -1;
      }
      best = idx;
    }
    return best;
  }

  int ChooseAnyPrefillSig(size_t needed_len) const {
    if (needed_len <= 1 || prefill_sig_indices_.empty()) return -1;
    int best = -1;
    for (int idx : prefill_sig_indices_) {
      const auto& s = main_sigs_[idx];
      const size_t min_prefill_worth = MinPrefillWorth(s);
      if (static_cast<size_t>(s.seq_len) >= needed_len) {
        if (needed_len >= min_prefill_worth) {
          return idx;
        }
        return -1;
      }
      best = idx;
    }
    return best;
  }

  int FindMaxPackedPrefillSig() const {
    int best = -1;
    int32_t best_len = 0;
    for (int idx : prefill_sig_indices_) {
      const auto& s = main_sigs_[idx];
      if (!s.is_non_cpu_fully_accel) continue;
      if (!s.has_logits || s.logits_seq_len < s.seq_len) continue;
      if (s.input_mask_idx < 0 || s.input_cos_idx < 0 || s.input_sin_idx < 0) continue;
      if (s.seq_len > best_len) {
        best_len = s.seq_len;
        best = idx;
      }
    }
    return best;
  }

  int ChoosePackedPrefillSig(size_t total_valid) const {
    for (int idx : prefill_sig_indices_) {
      const auto& s = main_sigs_[idx];
      if (!s.is_non_cpu_fully_accel) continue;
      if (!s.has_logits || s.logits_seq_len < s.seq_len) continue;
      if (s.input_mask_idx < 0 || s.input_cos_idx < 0 || s.input_sin_idx < 0) continue;
      if (static_cast<size_t>(s.seq_len) >= total_valid) {
        return idx;
      }
    }
    return -1;
  }

  bool RunSignature(const SignatureInfo& sig, int64_t expected_gen) {
    if (IsCancelled(expected_gen) || !sig.owner_compiled) return false;
    const auto t_run = std::chrono::steady_clock::now();
    auto st = api_.RunCompiledModel(
        sig.owner_compiled,
        sig.sig_index,
        sig.input_buffers.size(),
        const_cast<litert::LiteRtTensorBuffer*>(sig.input_buffers.data()),
        sig.output_buffers.size(),
        const_cast<litert::LiteRtTensorBuffer*>(sig.output_buffers.data()));
    const int64_t dt_us = ElapsedUs(t_run);
    if (sig.seq_len > 1) {
      prof_.n_prefill += 1;
      prof_.run_pf_us += dt_us;
    } else {
      prof_.n_decode += 1;
      prof_.run_dec_us += dt_us;
    }
    if (st != litert::kLiteRtStatusOk) {
      if (st != litert::kLiteRtStatusCancelled && !IsCancelled(expected_gen)) {
        VI_NPU_LOGE("LiteRtRunCompiledModel(%s) failed: %s", sig.key.c_str(), api_.StatusString(st).c_str());
      }
      return false;
    }
    if (dt_us > 0) {
      sig.run_count += 1;
      sig.ema_run_us = (sig.run_count <= 2)
                           ? static_cast<double>(dt_us)
                           : (0.7 * sig.ema_run_us + 0.3 * static_cast<double>(dt_us));
    }
    return !IsCancelled(expected_gen);
  }

  bool RunPackedTransientPrefill(const SignatureInfo& sig,
                                 const int32_t* slot_tokens,
                                 const int32_t* slot_pos,
                                 const int32_t* slot_group_start,
                                 size_t total_valid,
                                 size_t kv_prefix_len,
                                 int64_t expected_gen) {
    if (!FillEmbeddingsInput(sig, slot_tokens, total_valid) ||
        !FillPackedPosAndMaskInputs(sig, slot_pos, slot_group_start, total_valid, kv_prefix_len) ||
        !RunSignature(sig, expected_gen)) {
      return false;
    }
    prof_.n_packed += 1;
    return true;
  }

  // Run prefill on [tokens[0..len-1]] at `start_pos`, scatter into KV cache, and commit to `cached_tokens_`.
  bool RunPrefillAndCommit(int prefill_sig_idx,
                           const int32_t* toks,
                           size_t len,
                           size_t start_pos,
                           int64_t expected_gen) {
    const auto& sig = main_sigs_[prefill_sig_idx];
    if (!FillEmbeddingsInput(sig, toks, len) ||
        !FillPosAndMaskInputs(sig, start_pos, len) ||
        !RunSignature(sig, expected_gen)) {
      return false;
    }
    if (!ScatterOutputKvSlicesToCache(sig, start_pos, len)) return false;
    cached_tokens_.insert(cached_tokens_.end(), toks, toks + len);
    return true;
  }

  // Run single-token decode at `pos`, scatter into KV cache, commit to `cached_tokens_`, and read logits.
  bool RunDecodeAndCommit(int32_t tok,
                          size_t pos,
                          int64_t expected_gen,
                          std::vector<float>* out_logits) {
    const auto& dec = main_sigs_[decode_sig_index_];
    if (!FillEmbeddingsInput(dec, &tok, 1) ||
        !FillPosAndMaskInputs(dec, pos, 1) ||
        !RunSignature(dec, expected_gen)) {
      return false;
    }
    if (!ScatterOutputKvSlicesToCache(dec, pos, 1)) return false;
    cached_tokens_.push_back(tok);
    if (out_logits) {
      return ReadOutputLogits(dec, 1, *out_logits);
    }
    return true;
  }

  // Run single-token decode at `pos` WITHOUT touching `cached_tokens_` (used for candidates & beams).
  // Optionally captures the single-token KV slice OR scatters it into `kv_cache[pos]` for continuation.
  bool RunDecodeTransient(int32_t tok,
                          size_t pos,
                          int64_t expected_gen,
                          std::vector<float>& out_logits,
                          TokenKvSlice* capture_slice = nullptr,
                          bool scatter_transient_to_cache = false) {
    const auto& dec = main_sigs_[decode_sig_index_];
    if (!FillEmbeddingsInput(dec, &tok, 1) ||
        !FillPosAndMaskInputs(dec, pos, 1) ||
        !RunSignature(dec, expected_gen)) {
      return false;
    }
    if (capture_slice && !CaptureDecodeTokenSlice(dec, *capture_slice)) return false;
    if (scatter_transient_to_cache && !ScatterOutputKvSlicesToCache(dec, pos, 1)) return false;
    return ReadOutputLogits(dec, 1, out_logits);
  }

  // Ensure `cached_tokens_` equals `prefix_tokens` and `base_logprobs_` holds exact log-softmax
  // after `prefix_tokens.back()`. Preserves any already-warmed shared prefix on cancellation!
  bool EnsureWarmPrefix(const std::vector<int32_t>& prefix_tokens, int64_t expected_gen) {
    if (prefix_tokens.empty()) return false;
    const size_t target_len = prefix_tokens.size();

    // Fast path: exact match already cached WITH valid base_logprobs_!
    if (cached_tokens_.size() == target_len &&
        !base_logprobs_.empty() &&
        CommonPrefixLen(cached_tokens_, prefix_tokens, target_len) == target_len) {
      return true;
    }

    // Reuse cached prefix up to `target_len - 1` so we always evaluate the last prefix token
    // to obtain fresh `base_logprobs_`!
    const size_t shared = CommonPrefixLen(cached_tokens_, prefix_tokens, target_len - 1);
    cached_tokens_.resize(shared);
    base_logprobs_.clear();

    size_t offset = shared;
    while (offset < target_len) {
      if (IsCancelled(expected_gen)) return false;
      const size_t remaining = target_len - offset;

      // If more than 1 token remains before the last token, prefill can bulk-warm them.
      if (remaining > 1) {
        const int full_pf = ChoosePrefillSigForFullLogits(remaining);
        if (full_pf >= 0) {
          const auto& sig = main_sigs_[full_pf];
          const size_t chunk = std::min(remaining, static_cast<size_t>(sig.seq_len));
          if (!RunPrefillAndCommit(full_pf, prefix_tokens.data() + offset, chunk, offset, expected_gen)) {
            return false;
          }
          if (offset + chunk == target_len) {
            if (!ReadOutputLogitsSlice(sig, chunk - 1, 1, logits_scratch_)) return false;
            const auto t_lse = std::chrono::steady_clock::now();
            ComputeLogSoftmax(logits_scratch_.data(), vocab_size_, base_logprobs_);
            prof_.lse_us += ElapsedUs(t_lse);
          }
          offset += chunk;
          continue;
        }
        // Bulk-warm [offset .. target_len - 2] with non-logits prefill if available.
        const size_t bulk_len = remaining - 1;
        const int any_pf = ChooseAnyPrefillSig(bulk_len);
        if (any_pf >= 0) {
          const size_t chunk = std::min(bulk_len, static_cast<size_t>(main_sigs_[any_pf].seq_len));
          if (!RunPrefillAndCommit(any_pf, prefix_tokens.data() + offset, chunk, offset, expected_gen)) {
            return false;
          }
          offset += chunk;
          continue;
        }
      }

      // Single-token decode step.
      const bool is_last = (offset + 1 == target_len);
      if (!RunDecodeAndCommit(prefix_tokens[offset], offset, expected_gen, is_last ? &logits_scratch_ : nullptr)) {
        return false;
      }
      if (is_last) {
        const auto t_lse = std::chrono::steady_clock::now();
        ComputeLogSoftmax(logits_scratch_.data(), vocab_size_, base_logprobs_);
        prof_.lse_us += ElapsedUs(t_lse);
      }
      offset += 1;
    }
    return true;
  }

  // Score candidate tail tokens `seq[lcp .. seq.size()-1]` WITHOUT modifying `cached_tokens_[0..lcp-1]`.
  bool ScoreCandidateTailTransient(const std::vector<int32_t>& seq,
                                   size_t lcp,
                                   size_t span_end_tok,
                                   int64_t expected_gen,
                                   double& io_score,
                                   double* io_span_nll_sum,
                                   double* io_span_max_norm_nll) {
    // Token at `lcp` was already scored from `base_logprobs_`!
    // We need logits at positions `[lcp .. seq.size() - 2]` to predict `seq[lcp + 1 .. seq.size() - 1]`.
    const size_t tail_steps = seq.size() - lcp - 1;
    if (tail_steps == 0) return true;

    const int full_pf = ChoosePrefillSigForFullLogits(tail_steps);
    if (full_pf >= 0 && tail_steps <= static_cast<size_t>(main_sigs_[full_pf].seq_len)) {
      // Single-shot NPU prefill over the entire candidate tail! Never mutates KV cache at all!
      const auto& sig = main_sigs_[full_pf];
      if (!FillEmbeddingsInput(sig, seq.data() + lcp, tail_steps) ||
          !FillPosAndMaskInputs(sig, lcp, tail_steps) ||
          !RunSignature(sig, expected_gen)) {
        return false;
      }
      if (!ReadOutputLogits(sig, tail_steps, logits_scratch_)) return false;
      const auto t_lse = std::chrono::steady_clock::now();
      for (size_t k = 0; k < tail_steps; ++k) {
        const size_t target_idx = lcp + k + 1;
        const float* row = logits_scratch_.data() + k * static_cast<size_t>(vocab_size_);
        const double lp = LogSoftmaxAt(row, vocab_size_, seq[target_idx]);
        io_score += lp;
        if (io_span_nll_sum && io_span_max_norm_nll && target_idx < span_end_tok) {
          const double nll = std::max(0.0, -lp);
          *io_span_nll_sum += nll;
          const double norm = NormalizeTokenSurprisal(nll, seq[target_idx]);
          if (norm > *io_span_max_norm_nll) *io_span_max_norm_nll = norm;
        }
      }
      prof_.lse_us += ElapsedUs(t_lse);
      return true;
    }

    // Step through `decode` transiently writing only to slots `>= lcp` (`cached_tokens_` stays at `lcp`!).
    for (size_t k = 0; k < tail_steps; ++k) {
      if (IsCancelled(expected_gen)) return false;
      const size_t pos = lcp + k;
      const size_t target_idx = pos + 1;
      const bool need_scatter = (k + 1 < tail_steps);
      if (!RunDecodeTransient(seq[pos], pos, expected_gen, logits_scratch_, nullptr, need_scatter)) {
        return false;
      }
      const auto t_lse = std::chrono::steady_clock::now();
      const double lp = LogSoftmaxAt(logits_scratch_.data(), vocab_size_, seq[target_idx]);
      prof_.lse_us += ElapsedUs(t_lse);
      io_score += lp;
      if (io_span_nll_sum && io_span_max_norm_nll && target_idx < span_end_tok) {
        const double nll = std::max(0.0, -lp);
        *io_span_nll_sum += nll;
        const double norm = NormalizeTokenSurprisal(nll, seq[target_idx]);
        if (norm > *io_span_max_norm_nll) *io_span_max_norm_nll = norm;
      }
    }
    return true;
  }

  bool ScorePackedCandidateBatch(const std::vector<size_t>& batch,
                                 size_t total_valid,
                                 const std::vector<std::vector<int32_t>>& tokenized,
                                 size_t lcp,
                                 const std::vector<size_t>& span_end_toks,
                                 bool with_span_stats,
                                 int64_t expected_gen,
                                 std::vector<double>& scores,
                                 std::vector<double>& span_nll_sums,
                                 std::vector<double>& span_max_norm_nlls) {
    const int pf_idx = ChoosePackedPrefillSig(total_valid);
    if (pf_idx < 0) return false;
    const auto& sig = main_sigs_[pf_idx];

    std::vector<int32_t> slot_tokens(total_valid);
    std::vector<int32_t> slot_pos(total_valid);
    std::vector<int32_t> slot_group_start(total_valid);
    std::vector<size_t> group_starts(batch.size());
    size_t cursor = 0;
    for (size_t bi = 0; bi < batch.size(); ++bi) {
      const auto& seq = tokenized[batch[bi]];
      const size_t tail_steps = seq.size() - lcp - 1;
      group_starts[bi] = cursor;
      for (size_t k = 0; k < tail_steps; ++k) {
        slot_tokens[cursor + k] = seq[lcp + k];
        slot_pos[cursor + k] = static_cast<int32_t>(lcp + k);
        slot_group_start[cursor + k] = static_cast<int32_t>(cursor);
      }
      cursor += tail_steps;
    }

    if (!RunPackedTransientPrefill(sig, slot_tokens.data(), slot_pos.data(),
                                   slot_group_start.data(), total_valid, lcp,
                                   expected_gen)) {
      return false;
    }
    if (!ReadOutputLogits(sig, total_valid, logits_scratch_)) return false;

    const auto t_lse = std::chrono::steady_clock::now();
    for (size_t bi = 0; bi < batch.size(); ++bi) {
      const size_t idx = batch[bi];
      const auto& seq = tokenized[idx];
      const size_t tail_steps = seq.size() - lcp - 1;
      const size_t g_start = group_starts[bi];
      for (size_t k = 0; k < tail_steps; ++k) {
        const size_t target_idx = lcp + k + 1;
        const float* row = logits_scratch_.data() + (g_start + k) * static_cast<size_t>(vocab_size_);
        const double lp = LogSoftmaxAt(row, vocab_size_, seq[target_idx]);
        scores[idx] += lp;
        if (with_span_stats && target_idx < span_end_toks[idx]) {
          const double nll = std::max(0.0, -lp);
          span_nll_sums[idx] += nll;
          const double norm = NormalizeTokenSurprisal(nll, seq[target_idx]);
          if (norm > span_max_norm_nlls[idx]) span_max_norm_nlls[idx] = norm;
        }
      }
    }
    prof_.lse_us += ElapsedUs(t_lse);
    return true;
  }

  bool ScoreCandidatesInternal(const std::string& prefix,
                               const std::string& beam_prefix,
                               const std::vector<std::string>& tails,
                               const std::vector<std::string>& opt_texts,
                               bool with_span_stats,
                               int64_t expected_gen,
                               std::vector<double>& out_values,
                               StepProf* out_prof = nullptr) {
    std::lock_guard<std::mutex> lock(mu_);
    out_values.clear();
    if (!loaded_ || IsCancelled(expected_gen)) return false;

    const size_t n_cands = tails.size();
    if (n_cands == 0 || (with_span_stats && opt_texts.size() != n_cands)) {
      return true;
    }

    const std::vector<int32_t> bp_tokens =
        with_span_stats ? tokenizer_.Encode(beam_prefix) : std::vector<int32_t>{};

    std::vector<std::vector<int32_t>> tokenized(n_cands);
    std::vector<size_t> span_end_toks(n_cands, 0);
    std::vector<int32_t> opt_char_lens(n_cands, 1);
    size_t max_len = 0;
    size_t min_len = std::numeric_limits<size_t>::max();

    for (size_t i = 0; i < n_cands; ++i) {
      tokenized[i] = tokenizer_.Encode(prefix + tails[i]);
      max_len = std::max(max_len, tokenized[i].size());
      min_len = std::min(min_len, tokenized[i].size());
      if (with_span_stats) {
        const auto left_opt = tokenizer_.Encode(beam_prefix + opt_texts[i]);
        span_end_toks[i] = std::min(tokenized[i].size(), left_opt.size());
        opt_char_lens[i] = std::max<int32_t>(1, CountUtf8Codepoints(opt_texts[i]));
      }
    }

    if (max_len == 0) {
      out_values.assign(with_span_stats ? (n_cands + 3) : n_cands, 0.0);
      if (with_span_stats) out_values[n_cands + 2] = -1.0;
      return true;
    }

    const size_t max_tokens = MaxSafePromptTokens();
    bool left_clipped = false;
    if (max_len > max_tokens) {
      left_clipped = true;
      min_len = std::numeric_limits<size_t>::max();
      for (size_t i = 0; i < n_cands; ++i) {
        auto& seq = tokenized[i];
        if (seq.size() > max_tokens) {
          const size_t drop = seq.size() - max_tokens;
          seq.erase(seq.begin(), seq.begin() + static_cast<std::ptrdiff_t>(drop));
          span_end_toks[i] = (span_end_toks[i] > drop) ? (span_end_toks[i] - drop) : seq.size();
        }
        min_len = std::min(min_len, seq.size());
      }
    }

    const size_t raw_lcp = ComputeLcp(tokenized, min_len);
    size_t lcp = (min_len > 1) ? std::min(raw_lcp, min_len - 1) : 0;
    if (with_span_stats && !left_clipped && !bp_tokens.empty() && bp_tokens.size() < min_len) {
      const size_t bp_match = CommonPrefixLen(bp_tokens, tokenized[0], bp_tokens.size());
      if (bp_match == bp_tokens.size() && bp_match < lcp) {
        lcp = bp_match;
      }
    }

    ActiveGenGuard gen_guard(this, expected_gen);
    prof_ = {};

    std::vector<double> scores(n_cands, 0.0);
    std::vector<double> span_nll_sums(n_cands, 0.0);
    std::vector<double> span_max_norm_nlls(n_cands, 0.0);

    if (lcp == 0) {
      // No shared prefix: score each sequence transiently from pos 0.
      cached_tokens_.clear();
      base_logprobs_.clear();
      for (size_t i = 0; i < n_cands; ++i) {
        if (IsCancelled(expected_gen)) return false;
        const auto& seq = tokenized[i];
        if (seq.size() <= 1) continue;
        if (!ScoreCandidateTailTransient(
                seq, 0, span_end_toks[i], expected_gen, scores[i],
                with_span_stats ? &span_nll_sums[i] : nullptr,
                with_span_stats ? &span_max_norm_nlls[i] : nullptr)) {
          return false;
        }
      }
    } else {
      std::vector<int32_t> lcp_tokens(tokenized[0].begin(),
                                      tokenized[0].begin() + static_cast<std::ptrdiff_t>(lcp));
      if (!EnsureWarmPrefix(lcp_tokens, expected_gen)) {
        return false;
      }

      const int max_pf_idx = FindMaxPackedPrefillSig();
      const size_t max_pf_len = (max_pf_idx >= 0) ? static_cast<size_t>(main_sigs_[max_pf_idx].seq_len) : 0;
      std::vector<size_t> packable;
      if (max_pf_len >= 2) packable.reserve(n_cands);

      for (size_t i = 0; i < n_cands; ++i) {
        if (IsCancelled(expected_gen)) return false;
        const auto& seq = tokenized[i];
        if (seq.size() <= lcp) {
          scores[i] = 0.0;
          continue;
        }
        // Step 1: 1st diverging token in O(1) from warmed `base_logprobs_`.
        const int32_t first_tok = seq[lcp];
        const double first_lp =
            (first_tok >= 0 && static_cast<size_t>(first_tok) < base_logprobs_.size())
                ? static_cast<double>(base_logprobs_[static_cast<size_t>(first_tok)])
                : -1e9;
        scores[i] = first_lp;
        if (with_span_stats && lcp < span_end_toks[i]) {
          const double nll = std::max(0.0, -first_lp);
          span_nll_sums[i] += nll;
          const double norm = NormalizeTokenSurprisal(nll, first_tok);
          if (norm > span_max_norm_nlls[i]) span_max_norm_nlls[i] = norm;
        }
        // Step 2: Queue remaining tail tokens for Tree-Attention packed prefill (or run serial if oversized).
        if (seq.size() - lcp > 1) {
          const size_t tail_steps = seq.size() - lcp - 1;
          if (max_pf_len >= 2 && tail_steps <= max_pf_len) {
            packable.push_back(i);
          } else {
            if (!ScoreCandidateTailTransient(
                    seq, lcp, span_end_toks[i], expected_gen, scores[i],
                    with_span_stats ? &span_nll_sums[i] : nullptr,
                    with_span_stats ? &span_max_norm_nlls[i] : nullptr)) {
              return false;
            }
          }
        }
      }

      if (!packable.empty()) {
        std::vector<uint8_t> used(packable.size(), 0);
        std::vector<size_t> batch;
        for (size_t a = 0; a < packable.size(); ++a) {
          if (used[a]) continue;
          if (IsCancelled(expected_gen)) return false;
          batch.clear();
          size_t batch_toks = 0;
          for (size_t b = a; b < packable.size(); ++b) {
            if (used[b]) continue;
            const size_t idx = packable[b];
            const size_t ts = tokenized[idx].size() - lcp - 1;
            if (batch_toks + ts <= max_pf_len) {
              used[b] = 1;
              batch.push_back(idx);
              batch_toks += ts;
              if (batch_toks == max_pf_len) break;
            }
          }
          const int chosen_pf = ChoosePackedPrefillSig(batch_toks);
          const bool worth_packing =
              batch.size() >= 2 &&
              chosen_pf >= 0 &&
              batch_toks >= MinPrefillWorth(main_sigs_[chosen_pf]);
          if (!worth_packing) {
            for (size_t idx : batch) {
              if (!ScoreCandidateTailTransient(
                      tokenized[idx], lcp, span_end_toks[idx], expected_gen, scores[idx],
                      with_span_stats ? &span_nll_sums[idx] : nullptr,
                      with_span_stats ? &span_max_norm_nlls[idx] : nullptr)) {
                return false;
              }
            }
          } else {
            if (!ScorePackedCandidateBatch(
                    batch, batch_toks, tokenized, lcp, span_end_toks, with_span_stats,
                    expected_gen, scores, span_nll_sums, span_max_norm_nlls)) {
              return false;
            }
          }
        }
      }
    }

    if (!with_span_stats) {
      out_values = std::move(scores);
      if (out_prof) *out_prof = prof_;
      return true;
    }

    size_t best_idx = 0;
    for (size_t i = 1; i < scores.size(); ++i) {
      if (scores[i] > scores[best_idx]) best_idx = i;
    }
    const double best_mean_nll =
        left_clipped ? 0.0 : (span_nll_sums[best_idx] / static_cast<double>(opt_char_lens[best_idx]));
    const double best_max_norm_nll = left_clipped ? 0.0 : span_max_norm_nlls[best_idx];
    const bool lcp_aligned_to_bp =
        !left_clipped && !bp_tokens.empty() && lcp == bp_tokens.size() &&
        CommonPrefixLen(bp_tokens, tokenized[0], bp_tokens.size()) == bp_tokens.size();
    const double aligned_bp_lcp = lcp_aligned_to_bp ? static_cast<double>(lcp) : -1.0;

    out_values.reserve(n_cands + 3);
    out_values.insert(out_values.end(), scores.begin(), scores.end());
    out_values.push_back(best_mean_nll);
    out_values.push_back(best_max_norm_nll);
    out_values.push_back(aligned_bp_lcp);
    if (out_prof) *out_prof = prof_;
    return true;
  }

  // ---- Math & UTF-8 helpers (matching openjev_jni.cpp bit-for-bit) ----
  static int32_t CountUtf8Codepoints(const std::string& s) {
    int32_t count = 0;
    for (unsigned char c : s) {
      if ((c & 0xC0u) != 0x80u) ++count;
    }
    return count;
  }

  static int32_t CountCjkCharsUtf8(const std::string& s) {
    int32_t count = 0;
    size_t i = 0;
    const size_t len = s.size();
    while (i < len) {
      const unsigned char b0 = static_cast<unsigned char>(s[i]);
      uint32_t cp = 0;
      size_t adv = 1;
      if (b0 < 0x80u) {
        cp = b0;
      } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < len) {
        cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
        adv = 2;
      } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < len) {
        cp = ((b0 & 0x0Fu) << 12) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
        adv = 3;
      } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < len) {
        cp = ((b0 & 0x07u) << 18) |
             ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
             ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
             (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
        adv = 4;
      }
      if ((cp >= 0x4E00u && cp <= 0x9FFFu) || (cp >= 0x3400u && cp <= 0x4DBFu)) {
        ++count;
      }
      i += adv;
    }
    return count;
  }

  double NormalizeTokenSurprisal(double nll, int32_t tok) const {
    if (tok < 0 || nll <= 0.0) return std::max(0.0, nll);
    const std::string& bytes = tokenizer_.TokenBytes(tok);
    if (bytes.empty()) return nll;
    const int32_t cjk = CountCjkCharsUtf8(bytes);
    return (cjk > 1) ? (nll / static_cast<double>(cjk)) : nll;
  }

  static double ComputeLogSumExp(const float* logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) return 0.0;
    float max_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
      if (logits[i] > max_val) max_val = logits[i];
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
      sum_exp += static_cast<double>(std::exp(logits[i] - max_val));
    }
    return static_cast<double>(max_val) + std::log(sum_exp > 0.0 ? sum_exp : 1.0);
  }

  static void ComputeLogSoftmax(const float* logits, int32_t n_vocab, std::vector<float>& out_lp) {
    out_lp.resize(static_cast<size_t>(n_vocab));
    if (!logits || n_vocab <= 0) return;
    const double log_z = ComputeLogSumExp(logits, n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
      out_lp[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(logits[i]) - log_z);
    }
  }

  static double LogSoftmaxAt(const float* logits, int32_t n_vocab, int32_t target) {
    if (!logits || target < 0 || target >= n_vocab) return -1e9;
    const double log_z = ComputeLogSumExp(logits, n_vocab);
    return static_cast<double>(logits[target]) - log_z;
  }

  static size_t CommonPrefixLen(const std::vector<int32_t>& a,
                                const std::vector<int32_t>& b,
                                size_t max_len) {
    const size_t limit = std::min({a.size(), b.size(), max_len});
    size_t n = 0;
    while (n < limit && a[n] == b[n]) ++n;
    return n;
  }

  static size_t ComputeLcp(const std::vector<std::vector<int32_t>>& seqs, size_t cur_min_len) {
    if (seqs.empty()) return 0;
    size_t lcp = 0;
    while (lcp < cur_min_len) {
      const int32_t t0 = seqs[0][lcp];
      bool same = true;
      for (size_t i = 1; i < seqs.size(); ++i) {
        if (seqs[i][lcp] != t0) {
          same = false;
          break;
        }
      }
      if (!same) break;
      ++lcp;
    }
    return lcp;
  }

  void DestroySignatureBuffers(std::vector<SignatureInfo>& sigs) {
    for (auto& sig : sigs) {
      for (size_t i = 0; i < sig.input_buffers.size(); ++i) {
        if (sig.input_buffers[i] && i < sig.owns_input_buffer.size() && sig.owns_input_buffer[i]) {
          api_.DestroyTensorBuffer(sig.input_buffers[i]);
        }
      }
      for (auto b : sig.output_buffers) {
        if (b) api_.DestroyTensorBuffer(b);
      }
      sig.input_buffers.clear();
      sig.output_buffers.clear();
      sig.owns_input_buffer.clear();
    }
    sigs.clear();
  }

  void ReleaseLocked() {
    loaded_ = false;
    cached_tokens_.clear();
    base_logprobs_.clear();
    logits_scratch_.clear();
    logits_scratch_.shrink_to_fit();
    prof_ = {};
    rope_cos_.clear();
    rope_sin_.clear();

    if (api_.dl_handle != nullptr) {
      DestroySignatureBuffers(main_sigs_);
      DestroySignatureBuffers(emb_sigs_);
      for (auto b : kv_cache_k_bufs_) if (b) api_.DestroyTensorBuffer(b);
      for (auto b : kv_cache_v_bufs_) if (b) api_.DestroyTensorBuffer(b);
      kv_cache_k_bufs_.clear();
      kv_cache_v_bufs_.clear();

      if (emb_compiled_) { api_.DestroyCompiledModel(emb_compiled_); emb_compiled_ = nullptr; }
      if (emb_model_) { api_.DestroyModel(emb_model_); emb_model_ = nullptr; }
      for (auto& slot : main_models_) {
        if (slot.compiled) { api_.DestroyCompiledModel(slot.compiled); slot.compiled = nullptr; }
        if (slot.model) { api_.DestroyModel(slot.model); slot.model = nullptr; }
      }
      main_models_.clear();
      if (env_) { api_.DestroyEnvironment(env_); env_ = nullptr; }
    }
    main_model_paths_.clear();
    is_split_model_ = false;
    total_load_ms_ = 0;
    decode_sig_index_ = -1;
    prefill_sig_indices_.clear();
    emb_decode_sig_ = -1;
    emb_prefill_sigs_.clear();
    num_layers_ = 0;
    cache_length_ = 0;
    vocab_size_ = 0;
    hidden_size_ = 0;
    head_dim_ = 0;
  }

  mutable std::mutex mu_;
  std::atomic<int64_t> cancel_gen_{0};
  std::atomic<int64_t> active_expected_gen_{0};
  std::atomic<bool> in_flight_{false};

  bool loaded_ = false;
  litert::LiteRtApi api_;
  litert::LiteRtEnvironment env_ = nullptr;

  std::vector<std::string> main_model_paths_;
  bool is_split_model_ = false;
  int64_t total_load_ms_ = 0;
  std::string embedder_model_path_;
  std::string aux_model_path_;
  std::string tokenizer_path_;
  std::string config_path_;

  QwenBpeTokenizer tokenizer_;

  std::vector<ModelSlot> main_models_;
  std::vector<SignatureInfo> main_sigs_;
  int decode_sig_index_ = -1;
  std::vector<int> prefill_sig_indices_;

  litert::LiteRtModel emb_model_ = nullptr;
  litert::LiteRtCompiledModel emb_compiled_ = nullptr;
  std::vector<SignatureInfo> emb_sigs_;
  int emb_decode_sig_ = -1;
  std::unordered_map<int32_t, int> emb_prefill_sigs_;

  int32_t num_layers_ = 0;
  int32_t cache_length_ = 0;
  int32_t vocab_size_ = 0;
  int32_t hidden_size_ = 0;
  int32_t head_dim_ = 0;

  std::vector<KvLayerMeta> kv_meta_;
  std::vector<litert::LiteRtTensorBuffer> kv_cache_k_bufs_;
  std::vector<litert::LiteRtTensorBuffer> kv_cache_v_bufs_;

  std::vector<float> rope_cos_;
  std::vector<float> rope_sin_;

  // Persistent warm prefix KV cache state (positions [0 .. cached_tokens_.size() - 1]).
  std::vector<int32_t> cached_tokens_;
  std::vector<float> base_logprobs_;
  std::vector<float> logits_scratch_;
  StepProf prof_{};
};

}  // namespace npu
}  // namespace voidinput
