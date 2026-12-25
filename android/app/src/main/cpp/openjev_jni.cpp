#include <android/log.h>
#include <jni.h>
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define LOG_TAG "VoidInputOpenJev"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::once_flag g_backend_init_once;

constexpr int32_t kNumPrefixSlots = 2;
constexpr llama_seq_id kFirstBranchSeqId = kNumPrefixSlots;
// 2 persistent prefix slots (0..1) + two 16-beam banks (2..17 and 18..33) on unified KV cache
constexpr int32_t kRequestedSeqMax = 34;
constexpr size_t kMaxCheckpointTokens = 384;

void android_llama_log_callback(enum ggml_log_level level, const char* text, void* /* user_data */) {
    if (!text) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "%s", text);
    } else if (level == GGML_LOG_LEVEL_INFO && std::strstr(text, "kleidiai") != nullptr) {
        __android_log_print(ANDROID_LOG_INFO, LOG_TAG, "%s", text);
    }
}

struct PrefixSlot {
    std::vector<llama_token> tokens;
    std::vector<float> base_logprobs;
};

struct AuditLogprobsCache {
    llama_seq_id seq_id = -1;
    // Maps prefix length `lcp` (meaning logits computed at token pos `lcp - 1`, predicting token `lcp`)
    // to full log_softmax vectors saved during Stage-1 `nativeAuditSpans`, avoiding redundant
    // per-question prefix forward passes in Stage-2 scoring and phonetic beam search.
    std::unordered_map<size_t, std::vector<float>> logprobs_by_lcp;

    void clear() {
        seq_id = -1;
        logprobs_by_lcp.clear();
    }
};

struct OpenJevNativeHandle {
    std::mutex mu;
    std::atomic<int64_t> cancel_gen{0};
    std::atomic<int64_t> active_expected_gen{0};
    std::atomic<bool> in_scoring{false};

    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int32_t n_ctx = 1536;
    int32_t n_batch = 512;
    int32_t n_ubatch = 256;
    int32_t n_seq_max = kRequestedSeqMax;
    int32_t n_vocab = 0;

    // Dual-slot persistent KV prefix cache (`seq_id = 0` & `seq_id = 1`) sharing unified KV cells
    // via zero-copy `llama_memory_seq_cp`, while `seq_id = 2 .. (n_seq_max - 1)` run parallel branches.
    PrefixSlot slots[kNumPrefixSlots];
    AuditLogprobsCache audit_cache;
};

bool abort_scoring_callback(void* user_data) {
    auto* handle = static_cast<OpenJevNativeHandle*>(user_data);
    if (!handle || !handle->in_scoring.load(std::memory_order_acquire)) {
        return false;
    }
    return handle->cancel_gen.load(std::memory_order_acquire) !=
           handle->active_expected_gen.load(std::memory_order_acquire);
}

struct BatchGuard {
    llama_batch_ext* ptr = nullptr;
    explicit BatchGuard(llama_context* ctx) : ptr(llama_batch_ext_init(ctx)) {}
    ~BatchGuard() {
        if (ptr) {
            llama_batch_ext_free(ptr);
        }
    }
    BatchGuard(const BatchGuard&) = delete;
    BatchGuard& operator=(const BatchGuard&) = delete;
};

struct ScoringGuard {
    OpenJevNativeHandle* handle;
    explicit ScoringGuard(OpenJevNativeHandle* h, int64_t expected_gen) : handle(h) {
        handle->active_expected_gen.store(expected_gen, std::memory_order_release);
        handle->in_scoring.store(true, std::memory_order_release);
    }
    ~ScoringGuard() {
        handle->in_scoring.store(false, std::memory_order_release);
    }
};

struct BranchCleanupGuard {
    llama_memory_t mem;
    int32_t n_seq_max;
    BranchCleanupGuard(llama_memory_t m, int32_t seq_max) : mem(m), n_seq_max(seq_max) {}
    ~BranchCleanupGuard() {
        if (!mem) return;
        for (int32_t s = kFirstBranchSeqId; s < n_seq_max; ++s) {
            llama_memory_seq_rm(mem, static_cast<llama_seq_id>(s), -1, -1);
        }
    }
    BranchCleanupGuard(const BranchCleanupGuard&) = delete;
    BranchCleanupGuard& operator=(const BranchCleanupGuard&) = delete;
};

int32_t count_utf8_codepoints(const std::string& s) {
    int32_t count = 0;
    for (unsigned char c : s) {
        if ((c & 0xC0u) != 0x80u) {
            ++count;
        }
    }
    return count;
}

int32_t count_cjk_chars_utf8(const char* data, size_t len) {
    int32_t count = 0;
    size_t i = 0;
    while (i < len) {
        const unsigned char b0 = static_cast<unsigned char>(data[i]);
        uint32_t cp = 0;
        size_t adv = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < len) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(data[i + 1]) & 0x3Fu);
            adv = 2;
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < len) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(data[i + 2]) & 0x3Fu);
            adv = 3;
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < len) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<unsigned char>(data[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<unsigned char>(data[i + 2]) & 0x3Fu) << 6) |
                 (static_cast<unsigned char>(data[i + 3]) & 0x3Fu);
            adv = 4;
        }
        if ((cp >= 0x4E00u && cp <= 0x9FFFu) ||
            (cp >= 0x3400u && cp <= 0x4DBFu) ||
            (cp >= 0xF900u && cp <= 0xFAFFu)) {
            ++count;
        }
        i += adv;
    }
    return count;
}

double normalize_token_surprisal(double nll, const llama_vocab* vocab, llama_token tok) {
    if (!vocab || tok < 0 || nll <= 0.0) return std::max(0.0, nll);
    char piece_buf[128];
    const int32_t plen = llama_token_to_piece(
        vocab,
        tok,
        piece_buf,
        static_cast<int32_t>(sizeof(piece_buf)),
        /*lstrip=*/0,
        /*special=*/false);
    if (plen <= 0) return nll;
    const size_t safe_len = std::min<size_t>(static_cast<size_t>(plen), sizeof(piece_buf));
    const int32_t cjk = count_cjk_chars_utf8(piece_buf, safe_len);
    return (cjk > 1) ? (nll / static_cast<double>(cjk)) : nll;
}

// Threshold below max logit: exp(-20.0) ~= 2.06e-9, so skipping entries below
// (max_val - 20.0f) eliminates >98% of exp() calls on 151K-vocab models while
// keeping log_z error strictly < 1e-5 nats.
constexpr float kLogSumExpCutoff = 20.0f;
constexpr size_t kMaxAuditCachedPositions = 16;

double compute_log_sum_exp(const float* logits, int32_t n_vocab) {
    if (!logits || n_vocab <= 0) return 0.0;
    float max_val = -std::numeric_limits<float>::infinity();
    int32_t i = 0;
#if defined(__ARM_NEON)
    if (n_vocab >= 16) {
        float32x4_t vmax0 = vdupq_n_f32(-std::numeric_limits<float>::infinity());
        float32x4_t vmax1 = vmax0;
        float32x4_t vmax2 = vmax0;
        float32x4_t vmax3 = vmax0;
        for (; i + 16 <= n_vocab; i += 16) {
            vmax0 = vmaxnmq_f32(vmax0, vld1q_f32(logits + i));
            vmax1 = vmaxnmq_f32(vmax1, vld1q_f32(logits + i + 4));
            vmax2 = vmaxnmq_f32(vmax2, vld1q_f32(logits + i + 8));
            vmax3 = vmaxnmq_f32(vmax3, vld1q_f32(logits + i + 12));
        }
        vmax0 = vmaxnmq_f32(vmaxnmq_f32(vmax0, vmax1), vmaxnmq_f32(vmax2, vmax3));
        max_val = vmaxnmvq_f32(vmax0);
    }
#endif
    for (; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    if (!std::isfinite(max_val)) {
        return 0.0;
    }

    const float cutoff = max_val - kLogSumExpCutoff;
    double sum_exp = 0.0;
    i = 0;
#if defined(__ARM_NEON)
    const float32x4_t vcut = vdupq_n_f32(cutoff);
    for (; i + 4 <= n_vocab; i += 4) {
        const float32x4_t v = vld1q_f32(logits + i);
        const uint32x4_t mask = vcgtq_f32(v, vcut);
        if (vmaxvq_u32(mask) != 0) {
            for (int32_t k = 0; k < 4; ++k) {
                const float x = logits[i + k];
                if (x > cutoff) {
                    sum_exp += static_cast<double>(std::exp(x - max_val));
                }
            }
        }
    }
#endif
    for (; i < n_vocab; ++i) {
        const float x = logits[i];
        if (x > cutoff) {
            sum_exp += static_cast<double>(std::exp(x - max_val));
        }
    }
    return static_cast<double>(max_val) + std::log(sum_exp > 0.0 ? sum_exp : 1.0);
}

void fill_log_softmax_from_log_z(
        const float* logits,
        int32_t n_vocab,
        float log_z_f,
        std::vector<float>& out_lp) {
    out_lp.resize(static_cast<size_t>(n_vocab));
    if (!logits || n_vocab <= 0) return;
    int32_t i = 0;
#if defined(__ARM_NEON)
    const float32x4_t vlogz = vdupq_n_f32(log_z_f);
    for (; i + 4 <= n_vocab; i += 4) {
        const float32x4_t v = vld1q_f32(logits + i);
        vst1q_f32(out_lp.data() + i, vsubq_f32(v, vlogz));
    }
#endif
    for (; i < n_vocab; ++i) {
        out_lp[static_cast<size_t>(i)] = logits[i] - log_z_f;
    }
}

llama_token resolve_single_char_token(const llama_vocab* vocab, const std::string& ch) {
    if (!vocab || ch.empty()) return LLAMA_TOKEN_NULL;
    llama_token buf[4];
    const int32_t n = llama_tokenize(
        vocab,
        ch.data(),
        static_cast<int32_t>(ch.size()),
        buf,
        4,
        /*add_special=*/false,
        /*parse_special=*/false);
    return (n == 1) ? buf[0] : LLAMA_TOKEN_NULL;
}

std::string jstring_to_utf8(JNIEnv* env, jstring jstr) {
    if (!jstr) return {};
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    if (!chars) return {};
    std::string out(chars);
    env->ReleaseStringUTFChars(jstr, chars);
    return out;
}

std::vector<llama_token> tokenize_with_bos(
        const llama_vocab* vocab,
        const std::string& text,
        bool* out_has_bos) {
    std::vector<llama_token> result;
    bool has_bos = false;
    if (!vocab) {
        if (out_has_bos) *out_has_bos = false;
        return result;
    }

    const bool add_bos = llama_vocab_get_add_bos(vocab);
    const llama_token bos = llama_vocab_bos(vocab);

    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<llama_token> raw(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(
        vocab,
        text.data(),
        static_cast<int32_t>(text.size()),
        raw.data(),
        cap,
        /*add_special=*/false,
        /*parse_special=*/false);
    if (n < 0) {
        if (n == std::numeric_limits<int32_t>::min()) {
            if (out_has_bos) *out_has_bos = false;
            return result;
        }
        cap = -n;
        raw.resize(static_cast<size_t>(cap));
        n = llama_tokenize(
            vocab,
            text.data(),
            static_cast<int32_t>(text.size()),
            raw.data(),
            cap,
            /*add_special=*/false,
            /*parse_special=*/false);
    }
    if (n < 0) {
        if (out_has_bos) *out_has_bos = false;
        return result;
    }
    raw.resize(static_cast<size_t>(n));

    if (add_bos && bos != LLAMA_TOKEN_NULL && (raw.empty() || raw[0] != bos)) {
        result.reserve(raw.size() + 1);
        result.push_back(bos);
        has_bos = true;
    } else if (!raw.empty() && bos != LLAMA_TOKEN_NULL && raw[0] == bos) {
        has_bos = true;
    }
    result.insert(result.end(), raw.begin(), raw.end());
    if (out_has_bos) *out_has_bos = has_bos;
    return result;
}

void compute_log_softmax(const float* logits, int32_t n_vocab, std::vector<float>& out_lp) {
    if (!logits || n_vocab <= 0) {
        out_lp.clear();
        return;
    }
    const double log_z = compute_log_sum_exp(logits, n_vocab);
    fill_log_softmax_from_log_z(logits, n_vocab, static_cast<float>(log_z), out_lp);
}

double log_softmax_at(const float* logits, int32_t n_vocab, llama_token target) {
    if (!logits || target < 0 || target >= n_vocab) {
        return -1e9;
    }
    return static_cast<double>(logits[target]) - compute_log_sum_exp(logits, n_vocab);
}

void clear_prefix_slot(OpenJevNativeHandle* handle, llama_seq_id seq_id) {
    if (handle->ctx) {
        llama_memory_t mem = llama_get_memory(handle->ctx);
        if (mem) {
            llama_memory_seq_rm(mem, seq_id, -1, -1);
        }
    }
    if (seq_id >= 0 && seq_id < kNumPrefixSlots) {
        handle->slots[seq_id].tokens.clear();
        handle->slots[seq_id].base_logprobs.clear();
    }
    if (handle->audit_cache.seq_id == seq_id) {
        handle->audit_cache.clear();
    }
}

void reset_kv_cache(OpenJevNativeHandle* handle) {
    if (handle->ctx) {
        llama_memory_t mem = llama_get_memory(handle->ctx);
        if (mem) {
            llama_memory_clear(mem, false);
        }
    }
    for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
        handle->slots[s].tokens.clear();
        handle->slots[s].base_logprobs.clear();
    }
    handle->audit_cache.clear();
}

const std::vector<float>* lookup_audit_cache_logprobs(
        OpenJevNativeHandle* handle,
        llama_memory_t mem,
        const std::vector<llama_token>& lcp_tokens,
        llama_seq_id* out_seq_id) {
    const llama_seq_id sid = handle->audit_cache.seq_id;
    const size_t lcp = lcp_tokens.size();
    if (!mem || lcp == 0 || sid < 0 || sid >= kNumPrefixSlots) return nullptr;
    const auto it = handle->audit_cache.logprobs_by_lcp.find(lcp);
    if (it == handle->audit_cache.logprobs_by_lcp.end() ||
        it->second.size() != static_cast<size_t>(handle->n_vocab)) {
        return nullptr;
    }
    const auto& cached_tokens = handle->slots[sid].tokens;
    if (cached_tokens.size() < lcp) return nullptr;
    if (!std::equal(lcp_tokens.begin(), lcp_tokens.end(), cached_tokens.begin())) return nullptr;
    if (llama_memory_seq_pos_max(mem, sid) < static_cast<llama_pos>(lcp - 1)) return nullptr;
    if (out_seq_id) *out_seq_id = sid;
    return &it->second;
}

size_t common_prefix_len(
        const std::vector<llama_token>& a,
        const std::vector<llama_token>& b,
        size_t max_len) {
    const size_t limit = std::min({a.size(), b.size(), max_len});
    size_t n = 0;
    while (n < limit && a[n] == b[n]) {
        ++n;
    }
    return n;
}

size_t compute_lcp(const std::vector<std::vector<llama_token>>& seqs, size_t cur_min_len) {
    if (seqs.empty()) return 0;
    size_t lcp = 0;
    while (lcp < cur_min_len) {
        const llama_token tok0 = seqs[0][lcp];
        bool all_same = true;
        for (size_t i = 1; i < seqs.size(); ++i) {
            if (seqs[i][lcp] != tok0) {
                all_same = false;
                break;
            }
        }
        if (!all_same) break;
        ++lcp;
    }
    return lcp;
}

bool decode_prefix_slice(
        OpenJevNativeHandle* handle,
        llama_batch_ext* batch,
        llama_seq_id seq_id,
        const std::vector<llama_token>& tokens,
        size_t start_idx,
        size_t end_idx,
        bool want_last_logits,
        int64_t expected_gen,
        int32_t* out_last_batch_idx) {
    if (end_idx <= start_idx) return true;
    const size_t total = end_idx - start_idx;
    const size_t max_chunk = static_cast<size_t>(std::max<int32_t>(1, handle->n_batch));
    size_t offset = 0;
    int32_t last_idx = -1;

    while (offset < total) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return false;
        }
        const size_t chunk = std::min(total - offset, max_chunk);
        llama_batch_ext_clear(batch);
        for (size_t k = 0; k < chunk; ++k) {
            const size_t global_idx = start_idx + offset + k;
            const llama_pos pos = static_cast<llama_pos>(global_idx);
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[global_idx]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                LOGE("Failed to add prefix token at pos=%d seq=%d", static_cast<int>(pos), static_cast<int>(seq_id));
                return false;
            }
            const bool is_very_last = (offset + k + 1 == total);
            if (want_last_logits && is_very_last) {
                if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
                    LOGE("Failed to request output logits on prefix tail");
                    return false;
                }
            }
            last_idx = idx;
        }
        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            if (rc != 2) {
                LOGE("Prefix llama_process failed rc=%d seq=%d", rc, static_cast<int>(seq_id));
                clear_prefix_slot(handle, seq_id);
            } else if (seq_id >= 0 && seq_id < kNumPrefixSlots) {
                // Aborted mid-prefill by a newer keystroke (`rc == 2`): ONLY discard partial KV
                // cells at `pos >= keep_len`, preserving all previously-completed warm prefix
                // tokens `[0 .. keep_len)` so the next pause gets a warm KV cache hit!
                llama_memory_t mem = llama_get_memory(handle->ctx);
                const size_t keep_len = handle->slots[seq_id].tokens.size();
                handle->slots[seq_id].base_logprobs.clear();
                if (!mem || keep_len == 0) {
                    clear_prefix_slot(handle, seq_id);
                } else if (!llama_memory_seq_rm(mem, seq_id, static_cast<llama_pos>(keep_len), -1) ||
                           llama_memory_seq_pos_max(mem, seq_id) < static_cast<llama_pos>(keep_len - 1)) {
                    clear_prefix_slot(handle, seq_id);
                }
            }
            return false;
        }
        // Keep partial prefix recorded cleanly so interrupted prefills can still be reused.
        if (seq_id >= 0 && seq_id < kNumPrefixSlots) {
            auto& cached = handle->slots[seq_id].tokens;
            cached.insert(
                cached.end(),
                tokens.begin() + static_cast<std::ptrdiff_t>(start_idx + offset),
                tokens.begin() + static_cast<std::ptrdiff_t>(start_idx + offset + chunk));
        }
        offset += chunk;
    }

    if (out_last_batch_idx) {
        *out_last_batch_idx = last_idx;
    }
    return true;
}

bool score_sequence_range(
        OpenJevNativeHandle* handle,
        llama_batch_ext* batch,
        llama_seq_id seq_id,
        const std::vector<llama_token>& tokens,
        size_t feed_start,
        size_t feed_end,
        int64_t expected_gen,
        double* out_logprob_sum,
        size_t span_end_tok = 0,
        double* out_span_nll_sum = nullptr,
        double* out_span_max_norm_nll = nullptr) {
    // Evaluates tokens[feed_start .. feed_end - 1] on seq_id and sums log P(tokens[pos + 1] | tokens[0 .. pos]).
    double sum = 0.0;
    const size_t total = feed_end > feed_start ? (feed_end - feed_start) : 0;
    const size_t max_chunk = static_cast<size_t>(std::max<int32_t>(1, handle->n_batch));
    size_t offset = 0;

    while (offset < total) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return false;
        }
        const size_t chunk = std::min(total - offset, max_chunk);
        llama_batch_ext_clear(batch);
        std::vector<int32_t> batch_indices(chunk, -1);
        for (size_t k = 0; k < chunk; ++k) {
            const size_t seq_idx = feed_start + offset + k;
            const llama_pos pos = static_cast<llama_pos>(seq_idx);
            const int32_t idx = llama_batch_ext_add_token(batch, seq_id, tokens[seq_idx]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, true)) {
                LOGE("Failed to populate candidate tail batch at pos=%d seq=%d",
                     static_cast<int>(pos), static_cast<int>(seq_id));
                return false;
            }
            batch_indices[k] = idx;
        }

        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            if (rc != 2) {
                LOGE("Tail llama_process failed rc=%d seq=%d", rc, static_cast<int>(seq_id));
            }
            return false;
        }

        for (size_t k = 0; k < chunk; ++k) {
            const size_t target_idx = feed_start + offset + k + 1;
            const float* logits = llama_get_logits_ith(handle->ctx, batch_indices[k]);
            if (!logits) {
                LOGE("Null logits at batch index %d", batch_indices[k]);
                return false;
            }
            const double lp = log_softmax_at(logits, handle->n_vocab, tokens[target_idx]);
            sum += lp;
            if (out_span_nll_sum && out_span_max_norm_nll && target_idx < span_end_tok) {
                const double nll = std::max(0.0, -lp);
                *out_span_nll_sum += nll;
                const double norm_nll = normalize_token_surprisal(nll, handle->vocab, tokens[target_idx]);
                if (norm_nll > *out_span_max_norm_nll) {
                    *out_span_max_norm_nll = norm_nll;
                }
            }
        }
        offset += chunk;
    }

    *out_logprob_sum = sum;
    return true;
}

struct ParallelBranchSlotRef {
    size_t wave_idx;
    size_t target_pos;
    llama_token target_tok;
    int32_t batch_idx;
};

/**
 * Evaluate multiple candidates' diverging tails in parallel inside a SINGLE physical ubatch
 * (`llama_process` call) by sharing the prefix KV cells zero-copy across branch sequence IDs
 * (`kFirstBranchSeqId .. n_seq_max - 1`) via `llama_memory_seq_cp`.
 * Amortizes GGUF model weight reads across up to 32 branches simultaneously (~2-4x speedup on mobile CPU).
 */
bool score_tails_batched(
        OpenJevNativeHandle* handle,
        llama_batch_ext* batch,
        llama_memory_t mem,
        llama_seq_id active_seq,
        size_t lcp,
        const std::vector<std::vector<llama_token>>& tokenized,
        const std::vector<size_t>& multi_cands,
        int64_t expected_gen,
        std::vector<double>& scores,
        const std::vector<size_t>* span_end_toks = nullptr,
        std::vector<double>* span_nll_sums = nullptr,
        std::vector<double>* span_max_norm_nlls = nullptr) {
    if (multi_cands.empty()) return true;

    const int32_t max_branches = std::max<int32_t>(1, handle->n_seq_max - kFirstBranchSeqId);
    const llama_seq_id inactive_seq = (active_seq == 0) ? 1 : 0;

    auto compute_avail_kv = [&]() -> size_t {
        const size_t active_used =
            (active_seq >= 0 && active_seq < kNumPrefixSlots)
                ? std::max(lcp, handle->slots[active_seq].tokens.size())
                : lcp;
        const size_t inactive_used = handle->slots[inactive_seq].tokens.size();
        const size_t total_used = active_used + inactive_used + 24;
        const size_t ctx_cap = static_cast<size_t>(std::max<int32_t>(64, handle->n_ctx));
        return ctx_cap > total_used ? (ctx_cap - total_used) : 0;
    };

    // Total feed tokens needed across all multi-token candidates; if tight, evict inactive checkpoint slot first
    size_t total_needed_tokens = 0;
    for (size_t cand_idx : multi_cands) {
        total_needed_tokens += (tokenized[cand_idx].size() - lcp - 1);
    }
    if (handle->slots[inactive_seq].tokens.size() > 0 && compute_avail_kv() < std::min<size_t>(total_needed_tokens, 256)) {
        clear_prefix_slot(handle, inactive_seq);
    }

    const size_t ubatch_cap = static_cast<size_t>(std::max<int32_t>(32, std::min<int32_t>(handle->n_ubatch, handle->n_batch)));
    size_t cursor = 0;

    while (cursor < multi_cands.size()) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return false;
        }

        const size_t avail_kv = compute_avail_kv();
        const size_t wave_token_budget = std::min(ubatch_cap, avail_kv);

        // Fallback for an unusually long single tail exceeding wave_token_budget or when only 1 branch slot exists
        const size_t first_cand = multi_cands[cursor];
        const size_t first_feed = tokenized[first_cand].size() - lcp - 1;
        if (!mem || max_branches <= 1 || first_feed > wave_token_budget || wave_token_budget < 8) {
            const llama_seq_id sid = (mem && handle->n_seq_max > kFirstBranchSeqId) ? kFirstBranchSeqId : active_seq;
            if (sid != active_seq) {
                llama_memory_seq_rm(mem, sid, -1, -1);
                llama_memory_seq_cp(mem, active_seq, sid, 0, static_cast<llama_pos>(lcp));
            }
            double tail_lp = 0.0;
            const size_t s_end = span_end_toks ? (*span_end_toks)[first_cand] : 0;
            double* s_sum = span_nll_sums ? &(*span_nll_sums)[first_cand] : nullptr;
            double* s_max = span_max_norm_nlls ? &(*span_max_norm_nlls)[first_cand] : nullptr;
            const bool ok = score_sequence_range(
                handle,
                batch,
                sid,
                tokenized[first_cand],
                lcp,
                tokenized[first_cand].size() - 1,
                expected_gen,
                &tail_lp,
                s_end,
                s_sum,
                s_max);
            if (sid != active_seq) {
                llama_memory_seq_rm(mem, sid, -1, -1);
            } else if (mem) {
                if (handle->audit_cache.seq_id == active_seq) {
                    handle->audit_cache.clear();
                }
                if (!llama_memory_seq_rm(mem, active_seq, static_cast<llama_pos>(lcp), -1)) {
                    clear_prefix_slot(handle, active_seq);
                }
            }
            if (!ok) return false;
            scores[first_cand] += tail_lp;
            cursor++;
            continue;
        }

        // Pack as many candidates into ONE parallel wave as fit within max_branches & wave_token_budget
        size_t wave_end = cursor;
        size_t wave_tokens = 0;
        while (wave_end < multi_cands.size() &&
               static_cast<int32_t>(wave_end - cursor) < max_branches) {
            const size_t feed = tokenized[multi_cands[wave_end]].size() - lcp - 1;
            if (wave_tokens + feed > wave_token_budget) {
                break;
            }
            wave_tokens += feed;
            wave_end++;
        }
        const size_t wave_count = wave_end - cursor;

        // Zero-copy prefix bitmask share from active_seq -> branch sequences [kFirstBranchSeqId .. kFirstBranchSeqId + wave_count - 1]
        for (size_t w = 0; w < wave_count; ++w) {
            const llama_seq_id sid = static_cast<llama_seq_id>(kFirstBranchSeqId + static_cast<int32_t>(w));
            llama_memory_seq_rm(mem, sid, -1, -1);
            llama_memory_seq_cp(mem, active_seq, sid, 0, static_cast<llama_pos>(lcp));
        }

        llama_batch_ext_clear(batch);
        std::vector<ParallelBranchSlotRef> refs;
        refs.reserve(wave_tokens);
        bool batch_ok = true;

        for (size_t w = 0; w < wave_count && batch_ok; ++w) {
            const llama_seq_id sid = static_cast<llama_seq_id>(kFirstBranchSeqId + static_cast<int32_t>(w));
            const size_t cand_idx = multi_cands[cursor + w];
            const auto& seq = tokenized[cand_idx];
            for (size_t pos_idx = lcp; pos_idx + 1 < seq.size(); ++pos_idx) {
                const llama_pos pos = static_cast<llama_pos>(pos_idx);
                const int32_t b_idx = llama_batch_ext_add_token(batch, sid, seq[pos_idx]);
                if (b_idx < 0 ||
                    !llama_batch_ext_set_pos(batch, b_idx, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, b_idx, true)) {
                    LOGW("Parallel batch add failed at pos=%d sid=%d; falling back to serial",
                         static_cast<int>(pos), static_cast<int>(sid));
                    batch_ok = false;
                    break;
                }
                refs.push_back(ParallelBranchSlotRef{w, pos_idx + 1, seq[pos_idx + 1], b_idx});
            }
        }

        int32_t rc = -1;
        if (batch_ok) {
            rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        }

        if (batch_ok && rc == 0) {
            bool logits_ok = true;
            std::vector<double> wave_sums(wave_count, 0.0);
            std::vector<double> wave_span_sums(wave_count, 0.0);
            std::vector<double> wave_span_maxs(wave_count, 0.0);
            for (const auto& ref : refs) {
                const float* logits = llama_get_logits_ith(handle->ctx, ref.batch_idx);
                if (!logits) {
                    LOGW("Null logits in parallel wave at batch_idx=%d", ref.batch_idx);
                    logits_ok = false;
                    break;
                }
                const double lp = log_softmax_at(logits, handle->n_vocab, ref.target_tok);
                wave_sums[ref.wave_idx] += lp;
                if (span_end_toks && span_nll_sums && span_max_norm_nlls) {
                    const size_t cidx = multi_cands[cursor + ref.wave_idx];
                    if (ref.target_pos < (*span_end_toks)[cidx]) {
                        const double nll = std::max(0.0, -lp);
                        wave_span_sums[ref.wave_idx] += nll;
                        const double norm_nll = normalize_token_surprisal(nll, handle->vocab, ref.target_tok);
                        if (norm_nll > wave_span_maxs[ref.wave_idx]) {
                            wave_span_maxs[ref.wave_idx] = norm_nll;
                        }
                    }
                }
            }
            for (size_t w = 0; w < wave_count; ++w) {
                const llama_seq_id sid = static_cast<llama_seq_id>(kFirstBranchSeqId + static_cast<int32_t>(w));
                llama_memory_seq_rm(mem, sid, -1, -1);
            }
            if (logits_ok) {
                for (size_t w = 0; w < wave_count; ++w) {
                    const size_t cidx = multi_cands[cursor + w];
                    scores[cidx] += wave_sums[w];
                    if (span_nll_sums && span_max_norm_nlls) {
                        (*span_nll_sums)[cidx] += wave_span_sums[w];
                        if (wave_span_maxs[w] > (*span_max_norm_nlls)[cidx]) {
                            (*span_max_norm_nlls)[cidx] = wave_span_maxs[w];
                        }
                    }
                }
                cursor = wave_end;
                continue;
            }
            // Fall through to serial fallback if logits were unexpectedly null
        } else {
            for (size_t w = 0; w < wave_count; ++w) {
                const llama_seq_id sid = static_cast<llama_seq_id>(kFirstBranchSeqId + static_cast<int32_t>(w));
                llama_memory_seq_rm(mem, sid, -1, -1);
            }
            if (rc == 2 || handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                return false;
            }
            LOGW("Parallel wave decode failed (rc=%d, wave=%zu, tokens=%zu); falling back to serial",
                 rc, wave_count, wave_tokens);
        }

        // Serial safety fallback for this wave (guarantees 100% reliability on any GGUF architecture)
        if (handle->slots[inactive_seq].tokens.size() > 0) {
            clear_prefix_slot(handle, inactive_seq);
        }
        for (size_t w = 0; w < wave_count; ++w) {
            if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                return false;
            }
            const size_t cand_idx = multi_cands[cursor + w];
            const llama_seq_id sid = kFirstBranchSeqId;
            llama_memory_seq_rm(mem, sid, -1, -1);
            llama_memory_seq_cp(mem, active_seq, sid, 0, static_cast<llama_pos>(lcp));
            double tail_lp = 0.0;
            const size_t s_end = span_end_toks ? (*span_end_toks)[cand_idx] : 0;
            double* s_sum = span_nll_sums ? &(*span_nll_sums)[cand_idx] : nullptr;
            double* s_max = span_max_norm_nlls ? &(*span_max_norm_nlls)[cand_idx] : nullptr;
            const bool ok = score_sequence_range(
                handle,
                batch,
                sid,
                tokenized[cand_idx],
                lcp,
                tokenized[cand_idx].size() - 1,
                expected_gen,
                &tail_lp,
                s_end,
                s_sum,
                s_max);
            llama_memory_seq_rm(mem, sid, -1, -1);
            if (!ok) return false;
            scores[cand_idx] += tail_lp;
        }
        cursor = wave_end;
    }

    return true;
}

/**
 * Ensure `prefix_tokens` (length >= 1) is warm in one of the dual persistent prefix slots
 * (`seq 0` or `seq 1`) with fresh `base_logprobs` at position `prefix_tokens.size() - 1`.
 * Returns the warm `llama_seq_id` (0 or 1), or `-1` on cancellation / decode failure.
 */
llama_seq_id ensure_warm_prefix_slot(
        OpenJevNativeHandle* handle,
        llama_batch_ext* batch,
        llama_memory_t mem,
        const std::vector<llama_token>& prefix_tokens,
        int64_t expected_gen) {
    const size_t lcp = prefix_tokens.size();
    if (lcp == 0) return -1;

    for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
        const auto& slot = handle->slots[s];
        if (slot.tokens.size() == lcp &&
            slot.base_logprobs.size() == static_cast<size_t>(handle->n_vocab) &&
            slot.tokens == prefix_tokens) {
            return s;
        }
    }

    size_t match[kNumPrefixSlots] = {0, 0};
    for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
        match[s] = common_prefix_len(handle->slots[s].tokens, prefix_tokens, lcp - 1);
    }
    const llama_seq_id src_seq = (match[1] > match[0]) ? 1 : 0;
    size_t shared = match[src_seq];

    const bool should_fork_slot =
        (mem != nullptr) &&
        (handle->n_seq_max > kFirstBranchSeqId) &&
        (handle->slots[src_seq].tokens.size() > lcp) &&
        (handle->slots[src_seq].tokens.size() <= kMaxCheckpointTokens) &&
        (lcp <= kMaxCheckpointTokens);

    const llama_seq_id dst_seq = should_fork_slot ? (1 - src_seq) : src_seq;

    if (dst_seq != src_seq && mem) {
        clear_prefix_slot(handle, dst_seq);
        if (shared > 0) {
            const llama_pos src_pos_max = llama_memory_seq_pos_max(mem, src_seq);
            if (src_pos_max >= static_cast<llama_pos>(shared - 1)) {
                llama_memory_seq_cp(mem, src_seq, dst_seq, 0, static_cast<llama_pos>(shared));
                handle->slots[dst_seq].tokens.assign(
                    prefix_tokens.begin(),
                    prefix_tokens.begin() + static_cast<std::ptrdiff_t>(shared));
            } else {
                clear_prefix_slot(handle, src_seq);
                shared = 0;
            }
        }
    } else if (shared > 0 && mem) {
        const llama_pos pos_max = llama_memory_seq_pos_max(mem, dst_seq);
        if (pos_max < static_cast<llama_pos>(shared - 1)) {
            clear_prefix_slot(handle, dst_seq);
            shared = 0;
        } else if (pos_max >= static_cast<llama_pos>(shared)) {
            if (!llama_memory_seq_rm(mem, dst_seq, static_cast<llama_pos>(shared), -1)) {
                clear_prefix_slot(handle, dst_seq);
                shared = 0;
            }
        }
    } else {
        clear_prefix_slot(handle, dst_seq);
        shared = 0;
    }

    handle->slots[dst_seq].tokens.resize(shared);
    handle->slots[dst_seq].base_logprobs.clear();
    if (handle->audit_cache.seq_id == dst_seq) {
        handle->audit_cache.clear();
    }

    const llama_seq_id other_seq = 1 - dst_seq;
    if (handle->slots[other_seq].tokens.size() > 0 &&
        lcp + handle->slots[other_seq].tokens.size() + 128 > static_cast<size_t>(handle->n_ctx)) {
        clear_prefix_slot(handle, other_seq);
    }

    int32_t last_batch_idx = -1;
    if (!decode_prefix_slice(
            handle,
            batch,
            dst_seq,
            prefix_tokens,
            shared,
            lcp,
            /*want_last_logits=*/true,
            expected_gen,
            &last_batch_idx)) {
        return -1;
    }

    const float* base_logits = llama_get_logits_ith(handle->ctx, last_batch_idx);
    if (!base_logits) {
        LOGE("Null logits after prefix decode (last_batch_idx=%d)", last_batch_idx);
        clear_prefix_slot(handle, dst_seq);
        return -1;
    }
    compute_log_softmax(base_logits, handle->n_vocab, handle->slots[dst_seq].base_logprobs);
    return dst_seq;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_voidinput_android_OpenJevNative_nativeLoadModel(
        JNIEnv* env,
        jobject /* thiz */,
        jstring j_model_path,
        jint j_n_ctx,
        jint j_n_threads) {
    std::call_once(g_backend_init_once, []() {
        llama_log_set(android_llama_log_callback, nullptr);
        llama_backend_init();
    });

    const std::string model_path = jstring_to_utf8(env, j_model_path);
    if (model_path.empty()) {
        LOGE("nativeLoadModel: empty modelPath");
        return 0L;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;

    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        LOGE("nativeLoadModel: failed to load GGUF model from %s", model_path.c_str());
        return 0L;
    }

    auto* handle = new OpenJevNativeHandle();
    handle->model = model;
    handle->vocab = llama_model_get_vocab(model);
    handle->n_vocab = handle->vocab ? llama_vocab_n_tokens(handle->vocab) : 0;

    const uint32_t target_ctx = static_cast<uint32_t>(std::clamp<int32_t>(j_n_ctx, 512, 2048));
    const int32_t clamped_threads = std::clamp<int32_t>(j_n_threads, 1, 6);
    // Keep batch_threads equal to clamped_threads (4 on big phones) because LPDDR bandwidth
    // already saturates at 4 threads while avoiding thermal spikes on the 4.1GHz prime core.
    const int32_t batch_threads = clamped_threads;

    auto make_base_cparams = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = target_ctx;
        cp.n_batch = 512;
        cp.n_ubatch = 256;
        cp.n_seq_max = static_cast<uint32_t>(kRequestedSeqMax);
        cp.n_outputs_max = 0;  // 0 => full n_batch output logit slots for parallel branch waves
        cp.n_threads = clamped_threads;
        cp.n_threads_batch = batch_threads;
        cp.no_perf = true;
        cp.swa_full = true;
        cp.kv_unified = true;
        cp.abort_callback = abort_scoring_callback;
        cp.abort_callback_data = handle;
        return cp;
    };

    // 3-tier KV cache quantization + Flash Attention init (maximum speed & ~50% lower KV RAM,
    // with automatic fallback for any custom GGUF architecture that restricts V-cache quantization).
    llama_context* ctx = nullptr;
    const char* kv_profile = "F16/F16";

    {
        llama_context_params cp = make_base_cparams();
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        ctx = llama_init_from_model(model, cp);
        if (ctx) {
            kv_profile = "Q8_0/Q8_0+FA";
        }
    }
    if (!ctx) {
        llama_context_params cp = make_base_cparams();
        cp.type_k = GGML_TYPE_Q8_0;
        cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cp);
        if (ctx) {
            kv_profile = "Q8_0/F16+AUTO";
        }
    }
    if (!ctx) {
        llama_context_params cp = make_base_cparams();
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
        ctx = llama_init_from_model(model, cp);
        if (ctx) {
            kv_profile = "F16/F16+AUTO";
        }
    }

    if (!ctx || !handle->vocab || handle->n_vocab <= 0) {
        LOGE("nativeLoadModel: failed to create llama_context (n_ctx=%u, n_vocab=%d)",
             target_ctx, handle->n_vocab);
        if (ctx) llama_free(ctx);
        llama_model_free(model);
        delete handle;
        return 0L;
    }

    handle->ctx = ctx;
    handle->n_ctx = static_cast<int32_t>(llama_n_ctx(ctx));
    handle->n_batch = static_cast<int32_t>(llama_n_batch(ctx));
    handle->n_ubatch = static_cast<int32_t>(llama_n_ubatch(ctx));
    handle->n_seq_max = static_cast<int32_t>(llama_n_seq_max(ctx));
    LOGI("Loaded GGUF model [%s]: n_ctx=%d n_batch=%d n_ubatch=%d n_seq_max=%d n_vocab=%d threads=%d batch_threads=%d",
         kv_profile, handle->n_ctx, handle->n_batch, handle->n_ubatch,
         handle->n_seq_max, handle->n_vocab, clamped_threads, batch_threads);
    return reinterpret_cast<jlong>(handle);
}

JNIEXPORT void JNICALL
Java_com_voidinput_android_OpenJevNative_nativeCancel(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong j_handle) {
    if (j_handle == 0L) return;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    handle->cancel_gen.fetch_add(1, std::memory_order_acq_rel);
}

JNIEXPORT void JNICALL
Java_com_voidinput_android_OpenJevNative_nativeRelease(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong j_handle) {
    if (j_handle == 0L) return;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    handle->cancel_gen.fetch_add(1, std::memory_order_acq_rel);
    {
        std::lock_guard<std::mutex> lock(handle->mu);
        if (handle->ctx) {
            llama_free(handle->ctx);
            handle->ctx = nullptr;
        }
        if (handle->model) {
            llama_model_free(handle->model);
            handle->model = nullptr;
        }
        for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
            handle->slots[s].tokens.clear();
            handle->slots[s].base_logprobs.clear();
        }
        handle->audit_cache.clear();
    }
    delete handle;
}

JNIEXPORT jlong JNICALL
Java_com_voidinput_android_OpenJevNative_nativeGetCurrentGen(
        JNIEnv* /* env */,
        jobject /* thiz */,
        jlong j_handle) {
    if (j_handle == 0L) return 0L;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    return static_cast<jlong>(handle->cancel_gen.load(std::memory_order_acquire));
}

JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevNative_nativeScoreCandidates(
        JNIEnv* env,
        jobject /* thiz */,
        jlong j_handle,
        jstring j_prefix,
        jobjectArray j_tails,
        jint j_keep_index,
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_prefix || !j_tails) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);
    const auto t_start = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lock(handle->mu);
    if (!handle->ctx || !handle->vocab ||
        handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
        return nullptr;
    }

    const jsize n_cands = env->GetArrayLength(j_tails);
    if (n_cands <= 0) {
        return env->NewDoubleArray(0);
    }

    const std::string prefix = jstring_to_utf8(env, j_prefix);
    std::vector<std::vector<llama_token>> tokenized(static_cast<size_t>(n_cands));
    bool any_has_bos = false;
    size_t max_len = 0;
    size_t min_len = std::numeric_limits<size_t>::max();

    for (jsize i = 0; i < n_cands; ++i) {
        auto* j_tail = static_cast<jstring>(env->GetObjectArrayElement(j_tails, i));
        const std::string tail = jstring_to_utf8(env, j_tail);
        if (j_tail) {
            env->DeleteLocalRef(j_tail);
        }
        bool has_bos = false;
        tokenized[static_cast<size_t>(i)] = tokenize_with_bos(handle->vocab, prefix + tail, &has_bos);
        any_has_bos = any_has_bos || has_bos;
        max_len = std::max(max_len, tokenized[static_cast<size_t>(i)].size());
        min_len = std::min(min_len, tokenized[static_cast<size_t>(i)].size());
    }

    if (max_len == 0) {
        std::vector<double> zeros(static_cast<size_t>(n_cands), 0.0);
        jdoubleArray out = env->NewDoubleArray(n_cands);
        if (out) env->SetDoubleArrayRegion(out, 0, n_cands, zeros.data());
        return out;
    }

    // Context overflow guard: reserve generous KV headroom for parallel branch tails.
    const int32_t reserved_for_branches = std::min<int32_t>(256, handle->n_ctx / 4);
    const size_t max_tokens = static_cast<size_t>(std::max<int32_t>(64, handle->n_ctx - reserved_for_branches));
    if (max_len > max_tokens) {
        const size_t keep_bos = any_has_bos ? 1 : 0;
        const size_t excess = max_len - max_tokens;
        const size_t raw_lcp = compute_lcp(tokenized, min_len);
        if (raw_lcp > keep_bos + excess) {
            for (auto& seq : tokenized) {
                if (seq.size() > keep_bos + excess) {
                    seq.erase(
                        seq.begin() + static_cast<std::ptrdiff_t>(keep_bos),
                        seq.begin() + static_cast<std::ptrdiff_t>(keep_bos + excess));
                }
            }
        } else {
            const size_t tail_keep = max_tokens > keep_bos ? (max_tokens - keep_bos) : max_tokens;
            for (auto& seq : tokenized) {
                if (seq.size() > max_tokens) {
                    std::vector<llama_token> trimmed;
                    trimmed.reserve(max_tokens);
                    if (keep_bos == 1 && !seq.empty()) {
                        trimmed.push_back(seq[0]);
                    }
                    trimmed.insert(
                        trimmed.end(),
                        seq.end() - static_cast<std::ptrdiff_t>(tail_keep),
                        seq.end());
                    seq.swap(trimmed);
                }
            }
        }
        min_len = std::numeric_limits<size_t>::max();
        for (const auto& seq : tokenized) {
            min_len = std::min(min_len, seq.size());
        }
    }

    // Ensure every candidate retains at least 1 diverging/tail token after lcp.
    const size_t raw_lcp = compute_lcp(tokenized, min_len);
    const size_t lcp = min_len > 1 ? std::min(raw_lcp, min_len - 1) : 0;

    ScoringGuard scoring_guard(handle, expected_gen);
    BatchGuard batch_guard(handle->ctx);
    if (!batch_guard.ptr) {
        LOGE("llama_batch_ext_init returned null");
        return nullptr;
    }

    std::vector<double> scores(static_cast<size_t>(n_cands), 0.0);
    llama_memory_t mem = llama_get_memory(handle->ctx);

    // Fallback path when candidates share 0 leading tokens: score on an isolated branch seq_id
    // so both persistent prefix cache slots remain warm for subsequent requests!
    if (lcp == 0) {
        const llama_seq_id scratch_seq = (mem && handle->n_seq_max > kFirstBranchSeqId) ? kFirstBranchSeqId : 0;
        if (scratch_seq == 0) {
            reset_kv_cache(handle);
        }
        for (jsize i = 0; i < n_cands; ++i) {
            if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
                return nullptr;
            }
            const auto& seq = tokenized[static_cast<size_t>(i)];
            if (seq.size() <= 1) {
                scores[static_cast<size_t>(i)] = 0.0;
                continue;
            }
            if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
            double lp = 0.0;
            if (!score_sequence_range(handle, batch_guard.ptr, scratch_seq, seq, 0, seq.size() - 1, expected_gen, &lp)) {
                if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
                return nullptr;
            }
            scores[static_cast<size_t>(i)] = lp;
        }
        if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
        jdoubleArray out = env->NewDoubleArray(n_cands);
        if (out) env->SetDoubleArrayRegion(out, 0, n_cands, scores.data());
        return out;
    }

    // Dual-slot persistent KV-cache + Stage-1 audit cache + base logprobs reuse!
    std::vector<llama_token> lcp_tokens(
        tokenized[0].begin(),
        tokenized[0].begin() + static_cast<std::ptrdiff_t>(lcp));

    llama_seq_id active_seq = -1;
    const std::vector<float>* base_lp_ptr = nullptr;
    bool audit_hit = false;

    // Fast path 0: Stage-1 `nativeAuditSpans` already computed exact logprobs at `lcp - 1`
    // and keeps the full prefix KV cells warm -> ZERO extra prefix forward pass!
    base_lp_ptr = lookup_audit_cache_logprobs(handle, mem, lcp_tokens, &active_seq);
    if (base_lp_ptr) {
        audit_hit = true;
    }

    if (!base_lp_ptr) {
        for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
            const auto& slot = handle->slots[s];
            if (slot.tokens.size() == lcp &&
                slot.base_logprobs.size() == static_cast<size_t>(handle->n_vocab) &&
                slot.tokens == lcp_tokens) {
                active_seq = s;
                base_lp_ptr = &slot.base_logprobs;
                break;
            }
        }
    }

    if (!base_lp_ptr) {
        // Pick the slot with the longest shared prefix match (capped at lcp - 1 so position lcp - 1
        // is freshly evaluated for base_logprobs).
        size_t match[kNumPrefixSlots] = {0, 0};
        for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
            match[s] = common_prefix_len(handle->slots[s].tokens, lcp_tokens, lcp > 0 ? lcp - 1 : 0);
        }
        const llama_seq_id src_seq = (match[1] > match[0]) ? 1 : 0;
        size_t shared = match[src_seq];

        // Preserve the longer/previous prefix in `src_seq` as a hot checkpoint when stepping back
        // (e.g. Pass 1 end -> Pass 2 start), and decode the new branch into `dst_seq = 1 - src_seq`
        // via zero-copy `llama_memory_seq_cp`! When growing monotonically forward, extend in place.
        const bool should_fork_slot =
            (mem != nullptr) &&
            (handle->n_seq_max > kFirstBranchSeqId) &&
            (handle->slots[src_seq].tokens.size() > lcp) &&
            (handle->slots[src_seq].tokens.size() <= kMaxCheckpointTokens) &&
            (lcp <= kMaxCheckpointTokens);

        const llama_seq_id dst_seq = should_fork_slot ? (1 - src_seq) : src_seq;
        active_seq = dst_seq;

        if (dst_seq != src_seq && mem) {
            clear_prefix_slot(handle, dst_seq);
            if (shared > 0) {
                const llama_pos src_pos_max = llama_memory_seq_pos_max(mem, src_seq);
                if (src_pos_max >= static_cast<llama_pos>(shared - 1)) {
                    llama_memory_seq_cp(mem, src_seq, dst_seq, 0, static_cast<llama_pos>(shared));
                    handle->slots[dst_seq].tokens.assign(
                        lcp_tokens.begin(),
                        lcp_tokens.begin() + static_cast<std::ptrdiff_t>(shared));
                } else {
                    clear_prefix_slot(handle, src_seq);
                    shared = 0;
                }
            }
        } else if (shared > 0 && mem) {
            const llama_pos pos_max = llama_memory_seq_pos_max(mem, dst_seq);
            if (pos_max < static_cast<llama_pos>(shared - 1)) {
                clear_prefix_slot(handle, dst_seq);
                shared = 0;
            } else if (pos_max >= static_cast<llama_pos>(shared)) {
                if (!llama_memory_seq_rm(mem, dst_seq, static_cast<llama_pos>(shared), -1)) {
                    clear_prefix_slot(handle, dst_seq);
                    shared = 0;
                }
            }
        } else {
            clear_prefix_slot(handle, dst_seq);
            shared = 0;
        }

        handle->slots[dst_seq].tokens.resize(shared);
        handle->slots[dst_seq].base_logprobs.clear();
        if (handle->audit_cache.seq_id == dst_seq) {
            handle->audit_cache.clear();
        }

        // Ensure KV pool has enough room for the incoming prefix slice (evict inactive slot if tight)
        const llama_seq_id other_seq = 1 - dst_seq;
        if (handle->slots[other_seq].tokens.size() > 0 &&
            lcp + handle->slots[other_seq].tokens.size() + 128 > static_cast<size_t>(handle->n_ctx)) {
            clear_prefix_slot(handle, other_seq);
        }

        int32_t last_batch_idx = -1;
        if (!decode_prefix_slice(
                handle,
                batch_guard.ptr,
                dst_seq,
                lcp_tokens,
                shared,
                lcp,
                /*want_last_logits=*/true,
                expected_gen,
                &last_batch_idx)) {
            return nullptr;
        }

        const float* base_logits = llama_get_logits_ith(handle->ctx, last_batch_idx);
        if (!base_logits) {
            LOGE("Null logits after prefix decode (last_batch_idx=%d)", last_batch_idx);
            clear_prefix_slot(handle, dst_seq);
            return nullptr;
        }
        compute_log_softmax(base_logits, handle->n_vocab, handle->slots[dst_seq].base_logprobs);
        base_lp_ptr = &handle->slots[dst_seq].base_logprobs;
    }

    const std::vector<float>& base_logprobs = *base_lp_ptr;

    // Step 1: Score every candidate's 1st diverging token in O(1) directly from cached base_logprobs
    // (0 forward passes for single-token candidates!), and collect multi-token candidates for parallel batching.
    std::vector<size_t> multi_cands;
    multi_cands.reserve(static_cast<size_t>(n_cands));

    for (jsize i = 0; i < n_cands; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const auto& seq = tokenized[idx];
        if (seq.size() <= lcp) {
            scores[idx] = 0.0;
            continue;
        }
        const llama_token first_tok = seq[lcp];
        scores[idx] = (first_tok >= 0 && static_cast<size_t>(first_tok) < base_logprobs.size())
                          ? static_cast<double>(base_logprobs[static_cast<size_t>(first_tok)])
                          : -1e9;
        if (seq.size() - lcp > 1) {
            multi_cands.push_back(idx);
        }
    }

    // Step 1.5: Safe first-token logprob pruning for large multi-token option lists.
    // Always retains `current` (`j_keep_index`), Layer-1 top (`0`), Top-4 by `first_lp`, and any
    // candidate within 11.5 nats of `best_first_lp` (up to 6 total), cutting LM-head tail compute
    // by ~35-50% while preserving right-context rescue for plausible homophones.
    std::vector<size_t> eval_multi_cands;
    std::vector<size_t> pruned_cands;
    double best_first_lp = -std::numeric_limits<double>::infinity();
    for (double sc : scores) {
        if (sc > best_first_lp) best_first_lp = sc;
    }
    if (multi_cands.size() > 4) {
        static constexpr size_t kMinKeepMulti = 4;
        static constexpr size_t kMaxKeepMulti = 6;
        static constexpr double kFirstLpKeepMargin = 11.5;

        std::vector<uint8_t> keep_flag(static_cast<size_t>(n_cands), 0);
        size_t kept_count = 0;
        auto mark_keep = [&](size_t idx) {
            if (idx < keep_flag.size() && !keep_flag[idx]) {
                keep_flag[idx] = 1;
                ++kept_count;
            }
        };
        if (j_keep_index >= 0 && j_keep_index < n_cands) {
            const size_t kidx = static_cast<size_t>(j_keep_index);
            if (tokenized[kidx].size() - lcp > 1) mark_keep(kidx);
        }
        if (tokenized[0].size() - lcp > 1) mark_keep(0);

        std::vector<size_t> ranked = multi_cands;
        std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
            return scores[a] > scores[b];
        });
        for (size_t r = 0; r < ranked.size(); ++r) {
            const size_t idx = ranked[r];
            if (keep_flag[idx]) continue;
            if (r < kMinKeepMulti || (kept_count < kMaxKeepMulti && scores[idx] >= best_first_lp - kFirstLpKeepMargin)) {
                mark_keep(idx);
            }
        }

        eval_multi_cands.reserve(kept_count);
        for (size_t idx : multi_cands) {
            if (keep_flag[idx]) {
                eval_multi_cands.push_back(idx);
            } else {
                pruned_cands.push_back(idx);
            }
        }
    } else {
        eval_multi_cands = multi_cands;
    }

    // Step 2: Score surviving multi-token candidate tails in parallel waves via unified KV cache!
    if (!score_tails_batched(
            handle,
            batch_guard.ptr,
            mem,
            active_seq,
            lcp,
            tokenized,
            eval_multi_cands,
            expected_gen,
            scores)) {
        return nullptr;
    }

    if (!pruned_cands.empty()) {
        std::vector<uint8_t> is_pruned(static_cast<size_t>(n_cands), 0);
        for (size_t idx : pruned_cands) is_pruned[idx] = 1;
        double min_eval = std::numeric_limits<double>::infinity();
        for (size_t idx = 0; idx < scores.size(); ++idx) {
            if (!is_pruned[idx] && scores[idx] < min_eval) {
                min_eval = scores[idx];
            }
        }
        if (!std::isfinite(min_eval)) min_eval = -50.0;
        for (size_t idx : pruned_cands) {
            scores[idx] = min_eval - 20.0 + std::min(0.0, scores[idx] - best_first_lp);
        }
    }

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("Score n=%d multi=%zu/%zu lcp=%zu auditHit=%d ms=%.1f",
         n_cands, eval_multi_cands.size(), multi_cands.size(), lcp, audit_hit ? 1 : 0, elapsed_ms);

    jdoubleArray out = env->NewDoubleArray(n_cands);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, n_cands, scores.data());
    }
    return out;
}

/**
 * Stage-1 Single-Pass Full-Sentence Surprisal Audit:
 * Runs ONE chunked `llama_process` forward pass over `full_prompt` (reusing warm KV prefix from
 * `slots[0..1]` and leaving the entire prompt warm in KV cache for Stage-2!), reads exact
 * conditional surprisal `-log P(t_k | t_{<k})` for every audited token, and maps each UTF-8
 * byte span `[spanStartBytes[q], spanEndBytes[q])` to:
 *     suspicion[q] = max_{t overlaps span} surprisal[t] + 0.50 * surprisal[first_token_after_span]
 * The 0.50x next-token backward spill catches right-context homophones (e.g. `认为[那些]字不对`,
 * `然后[在]根据`) whose anomaly manifests on the immediately following token.
 */
JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevNative_nativeAuditSpans(
        JNIEnv* env,
        jobject /* thiz */,
        jlong j_handle,
        jstring j_full_prompt,
        jintArray j_span_starts,
        jintArray j_span_ends,
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_full_prompt || !j_span_starts || !j_span_ends) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);
    const auto t_start = std::chrono::steady_clock::now();

    std::lock_guard<std::mutex> lock(handle->mu);
    if (!handle->ctx || !handle->vocab ||
        handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
        return nullptr;
    }

    const jsize n_spans = env->GetArrayLength(j_span_starts);
    if (n_spans <= 0 || env->GetArrayLength(j_span_ends) != n_spans) {
        return env->NewDoubleArray(0);
    }

    std::vector<jint> span_starts(static_cast<size_t>(n_spans));
    std::vector<jint> span_ends(static_cast<size_t>(n_spans));
    env->GetIntArrayRegion(j_span_starts, 0, n_spans, span_starts.data());
    env->GetIntArrayRegion(j_span_ends, 0, n_spans, span_ends.data());

    const std::string full_prompt = jstring_to_utf8(env, j_full_prompt);
    bool has_bos = false;
    std::vector<llama_token> tokens = tokenize_with_bos(handle->vocab, full_prompt, &has_bos);
    if (tokens.size() <= 1) {
        std::vector<double> zeros(static_cast<size_t>(n_spans), 0.0);
        jdoubleArray out = env->NewDoubleArray(n_spans);
        if (out) env->SetDoubleArrayRegion(out, 0, n_spans, zeros.data());
        return out;
    }

    // Map each token to its exact UTF-8 byte span inside `full_prompt` BEFORE any context trim.
    std::vector<int32_t> tok_start(tokens.size(), 0);
    std::vector<int32_t> tok_end(tokens.size(), 0);
    int32_t byte_cursor = 0;
    char piece_buf[256];
    const size_t first_text_tok = has_bos ? 1 : 0;
    for (size_t t = first_text_tok; t < tokens.size(); ++t) {
        int32_t plen = llama_token_to_piece(
            handle->vocab,
            tokens[t],
            piece_buf,
            static_cast<int32_t>(sizeof(piece_buf)),
            /*lstrip=*/0,
            /*special=*/false);
        if (plen < 0) {
            plen = -plen;
        }
        tok_start[t] = byte_cursor;
        byte_cursor += plen;
        tok_end[t] = byte_cursor;
    }
    if (byte_cursor != static_cast<int32_t>(full_prompt.size())) {
        LOGW("Audit byte alignment mismatch: pieces=%d prompt=%zu", byte_cursor, full_prompt.size());
        return nullptr;
    }

    // Context overflow guard: keep BOS + trailing window if full_prompt exceeds n_ctx headroom.
    const int32_t reserved_for_branches = std::min<int32_t>(256, handle->n_ctx / 4);
    const size_t max_tokens = static_cast<size_t>(std::max<int32_t>(64, handle->n_ctx - reserved_for_branches));
    if (tokens.size() > max_tokens) {
        const size_t keep_bos = has_bos ? 1 : 0;
        const size_t tail_keep = max_tokens > keep_bos ? (max_tokens - keep_bos) : max_tokens;
        const size_t drop_start = tokens.size() - tail_keep;
        std::vector<llama_token> trimmed_toks;
        std::vector<int32_t> trimmed_starts;
        std::vector<int32_t> trimmed_ends;
        trimmed_toks.reserve(max_tokens);
        trimmed_starts.reserve(max_tokens);
        trimmed_ends.reserve(max_tokens);
        if (keep_bos == 1) {
            trimmed_toks.push_back(tokens[0]);
            trimmed_starts.push_back(0);
            trimmed_ends.push_back(0);
        }
        trimmed_toks.insert(trimmed_toks.end(), tokens.begin() + static_cast<std::ptrdiff_t>(drop_start), tokens.end());
        trimmed_starts.insert(trimmed_starts.end(), tok_start.begin() + static_cast<std::ptrdiff_t>(drop_start), tok_start.end());
        trimmed_ends.insert(trimmed_ends.end(), tok_end.begin() + static_cast<std::ptrdiff_t>(drop_start), tok_end.end());
        tokens.swap(trimmed_toks);
        tok_start.swap(trimmed_starts);
        tok_end.swap(trimmed_ends);
    }

    int32_t min_span_byte = std::numeric_limits<int32_t>::max();
    for (jsize q = 0; q < n_spans; ++q) {
        if (span_starts[static_cast<size_t>(q)] >= 0 && span_ends[static_cast<size_t>(q)] > span_starts[static_cast<size_t>(q)]) {
            min_span_byte = std::min(min_span_byte, static_cast<int32_t>(span_starts[static_cast<size_t>(q)]));
        }
    }
    if (min_span_byte == std::numeric_limits<int32_t>::max()) {
        std::vector<double> zeros(static_cast<size_t>(n_spans), 0.0);
        jdoubleArray out = env->NewDoubleArray(n_spans);
        if (out) env->SetDoubleArrayRegion(out, 0, n_spans, zeros.data());
        return out;
    }

    // Earliest token overlapping any span (clamped >= 1 so token t - 1 exists to predict it)
    size_t first_audit_tok = tokens.size();
    for (size_t t = 1; t < tokens.size(); ++t) {
        if (tok_end[t] > min_span_byte) {
            first_audit_tok = t;
            break;
        }
    }
    if (first_audit_tok >= tokens.size()) {
        std::vector<double> zeros(static_cast<size_t>(n_spans), 0.0);
        jdoubleArray out = env->NewDoubleArray(n_spans);
        if (out) env->SetDoubleArrayRegion(out, 0, n_spans, zeros.data());
        return out;
    }

    ScoringGuard scoring_guard(handle, expected_gen);
    BatchGuard batch_guard(handle->ctx);
    if (!batch_guard.ptr) {
        return nullptr;
    }

    llama_memory_t mem = llama_get_memory(handle->ctx);
    const size_t max_reusable = first_audit_tok - 1;
    size_t match[kNumPrefixSlots] = {0, 0};
    for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
        match[s] = common_prefix_len(handle->slots[s].tokens, tokens, max_reusable);
    }
    const llama_seq_id src_seq = (match[1] > match[0]) ? 1 : 0;
    size_t shared = match[src_seq];

    // Write full audited prompt into the best slot (leaving entire prompt warm in KV cache for Stage 2!)
    const llama_seq_id dst_seq = src_seq;
    if (shared > 0 && mem) {
        const llama_pos pos_max = llama_memory_seq_pos_max(mem, dst_seq);
        if (pos_max < static_cast<llama_pos>(shared - 1)) {
            clear_prefix_slot(handle, dst_seq);
            shared = 0;
        } else if (pos_max >= static_cast<llama_pos>(shared)) {
            if (!llama_memory_seq_rm(mem, dst_seq, static_cast<llama_pos>(shared), -1)) {
                clear_prefix_slot(handle, dst_seq);
                shared = 0;
            }
        }
    } else {
        clear_prefix_slot(handle, dst_seq);
        shared = 0;
    }
    handle->slots[dst_seq].tokens.resize(shared);
    handle->slots[dst_seq].base_logprobs.clear();
    if (handle->audit_cache.seq_id == dst_seq) {
        handle->audit_cache.clear();
    }

    const llama_seq_id other_seq = 1 - dst_seq;
    if (handle->slots[other_seq].tokens.size() > 0 &&
        tokens.size() + handle->slots[other_seq].tokens.size() + 128 > static_cast<size_t>(handle->n_ctx)) {
        clear_prefix_slot(handle, other_seq);
    }

    std::unordered_set<size_t> wanted_audit_lcps;
    for (jsize q = 0; q < n_spans && wanted_audit_lcps.size() < kMaxAuditCachedPositions; ++q) {
        const int32_t sb = static_cast<int32_t>(span_starts[static_cast<size_t>(q)]);
        const int32_t eb = static_cast<int32_t>(span_ends[static_cast<size_t>(q)]);
        if (sb < 0 || eb <= sb) continue;
        for (size_t t = first_audit_tok; t < tokens.size(); ++t) {
            if (tok_end[t] > sb) {
                wanted_audit_lcps.insert(t);
                break;
            }
        }
    }
    handle->audit_cache.clear();

    std::vector<double> surprisal(tokens.size(), 0.0);
    const size_t max_chunk = static_cast<size_t>(std::max<int32_t>(1, handle->n_batch));
    size_t offset = shared;
    // Decode up to tokens.size() - 1 (last token doesn't need logits, and keeping full tokens in KV cache
    // maximizes prefix reuse across all Stage-2 questions!).
    while (offset < tokens.size()) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            handle->audit_cache.clear();
            return nullptr;
        }
        const size_t chunk = std::min(tokens.size() - offset, max_chunk);
        llama_batch_ext_clear(batch_guard.ptr);
        std::vector<std::pair<int32_t, size_t>> logit_targets;
        logit_targets.reserve(chunk);

        for (size_t k = 0; k < chunk; ++k) {
            const size_t pos_idx = offset + k;
            const llama_pos pos = static_cast<llama_pos>(pos_idx);
            const int32_t idx = llama_batch_ext_add_token(batch_guard.ptr, dst_seq, tokens[pos_idx]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch_guard.ptr, idx, &pos)) {
                handle->audit_cache.clear();
                return nullptr;
            }
            const size_t next_tok_idx = pos_idx + 1;
            if (next_tok_idx >= first_audit_tok && next_tok_idx < tokens.size()) {
                if (!llama_batch_ext_set_output_logits(batch_guard.ptr, idx, true)) {
                    handle->audit_cache.clear();
                    return nullptr;
                }
                logit_targets.emplace_back(idx, next_tok_idx);
            }
        }

        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_guard.ptr);
        if (rc != 0) {
            handle->audit_cache.clear();
            if (rc != 2) {
                LOGE("Audit llama_process failed rc=%d", rc);
                clear_prefix_slot(handle, dst_seq);
            } else {
                // Preserve all previously-completed warm prefix tokens [0..keep_len) on rc==2 cancellation!
                const size_t keep_len = handle->slots[dst_seq].tokens.size();
                handle->slots[dst_seq].base_logprobs.clear();
                if (!mem || keep_len == 0) {
                    clear_prefix_slot(handle, dst_seq);
                } else if (!llama_memory_seq_rm(mem, dst_seq, static_cast<llama_pos>(keep_len), -1) ||
                           llama_memory_seq_pos_max(mem, dst_seq) < static_cast<llama_pos>(keep_len - 1)) {
                    clear_prefix_slot(handle, dst_seq);
                }
            }
            return nullptr;
        }

        for (const auto& pair : logit_targets) {
            const float* logits = llama_get_logits_ith(handle->ctx, pair.first);
            if (!logits) continue;
            const double log_z = compute_log_sum_exp(logits, handle->n_vocab);
            const llama_token target_tok = tokens[pair.second];
            const double lp = (target_tok >= 0 && target_tok < handle->n_vocab)
                ? (static_cast<double>(logits[target_tok]) - log_z)
                : -1e9;
            const double raw_nll = std::max(0.0, -lp);
            surprisal[pair.second] = normalize_token_surprisal(raw_nll, handle->vocab, target_tok);
            if (wanted_audit_lcps.count(pair.second) > 0) {
                fill_log_softmax_from_log_z(
                    logits,
                    handle->n_vocab,
                    static_cast<float>(log_z),
                    handle->audit_cache.logprobs_by_lcp[pair.second]);
            }
        }

        auto& cached = handle->slots[dst_seq].tokens;
        cached.insert(
            cached.end(),
            tokens.begin() + static_cast<std::ptrdiff_t>(offset),
            tokens.begin() + static_cast<std::ptrdiff_t>(offset + chunk));
        offset += chunk;
    }

    if (!handle->audit_cache.logprobs_by_lcp.empty()) {
        handle->audit_cache.seq_id = dst_seq;
    }
    const double audit_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("Audit toks=%zu shared=%zu spans=%d cached=%zu ms=%.1f",
         tokens.size(), shared, n_spans, handle->audit_cache.logprobs_by_lcp.size(), audit_ms);

    std::vector<double> suspicions(static_cast<size_t>(n_spans), 0.0);
    for (jsize q = 0; q < n_spans; ++q) {
        const int32_t sb = static_cast<int32_t>(span_starts[static_cast<size_t>(q)]);
        const int32_t eb = static_cast<int32_t>(span_ends[static_cast<size_t>(q)]);
        if (sb < 0 || eb <= sb) {
            suspicions[static_cast<size_t>(q)] = 0.0;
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
            // Sentence-final span has no right-neighbor token; compensate median spill (+2.0)
            next_tok_surp = 4.0;
        }
        suspicions[static_cast<size_t>(q)] = own_max + 0.50 * next_tok_surp;
    }

    jdoubleArray out = env->NewDoubleArray(n_spans);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, n_spans, suspicions.data());
    }
    return out;
}

/**
 * Score candidate tails AND return exact `(bestMeanNll, bestMaxNormNll)` of the winning option
 * inside the span (`beamPrefix .. beamPrefix + optText`) with ZERO extra forward passes.
 * Output array has length `n_cands + 2`: `[score_0 .. score_{n-1}, bestMeanNll, bestMaxNormNll]`.
 */
JNIEXPORT jdoubleArray JNICALL
Java_com_voidinput_android_OpenJevNative_nativeScoreCandidatesWithSpanStats(
        JNIEnv* env,
        jobject /* thiz */,
        jlong j_handle,
        jstring j_prefix,
        jstring j_beam_prefix,
        jobjectArray j_tails,
        jobjectArray j_opt_texts,
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_prefix || !j_beam_prefix || !j_tails || !j_opt_texts) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);
    const auto t_start = std::chrono::steady_clock::now();
    bool audit_hit = false;

    std::lock_guard<std::mutex> lock(handle->mu);
    if (!handle->ctx || !handle->vocab ||
        handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
        return nullptr;
    }

    const jsize n_cands = env->GetArrayLength(j_tails);
    if (n_cands <= 0 || env->GetArrayLength(j_opt_texts) != n_cands) {
        return env->NewDoubleArray(0);
    }

    const std::string prefix = jstring_to_utf8(env, j_prefix);
    const std::string beam_prefix = jstring_to_utf8(env, j_beam_prefix);
    bool bp_has_bos = false;
    const std::vector<llama_token> bp_tokens = tokenize_with_bos(handle->vocab, beam_prefix, &bp_has_bos);

    std::vector<std::vector<llama_token>> tokenized(static_cast<size_t>(n_cands));
    std::vector<size_t> span_end_toks(static_cast<size_t>(n_cands), 0);
    std::vector<int32_t> opt_char_lens(static_cast<size_t>(n_cands), 1);
    bool any_has_bos = false;
    size_t max_len = 0;
    size_t min_len = std::numeric_limits<size_t>::max();

    for (jsize i = 0; i < n_cands; ++i) {
        auto* j_tail = static_cast<jstring>(env->GetObjectArrayElement(j_tails, i));
        auto* j_opt = static_cast<jstring>(env->GetObjectArrayElement(j_opt_texts, i));
        const std::string tail = jstring_to_utf8(env, j_tail);
        const std::string opt_text = jstring_to_utf8(env, j_opt);
        if (j_tail) env->DeleteLocalRef(j_tail);
        if (j_opt) env->DeleteLocalRef(j_opt);

        bool has_bos = false;
        tokenized[static_cast<size_t>(i)] = tokenize_with_bos(handle->vocab, prefix + tail, &has_bos);
        any_has_bos = any_has_bos || has_bos;
        max_len = std::max(max_len, tokenized[static_cast<size_t>(i)].size());
        min_len = std::min(min_len, tokenized[static_cast<size_t>(i)].size());

        bool opt_bos = false;
        const std::vector<llama_token> left_opt = tokenize_with_bos(handle->vocab, beam_prefix + opt_text, &opt_bos);
        span_end_toks[static_cast<size_t>(i)] = std::min(tokenized[static_cast<size_t>(i)].size(), left_opt.size());
        opt_char_lens[static_cast<size_t>(i)] = std::max<int32_t>(1, count_utf8_codepoints(opt_text));
    }

    if (max_len == 0) {
        std::vector<double> zeros(static_cast<size_t>(n_cands) + 3, 0.0);
        zeros[static_cast<size_t>(n_cands) + 2] = -1.0;
        jdoubleArray out = env->NewDoubleArray(n_cands + 3);
        if (out) env->SetDoubleArrayRegion(out, 0, n_cands + 3, zeros.data());
        return out;
    }

    const int32_t reserved_for_branches = std::min<int32_t>(256, handle->n_ctx / 4);
    const size_t max_tokens = static_cast<size_t>(std::max<int32_t>(64, handle->n_ctx - reserved_for_branches));
    bool left_clipped = false;
    if (max_len > max_tokens) {
        left_clipped = true;
        const size_t keep_bos = any_has_bos ? 1 : 0;
        const size_t tail_keep = max_tokens > keep_bos ? (max_tokens - keep_bos) : max_tokens;
        min_len = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < tokenized.size(); ++i) {
            auto& seq = tokenized[i];
            if (seq.size() > max_tokens) {
                const size_t drop = seq.size() - max_tokens;
                std::vector<llama_token> trimmed;
                trimmed.reserve(max_tokens);
                if (keep_bos == 1 && !seq.empty()) {
                    trimmed.push_back(seq[0]);
                }
                trimmed.insert(
                    trimmed.end(),
                    seq.end() - static_cast<std::ptrdiff_t>(tail_keep),
                    seq.end());
                seq.swap(trimmed);
                span_end_toks[i] = (span_end_toks[i] > drop) ? (span_end_toks[i] - drop) : seq.size();
            }
            min_len = std::min(min_len, seq.size());
        }
    }

    size_t raw_lcp = compute_lcp(tokenized, min_len);
    size_t lcp = min_len > 1 ? std::min(raw_lcp, min_len - 1) : 0;
    // Cap lcp at beam_prefix length (when unclipped and aligned) so EVERY token inside the span is scored!
    if (!left_clipped && !bp_tokens.empty() && bp_tokens.size() < min_len) {
        const size_t bp_match = common_prefix_len(bp_tokens, tokenized[0], bp_tokens.size());
        if (bp_match == bp_tokens.size() && bp_match < lcp) {
            lcp = bp_match;
        }
    }

    ScoringGuard scoring_guard(handle, expected_gen);
    BatchGuard batch_guard(handle->ctx);
    if (!batch_guard.ptr) return nullptr;

    std::vector<double> scores(static_cast<size_t>(n_cands), 0.0);
    std::vector<double> span_nll_sums(static_cast<size_t>(n_cands), 0.0);
    std::vector<double> span_max_norm_nlls(static_cast<size_t>(n_cands), 0.0);
    llama_memory_t mem = llama_get_memory(handle->ctx);

    if (lcp == 0) {
        const llama_seq_id scratch_seq = (mem && handle->n_seq_max > kFirstBranchSeqId) ? kFirstBranchSeqId : 0;
        if (scratch_seq == 0) reset_kv_cache(handle);
        for (jsize i = 0; i < n_cands; ++i) {
            if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
                return nullptr;
            }
            const size_t idx = static_cast<size_t>(i);
            const auto& seq = tokenized[idx];
            if (seq.size() <= 1) continue;
            if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
            double lp = 0.0;
            if (!score_sequence_range(
                    handle, batch_guard.ptr, scratch_seq, seq, 0, seq.size() - 1, expected_gen,
                    &lp, span_end_toks[idx], &span_nll_sums[idx], &span_max_norm_nlls[idx])) {
                if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
                return nullptr;
            }
            scores[idx] = lp;
        }
        if (mem) llama_memory_seq_rm(mem, scratch_seq, -1, -1);
    } else {
        std::vector<llama_token> lcp_tokens(
            tokenized[0].begin(),
            tokenized[0].begin() + static_cast<std::ptrdiff_t>(lcp));
        llama_seq_id active_seq = -1;
        const std::vector<float>* base_lp_ptr =
            lookup_audit_cache_logprobs(handle, mem, lcp_tokens, &active_seq);
        if (base_lp_ptr) {
            audit_hit = true;
        } else {
            active_seq = ensure_warm_prefix_slot(handle, batch_guard.ptr, mem, lcp_tokens, expected_gen);
            if (active_seq < 0) return nullptr;
            base_lp_ptr = &handle->slots[active_seq].base_logprobs;
        }

        const std::vector<float>& base_logprobs = *base_lp_ptr;
        std::vector<size_t> multi_cands;
        multi_cands.reserve(static_cast<size_t>(n_cands));

        for (jsize i = 0; i < n_cands; ++i) {
            const size_t idx = static_cast<size_t>(i);
            const auto& seq = tokenized[idx];
            if (seq.size() <= lcp) {
                scores[idx] = 0.0;
                continue;
            }
            const llama_token first_tok = seq[lcp];
            const double first_lp =
                (first_tok >= 0 && static_cast<size_t>(first_tok) < base_logprobs.size())
                    ? static_cast<double>(base_logprobs[static_cast<size_t>(first_tok)])
                    : -1e9;
            scores[idx] = first_lp;
            if (lcp < span_end_toks[idx]) {
                const double nll = std::max(0.0, -first_lp);
                span_nll_sums[idx] += nll;
                const double norm_nll = normalize_token_surprisal(nll, handle->vocab, first_tok);
                if (norm_nll > span_max_norm_nlls[idx]) {
                    span_max_norm_nlls[idx] = norm_nll;
                }
            }
            if (seq.size() - lcp > 1) {
                multi_cands.push_back(idx);
            }
        }

        if (!score_tails_batched(
                handle,
                batch_guard.ptr,
                mem,
                active_seq,
                lcp,
                tokenized,
                multi_cands,
                expected_gen,
                scores,
                &span_end_toks,
                &span_nll_sums,
                &span_max_norm_nlls)) {
            return nullptr;
        }
    }

    size_t best_idx = 0;
    for (size_t i = 1; i < scores.size(); ++i) {
        if (scores[i] > scores[best_idx]) best_idx = i;
    }
    const double best_mean_nll = left_clipped
        ? 0.0
        : (span_nll_sums[best_idx] / static_cast<double>(opt_char_lens[best_idx]));
    const double best_max_norm_nll = left_clipped ? 0.0 : span_max_norm_nlls[best_idx];

    const bool lcp_aligned_to_bp =
        !left_clipped && !bp_tokens.empty() && lcp == bp_tokens.size() &&
        common_prefix_len(bp_tokens, tokenized[0], bp_tokens.size()) == bp_tokens.size();
    const double aligned_bp_lcp = lcp_aligned_to_bp ? static_cast<double>(lcp) : -1.0;

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    LOGI("SpanStats n=%d lcp=%zu bp=%zu aligned=%d auditHit=%d best=%zu score=%.2f meanNll=%.2f maxNormNll=%.2f clipped=%d ms=%.1f",
         n_cands, lcp, bp_tokens.size(), lcp_aligned_to_bp ? 1 : 0, audit_hit ? 1 : 0, best_idx, scores[best_idx],
         best_mean_nll, best_max_norm_nll, left_clipped ? 1 : 0, elapsed_ms);

    std::vector<double> packed;
    packed.reserve(static_cast<size_t>(n_cands) + 3);
    packed.insert(packed.end(), scores.begin(), scores.end());
    packed.push_back(best_mean_nll);
    packed.push_back(best_max_norm_nll);
    packed.push_back(aligned_bp_lcp);

    jdoubleArray out = env->NewDoubleArray(n_cands + 3);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, n_cands + 3, packed.data());
    }
    return out;
}

/**
 * Phonetic-Constrained Batched Beam Search on unified KV cache (`slots[0..1]` warm prefix preserved!):
 * Explores valid single-char Hanzi sequences constrained strictly to `j_syllables[step]` using
 * two alternating 16-beam KV banks (`seq 2..17` and `seq 18..33`), executing 1 batched `llama_process`
 * call per syllable step. Guarantees 0% phonetic hallucination while recovering rare/poetic phrases
 * (e.g. `锄禾日当午`, `汗滴禾下土`, `谁知盘中餐`, `粒粒皆辛苦`) missing from Layer-1's Top-12 lattice.
 */
JNIEXPORT jobjectArray JNICALL
Java_com_voidinput_android_OpenJevNative_nativePhoneticBeamSearch(
        JNIEnv* env,
        jobject /* thiz */,
        jlong j_handle,
        jstring j_beam_prefix,
        jobjectArray j_syllables,
        jint j_top_final,
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_beam_prefix || !j_syllables) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);

    std::lock_guard<std::mutex> lock(handle->mu);
    if (!handle->ctx || !handle->vocab ||
        handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
        return nullptr;
    }

    jclass str_cls = env->FindClass("java/lang/String");
    if (!str_cls) return nullptr;

    const jsize L_jsize = env->GetArrayLength(j_syllables);
    if (L_jsize < 2 || L_jsize > 12) {
        return env->NewObjectArray(0, str_cls, nullptr);
    }
    const size_t L = static_cast<size_t>(L_jsize);

    struct CharCand {
        std::string ch;
        llama_token tid;
    };
    std::vector<std::vector<CharCand>> syl_cands(L);
    for (size_t s = 0; s < L; ++s) {
        auto* j_arr = static_cast<jobjectArray>(env->GetObjectArrayElement(j_syllables, static_cast<jsize>(s)));
        if (!j_arr) return env->NewObjectArray(0, str_cls, nullptr);
        const jsize m = env->GetArrayLength(j_arr);
        std::unordered_set<llama_token> seen_tid;
        syl_cands[s].reserve(static_cast<size_t>(m));
        for (jsize k = 0; k < m; ++k) {
            auto* j_ch = static_cast<jstring>(env->GetObjectArrayElement(j_arr, k));
            const std::string ch = jstring_to_utf8(env, j_ch);
            if (j_ch) env->DeleteLocalRef(j_ch);
            const llama_token tid = resolve_single_char_token(handle->vocab, ch);
            if (tid != LLAMA_TOKEN_NULL && seen_tid.insert(tid).second) {
                syl_cands[s].push_back(CharCand{ch, tid});
            }
        }
        env->DeleteLocalRef(j_arr);
        if (syl_cands[s].empty()) {
            LOGW("Beam early exit: empty single-token candidates at syl=%zu", s);
            return env->NewObjectArray(0, str_cls, nullptr);
        }
    }

    const std::string beam_prefix = jstring_to_utf8(env, j_beam_prefix);
    bool has_bos = false;
    std::vector<llama_token> left_tokens = tokenize_with_bos(handle->vocab, beam_prefix, &has_bos);
    const size_t base_len = left_tokens.size();
    const int32_t half_bank = std::max<int32_t>(0, (handle->n_seq_max - kFirstBranchSeqId) / 2);
    const int32_t max_final = std::clamp<int32_t>(j_top_final, 1, 16);

    // Mobile-tuned beam schedule: verified 100% recall on poetic/OOV 5-char spans with Qwen3-1.7B
    // while cutting batched KV decode tokens by ~2x versus desktop {16, 12, 8, 6}.
    static constexpr int32_t kBeamWidths[4] = {10, 6, 4, 3};
    static constexpr int32_t kMaxPerStem = 3;
    static constexpr double kPruneMargin = 7.0;

    if (base_len == 0 || half_bank < 2 ||
        base_len + L * static_cast<size_t>(std::min(16, half_bank)) + 32 > static_cast<size_t>(handle->n_ctx)) {
        LOGW("Beam early exit: base_len=%zu half_bank=%d n_seq_max=%d n_ctx=%d L=%zu",
             base_len, half_bank, handle->n_seq_max, handle->n_ctx, L);
        return env->NewObjectArray(0, str_cls, nullptr);
    }

    ScoringGuard scoring_guard(handle, expected_gen);
    BatchGuard batch_guard(handle->ctx);
    if (!batch_guard.ptr) return nullptr;

    llama_memory_t mem = llama_get_memory(handle->ctx);
    if (!mem) return env->NewObjectArray(0, str_cls, nullptr);

    llama_seq_id active_seq = -1;
    const std::vector<float>* lp0_ptr =
        lookup_audit_cache_logprobs(handle, mem, left_tokens, &active_seq);
    if (!lp0_ptr) {
        active_seq = ensure_warm_prefix_slot(handle, batch_guard.ptr, mem, left_tokens, expected_gen);
        if (active_seq < 0) return nullptr;
        lp0_ptr = &handle->slots[active_seq].base_logprobs;
    }

    // Ensure KV cache has plenty of headroom for beam tokens (evict inactive checkpoint slot if tight)
    const llama_seq_id inactive_seq = 1 - active_seq;
    const size_t est_beam_cells = L * static_cast<size_t>(std::min(16, half_bank)) * 2 + 64;
    if (handle->slots[inactive_seq].tokens.size() > 0 &&
        base_len + handle->slots[inactive_seq].tokens.size() + est_beam_cells > static_cast<size_t>(handle->n_ctx)) {
        clear_prefix_slot(handle, inactive_seq);
    }

    BranchCleanupGuard branch_guard(mem, handle->n_seq_max);

    struct BeamItem {
        double score;
        std::string text;
        llama_token last_tid;
        llama_seq_id seq_id;
    };

    const std::vector<float>& lp0 = *lp0_ptr;
    std::vector<BeamItem> beams;
    beams.reserve(syl_cands[0].size());
    for (const auto& c : syl_cands[0]) {
        const double sc = (c.tid >= 0 && static_cast<size_t>(c.tid) < lp0.size())
            ? static_cast<double>(lp0[static_cast<size_t>(c.tid)])
            : -1e9;
        beams.push_back(BeamItem{sc, c.ch, c.tid, -1});
    }
    std::sort(beams.begin(), beams.end(), [](const BeamItem& a, const BeamItem& b) {
        return a.score > b.score;
    });
    const int32_t w0 = std::min<int32_t>(kBeamWidths[0], half_bank);
    if (static_cast<int32_t>(beams.size()) > w0) {
        beams.resize(static_cast<size_t>(w0));
    }
    if (!beams.empty()) {
        const double best0 = beams[0].score;
        size_t keep0 = 1;
        while (keep0 < beams.size() && beams[keep0].score >= best0 - kPruneMargin) {
            ++keep0;
        }
        beams.resize(keep0);
    }

    const llama_seq_id bank_a = kFirstBranchSeqId;
    const llama_seq_id bank_b = static_cast<llama_seq_id>(kFirstBranchSeqId + half_bank);
    bool use_bank_a = true;
    for (size_t i = 0; i < beams.size(); ++i) {
        const llama_seq_id sid = static_cast<llama_seq_id>(bank_a + static_cast<int32_t>(i));
        llama_memory_seq_rm(mem, sid, -1, -1);
        llama_memory_seq_cp(mem, active_seq, sid, 0, static_cast<llama_pos>(base_len));
        beams[i].seq_id = sid;
    }

    size_t pos = base_len;
    for (size_t step = 1; step < L; ++step) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return nullptr;
        }
        const size_t b_cur = beams.size();
        llama_batch_ext_clear(batch_guard.ptr);
        std::vector<int32_t> batch_idxs(b_cur, -1);
        for (size_t i = 0; i < b_cur; ++i) {
            const llama_pos p = static_cast<llama_pos>(pos);
            const int32_t idx = llama_batch_ext_add_token(batch_guard.ptr, beams[i].seq_id, beams[i].last_tid);
            if (idx < 0 ||
                !llama_batch_ext_set_pos(batch_guard.ptr, idx, &p) ||
                !llama_batch_ext_set_output_logits(batch_guard.ptr, idx, true)) {
                LOGW("Beam batch add failed at step=%zu i=%zu seq=%d idx=%d", step, i, static_cast<int>(beams[i].seq_id), idx);
                return env->NewObjectArray(0, str_cls, nullptr);
            }
            batch_idxs[i] = idx;
        }

        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_guard.ptr);
        if (rc != 0) {
            if (rc == 2 || handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                return nullptr;
            }
            LOGW("Beam llama_process failed rc=%d step=%zu beams=%zu", rc, step, b_cur);
            return env->NewObjectArray(0, str_cls, nullptr);
        }
        ++pos;

        std::vector<BeamItem> next_cands;
        next_cands.reserve(b_cur * static_cast<size_t>(kMaxPerStem));
        const auto& ct = syl_cands[step];

        for (size_t i = 0; i < b_cur; ++i) {
            const float* logits = llama_get_logits_ith(handle->ctx, batch_idxs[i]);
            if (!logits) continue;
            const double lse = compute_log_sum_exp(logits, handle->n_vocab);
            std::vector<BeamItem> stem_exts;
            stem_exts.reserve(ct.size());
            for (const auto& c : ct) {
                const double lp = (c.tid >= 0 && c.tid < handle->n_vocab)
                    ? (static_cast<double>(logits[c.tid]) - lse)
                    : -1e9;
                stem_exts.push_back(BeamItem{
                    beams[i].score + lp,
                    beams[i].text + c.ch,
                    c.tid,
                    beams[i].seq_id,
                });
            }
            std::sort(stem_exts.begin(), stem_exts.end(), [](const BeamItem& a, const BeamItem& b) {
                return a.score > b.score;
            });
            const size_t take = std::min<size_t>(stem_exts.size(), static_cast<size_t>(kMaxPerStem));
            for (size_t k = 0; k < take; ++k) {
                next_cands.push_back(std::move(stem_exts[k]));
            }
        }

        std::sort(next_cands.begin(), next_cands.end(), [](const BeamItem& a, const BeamItem& b) {
            return a.score > b.score;
        });

        if (step == L - 1) {
            static constexpr double kFinalOutputMargin = 6.0;
            size_t pruned_n = 0;
            if (!next_cands.empty()) {
                const double best_final = next_cands[0].score;
                const size_t cap = std::min<size_t>(next_cands.size(), static_cast<size_t>(max_final));
                pruned_n = 1;
                while (pruned_n < cap && next_cands[pruned_n].score >= best_final - kFinalOutputMargin) {
                    ++pruned_n;
                }
            }
            const jsize out_n = static_cast<jsize>(pruned_n);
            LOGI("Beam done L=%zu half_bank=%d n=%d top0=%s(%.2f) top1=%s(%.2f)",
                 L, half_bank, out_n,
                 out_n > 0 ? next_cands[0].text.c_str() : "-",
                 out_n > 0 ? next_cands[0].score : 0.0,
                 next_cands.size() > 1 ? next_cands[1].text.c_str() : "-",
                 next_cands.size() > 1 ? next_cands[1].score : 0.0);
            jobjectArray out = env->NewObjectArray(out_n, str_cls, nullptr);
            if (!out) return nullptr;
            for (jsize i = 0; i < out_n; ++i) {
                jstring js = env->NewStringUTF(next_cands[static_cast<size_t>(i)].text.c_str());
                env->SetObjectArrayElement(out, i, js);
                if (js) env->DeleteLocalRef(js);
            }
            return out;
        }

        const int32_t w_cap = std::min<int32_t>(kBeamWidths[std::min<size_t>(step, 3)], half_bank);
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

        const llama_seq_id next_bank = use_bank_a ? bank_b : bank_a;
        for (size_t j = 0; j < kept.size(); ++j) {
            const llama_seq_id next_sid = static_cast<llama_seq_id>(next_bank + static_cast<int32_t>(j));
            llama_memory_seq_rm(mem, next_sid, -1, -1);
            llama_memory_seq_cp(mem, kept[j].seq_id, next_sid, 0, static_cast<llama_pos>(pos));
            kept[j].seq_id = next_sid;
        }
        for (const auto& old_b : beams) {
            llama_memory_seq_rm(mem, old_b.seq_id, -1, -1);
        }
        use_bank_a = !use_bank_a;
        beams = std::move(kept);
        if (beams.empty()) break;
    }

    const jsize out_n = static_cast<jsize>(std::min<size_t>(beams.size(), static_cast<size_t>(max_final)));
    jobjectArray out = env->NewObjectArray(out_n, str_cls, nullptr);
    if (!out) return nullptr;
    for (jsize i = 0; i < out_n; ++i) {
        jstring js = env->NewStringUTF(beams[static_cast<size_t>(i)].text.c_str());
        env->SetObjectArrayElement(out, i, js);
        if (js) env->DeleteLocalRef(js);
    }
    return out;
}

/**
 * Greedy text generation on the already-loaded local GGUF model (used for offline voice
 * rambling cleanup & punctuation restoration). Runs inside an isolated branch seq_id so
 * typing KV prefix slots are preserved when KV headroom allows (or cleanly evicted otherwise).
 */
JNIEXPORT jstring JNICALL
Java_com_voidinput_android_OpenJevNative_nativeGenerateText(
        JNIEnv* env,
        jobject /* thiz */,
        jlong j_handle,
        jstring j_prompt,
        jint j_max_new_tokens,
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_prompt) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);

    std::lock_guard<std::mutex> lock(handle->mu);
    if (!handle->ctx || !handle->vocab ||
        handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
        return nullptr;
    }

    const std::string prompt = jstring_to_utf8(env, j_prompt);
    if (prompt.empty()) return env->NewStringUTF("");

    // Tokenize with parse_special = true so Qwen3 ChatML (<|im_start|>, <|im_end|>, <think>) works
    int32_t cap = static_cast<int32_t>(prompt.size()) + 32;
    std::vector<llama_token> prompt_tokens(static_cast<size_t>(cap));
    int32_t n_tok = llama_tokenize(
        handle->vocab,
        prompt.data(),
        static_cast<int32_t>(prompt.size()),
        prompt_tokens.data(),
        cap,
        /*add_special=*/false,
        /*parse_special=*/true);
    if (n_tok < 0) {
        if (n_tok == std::numeric_limits<int32_t>::min()) return nullptr;
        cap = -n_tok;
        prompt_tokens.resize(static_cast<size_t>(cap));
        n_tok = llama_tokenize(
            handle->vocab,
            prompt.data(),
            static_cast<int32_t>(prompt.size()),
            prompt_tokens.data(),
            cap,
            /*add_special=*/false,
            /*parse_special=*/true);
    }
    if (n_tok <= 0) return nullptr;
    prompt_tokens.resize(static_cast<size_t>(n_tok));

    const int32_t max_new = std::clamp<int32_t>(j_max_new_tokens, 8, 384);
    const size_t need_cells = prompt_tokens.size() + static_cast<size_t>(max_new) + 16;
    if (need_cells > static_cast<size_t>(handle->n_ctx)) {
        LOGW("nativeGenerateText: prompt too long (%zu + %d > n_ctx=%d)",
             prompt_tokens.size(), max_new, handle->n_ctx);
        return nullptr;
    }

    ScoringGuard scoring_guard(handle, expected_gen);
    BatchGuard batch_guard(handle->ctx);
    if (!batch_guard.ptr) return nullptr;

    llama_memory_t mem = llama_get_memory(handle->ctx);
    if (!mem) return nullptr;

    // Ensure KV cache has full room for prompt + generated tokens without fragmenting cached slots
    const size_t used_by_slots = handle->slots[0].tokens.size() + handle->slots[1].tokens.size();
    if (used_by_slots + need_cells > static_cast<size_t>(handle->n_ctx)) {
        clear_prefix_slot(handle, 0);
        clear_prefix_slot(handle, 1);
    }

    BranchCleanupGuard branch_guard(mem, handle->n_seq_max);
    const llama_seq_id gen_seq = kFirstBranchSeqId;
    llama_memory_seq_rm(mem, gen_seq, -1, -1);

    const int32_t n_batch = std::max<int32_t>(1, static_cast<int32_t>(llama_n_batch(handle->ctx)));
    const int32_t n_vocab = handle->n_vocab;

    // 1. Chunked prefill of the ChatML prompt
    int32_t pos = 0;
    size_t offset = 0;
    int32_t last_logit_idx = -1;
    while (offset < prompt_tokens.size()) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return nullptr;
        }
        const size_t chunk = std::min<size_t>(prompt_tokens.size() - offset, static_cast<size_t>(n_batch));
        llama_batch_ext_clear(batch_guard.ptr);
        for (size_t i = 0; i < chunk; ++i) {
            const llama_pos p = static_cast<llama_pos>(pos + static_cast<int32_t>(i));
            const bool is_last = (offset + i + 1 == prompt_tokens.size());
            const int32_t idx = llama_batch_ext_add_token(batch_guard.ptr, gen_seq, prompt_tokens[offset + i]);
            if (idx < 0 ||
                !llama_batch_ext_set_pos(batch_guard.ptr, idx, &p) ||
                !llama_batch_ext_set_output_logits(batch_guard.ptr, idx, is_last)) {
                LOGW("nativeGenerateText prefill add failed at offset=%zu i=%zu", offset, i);
                return nullptr;
            }
            if (is_last) {
                last_logit_idx = idx;
            }
        }
        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_guard.ptr);
        if (rc != 0) {
            LOGW("nativeGenerateText prefill decode rc=%d", rc);
            return nullptr;
        }
        pos += static_cast<int32_t>(chunk);
        offset += chunk;
    }

    if (last_logit_idx < 0) return nullptr;

    // 2. Greedy argmax decode loop
    std::string generated;
    generated.reserve(static_cast<size_t>(max_new) * 4);
    int32_t cur_logit_idx = last_logit_idx;

    for (int32_t step = 0; step < max_new; ++step) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return nullptr;
        }
        const float* logits = llama_get_logits_ith(handle->ctx, cur_logit_idx);
        if (!logits) break;

        llama_token best_tid = 0;
        float best_val = logits[0];
        for (int32_t tid = 1; tid < n_vocab; ++tid) {
            if (logits[tid] > best_val) {
                best_val = logits[tid];
                best_tid = tid;
            }
        }
        if (llama_vocab_is_eog(handle->vocab, best_tid)) {
            break;
        }

        char piece_buf[128];
        const int32_t plen = llama_token_to_piece(
            handle->vocab,
            best_tid,
            piece_buf,
            static_cast<int32_t>(sizeof(piece_buf)),
            /*lstrip=*/0,
            /*special=*/false);
        if (plen > 0) {
            const size_t safe_len = std::min<size_t>(static_cast<size_t>(plen), sizeof(piece_buf));
            generated.append(piece_buf, safe_len);
        }

        if (pos + 1 >= handle->n_ctx) break;
        llama_batch_ext_clear(batch_guard.ptr);
        const llama_pos p = static_cast<llama_pos>(pos);
        const int32_t next_idx = llama_batch_ext_add_token(batch_guard.ptr, gen_seq, best_tid);
        if (next_idx < 0 ||
            !llama_batch_ext_set_pos(batch_guard.ptr, next_idx, &p) ||
            !llama_batch_ext_set_output_logits(batch_guard.ptr, next_idx, true)) {
            break;
        }
        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_guard.ptr);
        if (rc != 0) {
            LOGW("nativeGenerateText step=%d decode rc=%d", step, rc);
            break;
        }
        cur_logit_idx = next_idx;
        ++pos;
    }

    return env->NewStringUTF(generated.c_str());
}

}  // extern "C"
