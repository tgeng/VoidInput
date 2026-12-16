#include <android/log.h>
#include <jni.h>
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#define LOG_TAG "VoidInputOpenJev"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

std::once_flag g_backend_init_once;

constexpr int32_t kNumPrefixSlots = 2;
constexpr llama_seq_id kFirstBranchSeqId = kNumPrefixSlots;
constexpr int32_t kRequestedSeqMax = 16;
constexpr size_t kMaxCheckpointTokens = 384;

void android_llama_log_callback(enum ggml_log_level level, const char* text, void* /* user_data */) {
    if (!text) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "%s", text);
    }
}

struct PrefixSlot {
    std::vector<llama_token> tokens;
    std::vector<float> base_logprobs;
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
    out_lp.resize(static_cast<size_t>(n_vocab));
    if (!logits || n_vocab <= 0) return;

    float max_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_val));
    }
    const double log_z = static_cast<double>(max_val) + std::log(sum_exp > 0.0 ? sum_exp : 1.0);
    for (int32_t i = 0; i < n_vocab; ++i) {
        out_lp[static_cast<size_t>(i)] = static_cast<float>(static_cast<double>(logits[i]) - log_z);
    }
}

double log_softmax_at(const float* logits, int32_t n_vocab, llama_token target) {
    if (!logits || target < 0 || target >= n_vocab) {
        return -1e9;
    }
    float max_val = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > max_val) {
            max_val = logits[i];
        }
    }
    double sum_exp = 0.0;
    for (int32_t i = 0; i < n_vocab; ++i) {
        sum_exp += std::exp(static_cast<double>(logits[i] - max_val));
    }
    const double log_z = static_cast<double>(max_val) + std::log(sum_exp > 0.0 ? sum_exp : 1.0);
    return static_cast<double>(logits[target]) - log_z;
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
        double* out_logprob_sum) {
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
            sum += log_softmax_at(logits, handle->n_vocab, tokens[target_idx]);
        }
        offset += chunk;
    }

    *out_logprob_sum = sum;
    return true;
}

struct ParallelBranchSlotRef {
    size_t wave_idx;
    llama_token target_tok;
    int32_t batch_idx;
};

/**
 * Evaluate multiple candidates' diverging tails in parallel inside a SINGLE physical ubatch
 * (`llama_process` call) by sharing the prefix KV cells zero-copy across branch sequence IDs
 * (`kFirstBranchSeqId .. n_seq_max - 1`) via `llama_memory_seq_cp`.
 * Amortizes GGUF model weight reads across up to 14 branches simultaneously (~2-4x speedup on mobile CPU).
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
        std::vector<double>& scores) {
    if (multi_cands.empty()) return true;

    const int32_t max_branches = std::max<int32_t>(1, handle->n_seq_max - kFirstBranchSeqId);
    const llama_seq_id inactive_seq = (active_seq == 0) ? 1 : 0;

    auto compute_avail_kv = [&]() -> size_t {
        const size_t active_used = lcp;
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
            const bool ok = score_sequence_range(
                handle,
                batch,
                sid,
                tokenized[first_cand],
                lcp,
                tokenized[first_cand].size() - 1,
                expected_gen,
                &tail_lp);
            if (sid != active_seq) {
                llama_memory_seq_rm(mem, sid, -1, -1);
            } else if (mem) {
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
                refs.push_back(ParallelBranchSlotRef{w, seq[pos_idx + 1], b_idx});
            }
        }

        int32_t rc = -1;
        if (batch_ok) {
            rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        }

        if (batch_ok && rc == 0) {
            bool logits_ok = true;
            std::vector<double> wave_sums(wave_count, 0.0);
            for (const auto& ref : refs) {
                const float* logits = llama_get_logits_ith(handle->ctx, ref.batch_idx);
                if (!logits) {
                    LOGW("Null logits in parallel wave at batch_idx=%d", ref.batch_idx);
                    logits_ok = false;
                    break;
                }
                wave_sums[ref.wave_idx] += log_softmax_at(logits, handle->n_vocab, ref.target_tok);
            }
            for (size_t w = 0; w < wave_count; ++w) {
                const llama_seq_id sid = static_cast<llama_seq_id>(kFirstBranchSeqId + static_cast<int32_t>(w));
                llama_memory_seq_rm(mem, sid, -1, -1);
            }
            if (logits_ok) {
                for (size_t w = 0; w < wave_count; ++w) {
                    scores[multi_cands[cursor + w]] += wave_sums[w];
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
            const bool ok = score_sequence_range(
                handle,
                batch,
                sid,
                tokenized[cand_idx],
                lcp,
                tokenized[cand_idx].size() - 1,
                expected_gen,
                &tail_lp);
            llama_memory_seq_rm(mem, sid, -1, -1);
            if (!ok) return false;
            scores[cand_idx] += tail_lp;
        }
        cursor = wave_end;
    }

    return true;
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

    auto make_base_cparams = [&]() {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = target_ctx;
        cp.n_batch = 512;
        cp.n_ubatch = 256;
        cp.n_seq_max = static_cast<uint32_t>(kRequestedSeqMax);
        cp.n_outputs_max = 0;  // 0 => full n_batch output logit slots for parallel branch waves
        cp.n_threads = clamped_threads;
        cp.n_threads_batch = clamped_threads;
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
    LOGI("Loaded GGUF model [%s]: n_ctx=%d n_batch=%d n_ubatch=%d n_seq_max=%d n_vocab=%d threads=%d",
         kv_profile, handle->n_ctx, handle->n_batch, handle->n_ubatch,
         handle->n_seq_max, handle->n_vocab, clamped_threads);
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
        jlong j_expected_gen) {
    if (j_handle == 0L || !j_prefix || !j_tails) return nullptr;
    auto* handle = reinterpret_cast<OpenJevNativeHandle*>(j_handle);
    const int64_t expected_gen = static_cast<int64_t>(j_expected_gen);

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

    auto compute_lcp = [](const std::vector<std::vector<llama_token>>& seqs, size_t cur_min_len) -> size_t {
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
    };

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

    // Dual-slot persistent KV-cache + base logprobs reuse across questions, fixpoint passes, and typing!
    std::vector<llama_token> lcp_tokens(
        tokenized[0].begin(),
        tokenized[0].begin() + static_cast<std::ptrdiff_t>(lcp));

    llama_seq_id active_seq = -1;
    for (int32_t s = 0; s < kNumPrefixSlots; ++s) {
        const auto& slot = handle->slots[s];
        if (slot.tokens.size() == lcp &&
            slot.base_logprobs.size() == static_cast<size_t>(handle->n_vocab) &&
            slot.tokens == lcp_tokens) {
            active_seq = s;
            break;
        }
    }

    if (active_seq < 0) {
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
    }

    const std::vector<float>& base_logprobs = handle->slots[active_seq].base_logprobs;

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

    // Step 2: Score all remaining multi-token candidate tails in parallel waves via unified KV cache!
    if (!score_tails_batched(
            handle,
            batch_guard.ptr,
            mem,
            active_seq,
            lcp,
            tokenized,
            multi_cands,
            expected_gen,
            scores)) {
        return nullptr;
    }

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

    const llama_seq_id other_seq = 1 - dst_seq;
    if (handle->slots[other_seq].tokens.size() > 0 &&
        tokens.size() + handle->slots[other_seq].tokens.size() + 128 > static_cast<size_t>(handle->n_ctx)) {
        clear_prefix_slot(handle, other_seq);
    }

    std::vector<double> surprisal(tokens.size(), 0.0);
    const size_t max_chunk = static_cast<size_t>(std::max<int32_t>(1, handle->n_batch));
    size_t offset = shared;
    // Decode up to tokens.size() - 1 (last token doesn't need logits, and keeping full tokens in KV cache
    // maximizes prefix reuse across all Stage-2 questions!).
    while (offset < tokens.size()) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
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
                return nullptr;
            }
            const size_t next_tok_idx = pos_idx + 1;
            if (next_tok_idx >= first_audit_tok && next_tok_idx < tokens.size()) {
                if (!llama_batch_ext_set_output_logits(batch_guard.ptr, idx, true)) {
                    return nullptr;
                }
                logit_targets.emplace_back(idx, next_tok_idx);
            }
        }

        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch_guard.ptr);
        if (rc != 0) {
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
            const double lp = log_softmax_at(logits, handle->n_vocab, tokens[pair.second]);
            surprisal[pair.second] = std::max(0.0, -lp);
        }

        auto& cached = handle->slots[dst_seq].tokens;
        cached.insert(
            cached.end(),
            tokens.begin() + static_cast<std::ptrdiff_t>(offset),
            tokens.begin() + static_cast<std::ptrdiff_t>(offset + chunk));
        offset += chunk;
    }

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

}  // extern "C"
