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

void android_llama_log_callback(enum ggml_log_level level, const char* text, void* /* user_data */) {
    if (!text) return;
    if (level == GGML_LOG_LEVEL_ERROR) {
        __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, "%s", text);
    } else if (level == GGML_LOG_LEVEL_WARN) {
        __android_log_print(ANDROID_LOG_WARN, LOG_TAG, "%s", text);
    }
}

struct OpenJevNativeHandle {
    std::mutex mu;
    std::atomic<int64_t> cancel_gen{0};
    std::atomic<int64_t> active_expected_gen{0};
    std::atomic<bool> in_scoring{false};

    llama_model* model = nullptr;
    llama_context* ctx = nullptr;
    const llama_vocab* vocab = nullptr;
    int32_t n_ctx = 1024;
    int32_t n_batch = 512;
    int32_t n_vocab = 0;

    std::vector<llama_token> cached_prefix;
    std::vector<float> cached_base_logprobs;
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

void reset_kv_cache(OpenJevNativeHandle* handle) {
    if (handle->ctx) {
        llama_memory_t mem = llama_get_memory(handle->ctx);
        if (mem) {
            llama_memory_clear(mem, false);
        }
    }
    handle->cached_prefix.clear();
    handle->cached_base_logprobs.clear();
}

bool decode_prefix_slice(
        OpenJevNativeHandle* handle,
        llama_batch_ext* batch,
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
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[global_idx]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) {
                LOGE("Failed to add prefix token at pos=%d", static_cast<int>(pos));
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
                LOGE("Prefix llama_process failed rc=%d", rc);
            }
            reset_kv_cache(handle);
            return false;
        }
        // Keep partial prefix recorded cleanly so interrupted prefills can still be reused.
        handle->cached_prefix.insert(
            handle->cached_prefix.end(),
            tokens.begin() + static_cast<std::ptrdiff_t>(start_idx + offset),
            tokens.begin() + static_cast<std::ptrdiff_t>(start_idx + offset + chunk));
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
        const std::vector<llama_token>& tokens,
        size_t feed_start,
        size_t feed_end,
        int64_t expected_gen,
        double* out_logprob_sum) {
    // Evaluates tokens[feed_start .. feed_end - 1] and sums log P(tokens[pos + 1] | tokens[0 .. pos]).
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
        for (size_t k = 0; k < chunk; ++k) {
            const size_t seq_idx = feed_start + offset + k;
            const llama_pos pos = static_cast<llama_pos>(seq_idx);
            const int32_t idx = llama_batch_ext_add_token(batch, 0, tokens[seq_idx]);
            if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, true)) {
                LOGE("Failed to populate candidate tail batch at pos=%d", static_cast<int>(pos));
                return false;
            }
        }

        const int32_t rc = llama_process(handle->ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            if (rc != 2) {
                LOGE("Tail llama_process failed rc=%d", rc);
            }
            return false;
        }

        for (size_t k = 0; k < chunk; ++k) {
            const size_t target_idx = feed_start + offset + k + 1;
            const float* logits = llama_get_logits_ith(handle->ctx, static_cast<int32_t>(k));
            if (!logits) {
                LOGE("Null logits at batch index %zu", k);
                return false;
            }
            sum += log_softmax_at(logits, handle->n_vocab, tokens[target_idx]);
        }
        offset += chunk;
    }

    *out_logprob_sum = sum;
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

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(std::clamp<int32_t>(j_n_ctx, 256, 2048));
    cparams.n_batch = 512;
    cparams.n_ubatch = 256;
    const int32_t clamped_threads = std::clamp<int32_t>(j_n_threads, 1, 6);
    cparams.n_threads = clamped_threads;
    cparams.n_threads_batch = clamped_threads;
    cparams.no_perf = true;
    cparams.abort_callback = abort_scoring_callback;
    cparams.abort_callback_data = handle;

    llama_context* ctx = llama_init_from_model(model, cparams);
    if (!ctx || !handle->vocab || handle->n_vocab <= 0) {
        LOGE("nativeLoadModel: failed to create llama_context (n_ctx=%u, n_vocab=%d)",
             cparams.n_ctx, handle->n_vocab);
        if (ctx) llama_free(ctx);
        llama_model_free(model);
        delete handle;
        return 0L;
    }

    handle->ctx = ctx;
    handle->n_ctx = static_cast<int32_t>(llama_n_ctx(ctx));
    handle->n_batch = static_cast<int32_t>(llama_n_batch(ctx));
    LOGI("Loaded GGUF model: n_ctx=%d n_batch=%d n_vocab=%d threads=%d",
         handle->n_ctx, handle->n_batch, handle->n_vocab, clamped_threads);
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
        handle->cached_prefix.clear();
        handle->cached_base_logprobs.clear();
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

    // Context overflow guard: left-truncate prefix (preserving BOS if present) so decode never exceeds n_ctx.
    const size_t max_tokens = static_cast<size_t>(std::max<int32_t>(64, handle->n_ctx - 8));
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

    // Fallback path when candidates share 0 leading tokens (e.g. truncated or degenerate input).
    if (lcp == 0) {
        for (jsize i = 0; i < n_cands; ++i) {
            if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
                return nullptr;
            }
            const auto& seq = tokenized[static_cast<size_t>(i)];
            if (seq.size() <= 1) {
                scores[static_cast<size_t>(i)] = 0.0;
                continue;
            }
            reset_kv_cache(handle);
            double lp = 0.0;
            if (!score_sequence_range(handle, batch_guard.ptr, seq, 0, seq.size() - 1, expected_gen, &lp)) {
                reset_kv_cache(handle);
                return nullptr;
            }
            scores[static_cast<size_t>(i)] = lp;
        }
        reset_kv_cache(handle);
        jdoubleArray out = env->NewDoubleArray(n_cands);
        if (out) env->SetDoubleArrayRegion(out, 0, n_cands, scores.data());
        return out;
    }

    // Persistent KV-cache + base logprobs reuse across questions and typing requests!
    std::vector<llama_token> lcp_tokens(
        tokenized[0].begin(),
        tokenized[0].begin() + static_cast<std::ptrdiff_t>(lcp));

    size_t shared = 0;
    const size_t max_match = std::min(handle->cached_prefix.size(), lcp);
    while (shared < max_match && handle->cached_prefix[shared] == lcp_tokens[shared]) {
        ++shared;
    }

    const bool exact_cache_hit =
        (shared == lcp) &&
        (handle->cached_prefix.size() == lcp) &&
        (handle->cached_base_logprobs.size() == static_cast<size_t>(handle->n_vocab));

    if (!exact_cache_hit) {
        // Re-evaluate at least position lcp - 1 when lcp is a strict prefix of cached_prefix.
        if (shared == lcp) {
            shared = lcp > 0 ? lcp - 1 : 0;
        }

        if (shared > 0 && mem) {
            const llama_pos pos_max = llama_memory_seq_pos_max(mem, 0);
            if (pos_max < static_cast<llama_pos>(shared - 1)) {
                llama_memory_clear(mem, false);
                shared = 0;
            } else if (pos_max >= static_cast<llama_pos>(shared)) {
                if (!llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(shared), -1)) {
                    llama_memory_clear(mem, false);
                    shared = 0;
                }
            }
        } else if (mem) {
            llama_memory_clear(mem, false);
        }

        handle->cached_prefix.resize(shared);
        handle->cached_base_logprobs.clear();

        int32_t last_batch_idx = -1;
        if (!decode_prefix_slice(
                handle,
                batch_guard.ptr,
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
            reset_kv_cache(handle);
            return nullptr;
        }
        compute_log_softmax(base_logits, handle->n_vocab, handle->cached_base_logprobs);
    }

    const std::vector<float> base_logprobs = handle->cached_base_logprobs;

    // Score each candidate's diverging tail against cached prefix + KV cache.
    for (jsize i = 0; i < n_cands; ++i) {
        if (handle->cancel_gen.load(std::memory_order_acquire) != expected_gen) {
            return nullptr;
        }
        const auto& seq = tokenized[static_cast<size_t>(i)];
        if (seq.size() <= lcp) {
            scores[static_cast<size_t>(i)] = 0.0;
            continue;
        }

        const llama_token first_tok = seq[lcp];
        double total_lp = (first_tok >= 0 && static_cast<size_t>(first_tok) < base_logprobs.size())
                              ? static_cast<double>(base_logprobs[static_cast<size_t>(first_tok)])
                              : -1e9;

        const size_t tail_len = seq.size() - lcp;
        if (tail_len > 1) {
            double tail_lp = 0.0;
            const bool ok = score_sequence_range(
                handle,
                batch_guard.ptr,
                seq,
                lcp,
                seq.size() - 1,
                expected_gen,
                &tail_lp);

            // Always trim KV cache back to lcp (or rebuild if partial trim unsupported) before returning.
            bool trimmed = mem && llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(lcp), -1);
            if (!trimmed) {
                reset_kv_cache(handle);
                if (ok && (i + 1 < n_cands)) {
                    int32_t unused_idx = -1;
                    if (!decode_prefix_slice(
                            handle,
                            batch_guard.ptr,
                            lcp_tokens,
                            0,
                            lcp,
                            /*want_last_logits=*/false,
                            expected_gen,
                            &unused_idx)) {
                        return nullptr;
                    }
                }
            }

            if (!ok) {
                return nullptr;
            }
            total_lp += tail_lp;
        }
        scores[static_cast<size_t>(i)] = total_lp;
    }

    jdoubleArray out = env->NewDoubleArray(n_cands);
    if (out) {
        env->SetDoubleArrayRegion(out, 0, n_cands, scores.data());
    }
    return out;
}

}  // extern "C"
