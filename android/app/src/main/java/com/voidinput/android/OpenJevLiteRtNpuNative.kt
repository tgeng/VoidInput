package com.voidinput.android

/**
 * JNI binding to the native 16KB-page-aligned LiteRT `CompiledModel` System-1 NPU engine
 * (`libvoidinput_litert_npu.so`), which dynamically loads `libLiteRt.so` and dispatches
 * Google Tensor G6 AOT `.tflite` subgraphs directly for raw-logit conditional logprob scoring
 * (bypassing LiteRT-LM's generative chat/regex wrapper).
 *
 * Falls back gracefully (`isAvailable = false`) when running JVM unit tests on desktop.
 */
object OpenJevLiteRtNpuNative {
    val isAvailable: Boolean = try {
        System.loadLibrary("voidinput_litert_npu")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    /**
     * Load a LiteRT split-cache model bundle (either a directory containing `model*.tflite`,
     * optional `embedder*.tflite` / `auxiliary.tflite`, and `tokenizer.json`, or a direct path
     * to `model*.tflite`).
     *
     * @param modelPath Path to model directory or `.tflite` file.
     * @param nativeLibraryDir App `nativeLibraryDir` containing `libLiteRtDispatch_GoogleTensor.so`.
     * @param cacheDir Optional writable cache directory for LiteRT compiler cache.
     * @return Opaque native handle (`0L` on failure).
     */
    @JvmStatic
    external fun nativeLoadModel(
        modelPath: String,
        nativeLibraryDir: String,
        cacheDir: String,
    ): Long

    @JvmStatic
    external fun nativeCancel(handle: Long)

    @JvmStatic
    external fun nativeRelease(handle: Long)

    @JvmStatic
    external fun nativeGetCurrentGen(handle: Long): Long

    /**
     * Return a human-readable / diagnostic summary of the loaded LiteRT `CompiledModel`
     * (accelerator status, prefill signature, cache length, vocab size).
     */
    @JvmStatic
    external fun nativeGetBackendInfo(handle: Long): String

    /**
     * Stage-1 Single-Pass Full-Sentence Surprisal Audit via LiteRT `prefill` / `decode` raw logits.
     * Warms the split KV prefix cache and returns per-span suspicion scores (`double[spanStartBytes.size]`).
     */
    @JvmStatic
    external fun nativeNpuAuditSpans(
        handle: Long,
        fullPrompt: String,
        spanStartBytes: IntArray,
        spanEndBytes: IntArray,
        expectedGen: Long,
    ): DoubleArray?

    /**
     * Direct conditional logprob scoring `log P(tail | prefix)` for each candidate tail.
     */
    @JvmStatic
    external fun nativeNpuScoreCandidates(
        handle: Long,
        prefix: String,
        tails: Array<String>,
        expectedGen: Long,
    ): DoubleArray?

    /**
     * Direct conditional logprob scoring returning `[score_0..score_{n-1}, bestMeanNll, bestMaxNormNll, alignedBpLcp]`
     * (length `tails.size + 3`), matching `OpenJevNative.nativeScoreCandidatesWithSpanStats` exactly.
     */
    @JvmStatic
    external fun nativeNpuScoreCandidatesWithSpanStats(
        handle: Long,
        prefix: String,
        beamPrefix: String,
        tails: Array<String>,
        optTexts: Array<String>,
        expectedGen: Long,
    ): DoubleArray?

    /**
     * Phonetic-constrained beam search reading raw NPU `decode` logits, strictly constrained
     * to `syllables[step]` (0% hallucination).
     */
    @JvmStatic
    external fun nativeNpuPhoneticBeamSearch(
        handle: Long,
        beamPrefix: String,
        syllables: Array<Array<String>>,
        topFinal: Int,
        expectedGen: Long,
    ): Array<String>?
}
