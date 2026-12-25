package com.voidinput.android

/**
 * JNI binding to the native 16KB-page-aligned llama.cpp conditional logprob scoring library
 * (`libvoidinput_openjev.so`). Falls back gracefully when running JVM unit tests on desktop.
 */
object OpenJevNative {
    val isAvailable: Boolean = try {
        System.loadLibrary("voidinput_openjev")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    @JvmStatic
    external fun nativeLoadModel(modelPath: String, nCtx: Int, nThreads: Int): Long

    @JvmStatic
    external fun nativeCancel(handle: Long)

    @JvmStatic
    external fun nativeRelease(handle: Long)

    @JvmStatic
    external fun nativeScoreCandidates(
        handle: Long,
        prefix: String,
        tails: Array<String>,
        keepIndex: Int,
        expectedGen: Long,
    ): DoubleArray?

    @JvmStatic
    external fun nativeScoreCandidatesWithSpanStats(
        handle: Long,
        prefix: String,
        beamPrefix: String,
        tails: Array<String>,
        optTexts: Array<String>,
        expectedGen: Long,
    ): DoubleArray?

    @JvmStatic
    external fun nativePhoneticBeamSearch(
        handle: Long,
        beamPrefix: String,
        syllables: Array<Array<String>>,
        topFinal: Int,
        expectedGen: Long,
    ): Array<String>?

    @JvmStatic
    external fun nativeAuditSpans(
        handle: Long,
        fullPrompt: String,
        spanStartBytes: IntArray,
        spanEndBytes: IntArray,
        expectedGen: Long,
    ): DoubleArray?

    @JvmStatic
    external fun nativeGenerateText(
        handle: Long,
        prompt: String,
        maxNewTokens: Int,
        expectedGen: Long,
    ): String?

    @JvmStatic
    external fun nativeGetCurrentGen(handle: Long): Long
}
