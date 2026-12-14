package com.voidinput.android

import android.content.Context
import android.util.Log

/**
 * JNI bridge for VoidInput's C++17 zero-copy `mmap` binary N-gram Language Model (`libvoidinput_lm.so`).
 *
 * Maps `assets/voidinput-lm.bin` directly out of the APK without copying or inflating into
 * QuickJS heap memory (~0 MB JS heap, <0.5ms startup, O(log N) bit-identical double lookups).
 * Gracefully degrades to unavailable when running inside plain JVM unit tests.
 */
object VoidInputLmNative {
    private const val TAG = "VoidInputLmNative"
    private const val ASSET_NAME = "voidinput-lm.bin"

    val isAvailable: Boolean = try {
        System.loadLibrary("voidinput_lm")
        true
    } catch (_: UnsatisfiedLinkError) {
        false
    } catch (_: Throwable) {
        false
    }

    @Volatile
    var isLoaded: Boolean = false
        private set

    fun ensureLoaded(context: Context): Boolean {
        if (!isAvailable) return false
        if (isLoaded) return true
        return try {
            context.assets.openFd(ASSET_NAME).use { afd ->
                val ok = nativeLoadFromAssetFd(
                    afd.parcelFileDescriptor.fd,
                    afd.startOffset,
                    afd.length,
                )
                isLoaded = ok
                if (!ok) {
                    Log.e(TAG, "Failed to mmap $ASSET_NAME")
                }
                ok
            }
        } catch (t: Throwable) {
            Log.e(TAG, "Unable to openFd $ASSET_NAME for zero-copy mmap", t)
            false
        }
    }

    fun lookup(tableId: Int, left: String, right: String): Double {
        if (!isLoaded) return Double.NaN
        return nativeLookup(tableId, left, right)
    }

    fun getTableSizes(): IntArray {
        if (!isLoaded) return IntArray(6)
        return nativeGetTableSizes()
    }

    fun close() {
        if (!isAvailable || !isLoaded) return
        isLoaded = false
        nativeClose()
    }

    private external fun nativeLoadFromAssetFd(fd: Int, offset: Long, length: Long): Boolean
    private external fun nativeLookup(tableId: Int, left: String, right: String): Double
    private external fun nativeGetTableSizes(): IntArray
    private external fun nativeClose()
}
