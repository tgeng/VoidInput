package com.voidinput.android

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * Hardware-backed Android Keystore AES-256-GCM helper for protecting user-supplied credentials
 * (such as the optional Gemini API Key) at rest inside private `SharedPreferences`.
 *
 * - Seamlessly reads legacy plaintext values (transparently upgraded on next save).
 * - Gracefully falls back to plaintext if AndroidKeyStore is unavailable (e.g. JVM unit tests).
 */
object SecretStore {
    private const val ANDROID_KEYSTORE = "AndroidKeyStore"
    private const val KEY_ALIAS = "voidinput_secret_aes_v1"
    private const val TRANSFORMATION = "AES/GCM/NoPadding"
    private const val GCM_IV_BYTES = 12
    private const val GCM_TAG_BITS = 128
    private const val PREFIX = "v1:"
    private val lock = Any()

    private fun getOrCreateKey(): SecretKey? {
        return try {
            val ks = KeyStore.getInstance(ANDROID_KEYSTORE).apply { load(null) }
            val existing = ks.getKey(KEY_ALIAS, null) as? SecretKey
            if (existing != null) return existing
            val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, ANDROID_KEYSTORE)
            val spec = KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT,
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
            gen.init(spec)
            gen.generateKey()
        } catch (_: Throwable) {
            null
        }
    }

    fun isEncrypted(stored: String): Boolean = stored.startsWith(PREFIX)

    fun encrypt(plain: String): String {
        val trimmed = plain.trim()
        if (trimmed.isEmpty()) return ""
        synchronized(lock) {
            val key = getOrCreateKey() ?: return trimmed
            return try {
                val cipher = Cipher.getInstance(TRANSFORMATION)
                cipher.init(Cipher.ENCRYPT_MODE, key)
                val iv = cipher.iv
                val encrypted = cipher.doFinal(trimmed.toByteArray(Charsets.UTF_8))
                val combined = ByteArray(iv.size + encrypted.size)
                System.arraycopy(iv, 0, combined, 0, iv.size)
                System.arraycopy(encrypted, 0, combined, iv.size, encrypted.size)
                PREFIX + Base64.encodeToString(combined, Base64.NO_WRAP)
            } catch (_: Throwable) {
                trimmed
            }
        }
    }

    fun decrypt(stored: String): String {
        val trimmed = stored.trim()
        if (trimmed.isEmpty()) return ""
        if (!trimmed.startsWith(PREFIX)) return trimmed
        synchronized(lock) {
            val key = getOrCreateKey() ?: return ""
            return try {
                val combined = Base64.decode(trimmed.removePrefix(PREFIX), Base64.NO_WRAP)
                if (combined.size <= GCM_IV_BYTES) return ""
                val iv = combined.copyOfRange(0, GCM_IV_BYTES)
                val cipherBytes = combined.copyOfRange(GCM_IV_BYTES, combined.size)
                val cipher = Cipher.getInstance(TRANSFORMATION)
                cipher.init(Cipher.DECRYPT_MODE, key, GCMParameterSpec(GCM_TAG_BITS, iv))
                String(cipher.doFinal(cipherBytes), Charsets.UTF_8).trim()
            } catch (_: Throwable) {
                ""
            }
        }
    }
}
