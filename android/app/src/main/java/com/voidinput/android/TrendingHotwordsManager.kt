package com.voidinput.android

import android.content.Context
import android.net.ConnectivityManager
import android.net.NetworkCapabilities
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

data class TrendingHotwordsStatus(
    val zhCount: Int = 0,
    val enCount: Int = 0,
    val updatedAtIso: String = "",
    val lastSyncEpochMs: Long = 0L,
    val etag: String = "",
)

data class TrendingSyncResult(
    val ok: Boolean,
    val updated: Boolean,
    val message: String,
    val status: TrendingHotwordsStatus,
)

/**
 * Privacy-preserving, read-only daily trending hotwords syncer for VoidInput.
 *
 * - Fetches a compact static JSON (~20-50 KB) generated daily by GitHub Actions from public
 *   Wikipedia Pageviews, Google Trends RSS, and public hot boards.
 * - Uses `If-None-Match` (ETag) so unchanged days transfer 0 bytes (`HTTP 304`).
 * - Sends zero user data, identifiers, or keystrokes; stored strictly inside `context.filesDir`.
 */
object TrendingHotwordsManager {
    private const val DIR_NAME = "hotwords"
    private const val DATA_FILE_NAME = "trending_hotwords.json"
    private const val META_FILE_NAME = "trending_meta.json"
    private const val MAX_PAYLOAD_BYTES = 512 * 1024
    private const val CONNECT_TIMEOUT_MS = 6_000
    private const val READ_TIMEOUT_MS = 10_000
    const val SYNC_INTERVAL_MS = 24L * 60L * 60L * 1000L

    private val ENDPOINTS = listOf(
        "https://cdn.jsdelivr.net/gh/tgeng/VoidInput@main/data/hotwords-latest.json",
        "https://raw.githubusercontent.com/tgeng/VoidInput/main/data/hotwords-latest.json",
    )

    private val fileLock = Any()

    private fun hotwordsDir(context: Context): File =
        File(context.applicationContext.filesDir, DIR_NAME).apply {
            if (!exists()) mkdirs()
        }

    fun dataFile(context: Context): File = File(hotwordsDir(context), DATA_FILE_NAME)

    private fun metaFile(context: Context): File = File(hotwordsDir(context), META_FILE_NAME)

    fun loadCachedJson(context: Context): String? = synchronized(fileLock) {
        val file = dataFile(context)
        if (!file.isFile || file.length() <= 2L || file.length() > MAX_PAYLOAD_BYTES) return null
        return runCatching { file.readText(Charsets.UTF_8) }.getOrNull()
    }

    fun readStatus(context: Context): TrendingHotwordsStatus = synchronized(fileLock) {
        val mf = metaFile(context)
        if (mf.isFile) {
            runCatching {
                val obj = JSONObject(mf.readText(Charsets.UTF_8))
                return TrendingHotwordsStatus(
                    zhCount = obj.optInt("zhCount", 0),
                    enCount = obj.optInt("enCount", 0),
                    updatedAtIso = obj.optString("updatedAt", ""),
                    lastSyncEpochMs = obj.optLong("lastSyncMs", 0L),
                    etag = obj.optString("etag", ""),
                )
            }
        }
        val cached = loadCachedJson(context) ?: return TrendingHotwordsStatus()
        return parseAndValidatePayload(cached) ?: TrendingHotwordsStatus()
    }

    /**
     * Pure schema validator and metadata extractor for `hotwords-latest.json`.
     * Rejects malformed JSON, wrong schema versions, or oversized payloads.
     */
    fun parseAndValidatePayload(rawJson: String): TrendingHotwordsStatus? {
        if (rawJson.isBlank() || rawJson.length > MAX_PAYLOAD_BYTES) return null
        return try {
            val root = JSONObject(rawJson)
            if (root.optInt("version", 0) < 1) return null
            val zh = root.optJSONArray("zh") ?: return null
            val en = root.optJSONArray("en") ?: return null
            TrendingHotwordsStatus(
                zhCount = zh.length(),
                enCount = en.length(),
                updatedAtIso = root.optString("updatedAt", ""),
            )
        } catch (_: Throwable) {
            null
        }
    }

    fun isSyncDue(status: TrendingHotwordsStatus, nowMs: Long = System.currentTimeMillis()): Boolean {
        if (status.zhCount == 0 && status.enCount == 0) return true
        return (nowMs - status.lastSyncEpochMs) >= SYNC_INTERVAL_MS
    }

    private fun isUnmeteredWifi(context: Context): Boolean {
        return try {
            val cm = context.getSystemService(Context.CONNECTIVITY_SERVICE) as? ConnectivityManager
                ?: return false
            val net = cm.activeNetwork ?: return false
            val caps = cm.getNetworkCapabilities(net) ?: return false
            caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET) &&
                caps.hasCapability(NetworkCapabilities.NET_CAPABILITY_NOT_METERED)
        } catch (_: Throwable) {
            false
        }
    }

    /**
     * Synchronizes trending hotwords over HTTPS if due (or when [force] is true).
     * Automatic background refreshes prefer unmetered Wi-Fi once an initial cache exists.
     */
    suspend fun syncIfDue(
        context: Context,
        force: Boolean = false,
    ): TrendingSyncResult = withContext(Dispatchers.IO) {
        val current = readStatus(context)
        val now = System.currentTimeMillis()
        if (!force && !isSyncDue(current, now)) {
            return@withContext TrendingSyncResult(
                ok = true,
                updated = false,
                message = "热词已是最新",
                status = current,
            )
        }
        val hasCache = current.zhCount > 0 || current.enCount > 0
        if (!force && hasCache && !isUnmeteredWifi(context)) {
            return@withContext TrendingSyncResult(
                ok = true,
                updated = false,
                message = "等待 Wi-Fi 自动更新",
                status = current,
            )
        }

        var lastError = "网络连接失败"
        for (urlStr in ENDPOINTS) {
            var conn: HttpURLConnection? = null
            try {
                conn = (URL(urlStr).openConnection() as HttpURLConnection).apply {
                    requestMethod = "GET"
                    connectTimeout = CONNECT_TIMEOUT_MS
                    readTimeout = READ_TIMEOUT_MS
                    setRequestProperty("Accept", "application/json")
                    setRequestProperty("User-Agent", "VoidInput-Android/${BuildConfig.VERSION_NAME}")
                    if (current.etag.isNotBlank() && hasCache) {
                        setRequestProperty("If-None-Match", current.etag)
                    }
                }
                val code = conn.responseCode
                if (code == HttpURLConnection.HTTP_NOT_MODIFIED) {
                    val refreshed = current.copy(lastSyncEpochMs = now)
                    saveMeta(context, refreshed)
                    return@withContext TrendingSyncResult(
                        ok = true,
                        updated = false,
                        message = "热词已是最新（${refreshed.zhCount} 中文 / ${refreshed.enCount} 英文）",
                        status = refreshed,
                    )
                }
                if (code !in 200..299) {
                    lastError = "HTTP $code"
                    continue
                }
                val body = conn.inputStream.bufferedReader(Charsets.UTF_8).use { reader ->
                    val sb = StringBuilder()
                    val buf = CharArray(8192)
                    while (true) {
                        val n = reader.read(buf)
                        if (n < 0) break
                        if (sb.length + n > MAX_PAYLOAD_BYTES) {
                            throw IllegalStateException("热词文件体积超出限制")
                        }
                        sb.append(buf, 0, n)
                    }
                    sb.toString()
                }
                val parsed = parseAndValidatePayload(body)
                if (parsed == null) {
                    lastError = "热词文件格式校验失败"
                    continue
                }
                val nextStatus = parsed.copy(
                    lastSyncEpochMs = now,
                    etag = conn.getHeaderField("ETag")?.trim().orEmpty(),
                )
                saveAtomic(context, body, nextStatus)
                return@withContext TrendingSyncResult(
                    ok = true,
                    updated = true,
                    message = "已同步 ${nextStatus.zhCount} 个中文热词 · ${nextStatus.enCount} 个英文热词",
                    status = nextStatus,
                )
            } catch (e: Throwable) {
                lastError = e.message ?: "网络异常"
            } finally {
                conn?.disconnect()
            }
        }
        TrendingSyncResult(
            ok = false,
            updated = false,
            message = "热词同步失败（$lastError）",
            status = current,
        )
    }

    private fun saveAtomic(context: Context, rawJson: String, status: TrendingHotwordsStatus) {
        synchronized(fileLock) {
            val target = dataFile(context)
            val tmp = File(target.parentFile, "$DATA_FILE_NAME.tmp")
            tmp.writeText(rawJson, Charsets.UTF_8)
            if (target.exists()) target.delete()
            tmp.renameTo(target)
            saveMetaLocked(context, status)
        }
    }

    private fun saveMeta(context: Context, status: TrendingHotwordsStatus) {
        synchronized(fileLock) {
            saveMetaLocked(context, status)
        }
    }

    private fun saveMetaLocked(context: Context, status: TrendingHotwordsStatus) {
        val obj = JSONObject()
            .put("zhCount", status.zhCount)
            .put("enCount", status.enCount)
            .put("updatedAt", status.updatedAtIso)
            .put("lastSyncMs", status.lastSyncEpochMs)
            .put("etag", status.etag)
        metaFile(context).writeText(obj.toString(), Charsets.UTF_8)
    }
}
