package com.voidinput.android

import android.content.Context
import android.net.Uri
import android.provider.OpenableColumns
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL

data class LocalModelPreset(
    val id: String,
    val displayName: String,
    val fileName: String,
    val url: String,
    val expectedBytes: Long,
    val badge: String,
    val description: String,
)

enum class DownloadStatus {
    IDLE,
    DOWNLOADING,
    VERIFYING,
    COMPLETED,
    CANCELLED,
    ERROR,
}

data class ModelDownloadState(
    val status: DownloadStatus = DownloadStatus.IDLE,
    val activeModelId: String? = null,
    val bytesDownloaded: Long = 0L,
    val totalBytes: Long = 0L,
    val percent: Int = 0,
    val errorMessage: String? = null,
)

enum class ImportStatus {
    IDLE,
    IMPORTING,
    COMPLETED,
    ERROR,
}

data class ModelImportState(
    val status: ImportStatus = ImportStatus.IDLE,
    val message: String? = null,
    val importedFileName: String? = null,
    val importedBytes: Long = 0L,
)

/**
 * Manages curated public GGUF presets (resumable/atomic HTTPS download) and local `.gguf` SAF
 * imports inside `context.filesDir/models/`.
 */
object LocalModelManager {
    const val DEFAULT_MODEL_ID = "qwen3-0.6b-q4"
    const val CUSTOM_MODEL_ID = "custom"

    val PRESETS: List<LocalModelPreset> = listOf(
        LocalModelPreset(
            id = "qwen3-0.6b-q4",
            displayName = "Qwen3-0.6B (Q4_K_M)",
            fileName = "Qwen3-0.6B-Q4_K_M.gguf",
            url = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            expectedBytes = 396_705_472L,
            badge = "推荐 · 均衡",
            description = "约 378 MB · 中文语境判别精准且低耗电（默认推荐）",
        ),
        LocalModelPreset(
            id = "qwen2.5-0.5b-q4",
            displayName = "Qwen2.5-0.5B Instruct (Q4_K_M)",
            fileName = "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            url = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            expectedBytes = 491_400_032L,
            badge = "经典轻量",
            description = "约 469 MB · 经典 Qwen2.5 轻量模型，低内存兼容稳健",
        ),
        LocalModelPreset(
            id = "qwen3-1.7b-q4",
            displayName = "Qwen3-1.7B (Q4_K_M)",
            fileName = "Qwen3-1.7B-Q4_K_M.gguf",
            url = "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q4_K_M.gguf",
            expectedBytes = 1_107_409_472L,
            badge = "高精度",
            description = "约 1.03 GB · 12GB+ 内存旗舰机适用，疑难混输消歧最强",
        ),
    )

    private val managerScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private val transferLock = Any()

    private val _downloadState = MutableStateFlow(ModelDownloadState())
    val downloadState: StateFlow<ModelDownloadState> = _downloadState.asStateFlow()

    private val _importState = MutableStateFlow(ModelImportState())
    val importState: StateFlow<ModelImportState> = _importState.asStateFlow()

    @Volatile
    private var activeDownloadJob: Job? = null

    /** Check whether a 4-byte header matches GGUF magic (`"GGUF"` = `0x47 0x47 0x55 0x46`). */
    fun isValidGgufMagic(header: ByteArray): Boolean {
        return header.size >= 4 &&
            header[0] == 0x47.toByte() &&
            header[1] == 0x47.toByte() &&
            header[2] == 0x55.toByte() &&
            header[3] == 0x46.toByte()
    }

    fun isValidGgufFile(file: File): Boolean {
        if (!file.isFile || file.length() < 16L) return false
        return try {
            FileInputStream(file).use { input ->
                val header = ByteArray(4)
                val read = input.read(header)
                read == 4 && isValidGgufMagic(header)
            }
        } catch (_: Exception) {
            false
        }
    }

    fun modelsDir(context: Context): File {
        return File(context.applicationContext.filesDir, "models").apply {
            if (!exists()) mkdirs()
        }
    }

    fun findPreset(id: String): LocalModelPreset? = PRESETS.firstOrNull { it.id == id }

    fun getPresetFile(context: Context, presetId: String): File? {
        val preset = findPreset(presetId) ?: return null
        val file = File(modelsDir(context), preset.fileName)
        return if (isValidGgufFile(file)) file else null
    }

    fun getPresetPartBytes(context: Context, presetId: String): Long {
        val preset = findPreset(presetId) ?: return 0L
        val part = File(modelsDir(context), "${preset.fileName}.part")
        return if (part.isFile) part.length() else 0L
    }

    fun resolveActiveModelFile(context: Context, settings: VoidInputAndroidSettings): File? {
        if (settings.localModelId == CUSTOM_MODEL_ID || settings.localModelPath.isNotBlank()) {
            val custom = File(settings.localModelPath)
            if (isValidGgufFile(custom)) return custom
        }
        return getPresetFile(context, settings.localModelId)
    }

    fun hasAnyDownloadedModel(context: Context): Boolean {
        val dir = modelsDir(context)
        val files = dir.listFiles() ?: return false
        return files.any { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) && isValidGgufFile(it) }
    }

    fun formatBytes(bytes: Long): String {
        if (bytes < 1024L) return "${bytes} B"
        val mb = bytes / (1024.0 * 1024.0)
        return if (mb >= 1024.0) {
            String.format("%.2f GB", mb / 1024.0)
        } else {
            String.format("%.1f MB", mb)
        }
    }

    fun cancelDownload() {
        synchronized(transferLock) {
            activeDownloadJob?.cancel()
            activeDownloadJob = null
        }
    }

    internal fun isContentRangeValid(contentRangeHeader: String?, expectedStartByte: Long): Boolean {
        if (expectedStartByte <= 0L) return true
        val header = contentRangeHeader?.trim() ?: return false
        return header.startsWith("bytes $expectedStartByte-", ignoreCase = true)
    }

    fun startPresetDownload(context: Context, preset: LocalModelPreset) {
        val appCtx = context.applicationContext
        synchronized(transferLock) {
            if (activeDownloadJob?.isActive == true) return
            activeDownloadJob = managerScope.launch {
                val ok = downloadPreset(appCtx, preset)
                if (ok) {
                    OpenJevLocalEngine.unloadAndAwait()
                    val prefs = VoidInputPrefs(appCtx)
                    val current = prefs.loadSettings()
                    prefs.saveSettings(
                        current.copy(
                            openjevMode = VoidInputPrefs.OPENJEV_MODE_LOCAL,
                            localModelId = preset.id,
                            localModelPath = "",
                        )
                    )
                }
            }
        }
    }

    fun startImportFromUri(context: Context, uri: Uri) {
        val appCtx = context.applicationContext
        synchronized(transferLock) {
            if (activeDownloadJob?.isActive == true) return
            _importState.value = ModelImportState(
                status = ImportStatus.IMPORTING,
                message = "正在校验并导入 GGUF 模型...",
            )
            activeDownloadJob = managerScope.launch {
                try {
                    val result = importModelFromUri(appCtx, uri)
                    result.onSuccess { destFile ->
                        OpenJevLocalEngine.unloadAndAwait()
                        val prefs = VoidInputPrefs(appCtx)
                        val current = prefs.loadSettings()
                        prefs.saveSettings(
                            current.copy(
                                openjevMode = VoidInputPrefs.OPENJEV_MODE_LOCAL,
                                localModelId = CUSTOM_MODEL_ID,
                                localModelPath = destFile.absolutePath,
                            )
                        )
                        _importState.value = ModelImportState(
                            status = ImportStatus.COMPLETED,
                            message = "✅ 已导入 ${destFile.name} (${formatBytes(destFile.length())})",
                            importedFileName = destFile.name,
                            importedBytes = destFile.length(),
                        )
                    }.onFailure { err ->
                        _importState.value = ModelImportState(
                            status = ImportStatus.ERROR,
                            message = "⚠ ${err.message ?: "导入失败"}",
                        )
                    }
                } finally {
                    synchronized(transferLock) {
                        if (activeDownloadJob === coroutineContext[Job]) {
                            activeDownloadJob = null
                        }
                    }
                }
            }
        }
    }

    suspend fun downloadPreset(context: Context, preset: LocalModelPreset): Boolean =
        downloadPresetToDir(modelsDir(context), preset)

    private data class SingleFileDownloadResult(
        val ok: Boolean,
        val finalBytes: Long = 0L,
        val downloadedSoFar: Long = 0L,
        val resolvedTotalBytes: Long = 0L,
        val errorMessage: String? = null,
    )

    private suspend fun downloadSingleFileWithResume(
        url: String,
        partFile: File,
        finalFile: File,
        fallbackExpectedBytes: Long,
        onProgress: (downloadedBytes: Long, totalBytes: Long) -> Unit,
        onVerifying: ((downloadedBytes: Long, totalBytes: Long) -> Unit)? = null,
    ): SingleFileDownloadResult {
        var conn: HttpURLConnection? = null
        try {
            var existingBytes = if (partFile.isFile) partFile.length() else 0L
            onProgress(existingBytes, fallbackExpectedBytes)

            var opened = openRedirectedConnection(url, existingBytes)
            conn = opened.first
            var code = conn.responseCode

            val invalidPartialRange =
                code == HttpURLConnection.HTTP_PARTIAL &&
                    existingBytes > 0L &&
                    !isContentRangeValid(conn.getHeaderField("Content-Range"), existingBytes)

            if ((code == 416 || invalidPartialRange) && existingBytes > 0L) {
                conn.disconnect()
                partFile.delete()
                existingBytes = 0L
                opened = openRedirectedConnection(url, 0L)
                conn = opened.first
                code = conn.responseCode
            }

            if (code != HttpURLConnection.HTTP_OK && code != HttpURLConnection.HTTP_PARTIAL) {
                return SingleFileDownloadResult(
                    ok = false,
                    downloadedSoFar = existingBytes,
                    resolvedTotalBytes = fallbackExpectedBytes,
                    errorMessage = "下载失败：HTTP $code",
                )
            }

            val append = (code == HttpURLConnection.HTTP_PARTIAL && existingBytes > 0L)
            if (!append) {
                existingBytes = 0L
            }

            val contentLen = conn.contentLengthLong
            val totalBytes = when {
                append && contentLen > 0L -> existingBytes + contentLen
                contentLen > 0L -> contentLen
                else -> fallbackExpectedBytes
            }

            var downloaded = existingBytes
            var lastEmitMs = System.currentTimeMillis()
            val buffer = ByteArray(64 * 1024)

            conn.inputStream.use { input ->
                FileOutputStream(partFile, append).use { output ->
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val read = input.read(buffer)
                        if (read < 0) break
                        if (read == 0) continue
                        output.write(buffer, 0, read)
                        downloaded += read

                        val now = System.currentTimeMillis()
                        if (now - lastEmitMs >= 120L) {
                            lastEmitMs = now
                            onProgress(downloaded, totalBytes)
                        }
                    }
                    output.flush()
                }
            }

            if (contentLen > 0L && downloaded != totalBytes) {
                if (downloaded > totalBytes) {
                    partFile.delete()
                }
                val remainingBytes = if (partFile.isFile) partFile.length() else 0L
                return SingleFileDownloadResult(
                    ok = false,
                    downloadedSoFar = remainingBytes,
                    resolvedTotalBytes = totalBytes,
                    errorMessage = "下载不完整：已接收 $downloaded / $totalBytes 字节，请重试继续下载",
                )
            }

            onVerifying?.invoke(downloaded, totalBytes)

            if (!isValidGgufFile(partFile)) {
                partFile.delete()
                return SingleFileDownloadResult(
                    ok = false,
                    downloadedSoFar = 0L,
                    resolvedTotalBytes = totalBytes,
                    errorMessage = "文件校验失败：不是有效的 GGUF 格式",
                )
            }

            if (finalFile.exists()) {
                finalFile.delete()
            }
            if (!partFile.renameTo(finalFile)) {
                return SingleFileDownloadResult(
                    ok = false,
                    downloadedSoFar = downloaded,
                    resolvedTotalBytes = totalBytes,
                    errorMessage = "保存模型文件失败",
                )
            }

            return SingleFileDownloadResult(
                ok = true,
                finalBytes = finalFile.length(),
                downloadedSoFar = finalFile.length(),
                resolvedTotalBytes = finalFile.length(),
            )
        } finally {
            conn?.disconnect()
        }
    }

    internal suspend fun downloadPresetToDir(dir: File, preset: LocalModelPreset): Boolean =
        coroutineScope {
            val job = coroutineContext[Job]
            synchronized(transferLock) {
                if (activeDownloadJob == null) {
                    activeDownloadJob = job
                }
            }

            withContext(Dispatchers.IO) {
                if (!dir.exists()) dir.mkdirs()

                val finalFile = File(dir, preset.fileName)
                if (isValidGgufFile(finalFile)) {
                    val existingSize = finalFile.length()
                    _downloadState.value = ModelDownloadState(
                        status = DownloadStatus.COMPLETED,
                        activeModelId = preset.id,
                        bytesDownloaded = existingSize,
                        totalBytes = existingSize,
                        percent = 100,
                    )
                    return@withContext true
                }

                try {
                    val partFile = File(dir, "${preset.fileName}.part")
                    val res = downloadSingleFileWithResume(
                        url = preset.url,
                        partFile = partFile,
                        finalFile = finalFile,
                        fallbackExpectedBytes = preset.expectedBytes,
                        onProgress = { downloaded, total ->
                            _downloadState.value = ModelDownloadState(
                                status = DownloadStatus.DOWNLOADING,
                                activeModelId = preset.id,
                                bytesDownloaded = downloaded,
                                totalBytes = total,
                                percent = computePercent(downloaded, total),
                            )
                        },
                        onVerifying = { downloaded, total ->
                            _downloadState.value = ModelDownloadState(
                                status = DownloadStatus.VERIFYING,
                                activeModelId = preset.id,
                                bytesDownloaded = downloaded,
                                totalBytes = total,
                                percent = 100,
                            )
                        },
                    )

                    if (!res.ok) {
                        _downloadState.value = ModelDownloadState(
                            status = DownloadStatus.ERROR,
                            activeModelId = preset.id,
                            bytesDownloaded = res.downloadedSoFar,
                            totalBytes = res.resolvedTotalBytes,
                            percent = computePercent(res.downloadedSoFar, res.resolvedTotalBytes),
                            errorMessage = res.errorMessage ?: "下载失败",
                        )
                        return@withContext false
                    }

                    _downloadState.value = ModelDownloadState(
                        status = DownloadStatus.COMPLETED,
                        activeModelId = preset.id,
                        bytesDownloaded = res.finalBytes,
                        totalBytes = res.finalBytes,
                        percent = 100,
                    )
                    true
                } catch (ce: CancellationException) {
                    _downloadState.value = _downloadState.value.copy(
                        status = DownloadStatus.CANCELLED,
                        errorMessage = null,
                    )
                    throw ce
                } catch (e: Exception) {
                    val savedBytes = File(dir, "${preset.fileName}.part").takeIf { it.isFile }?.length() ?: 0L
                    _downloadState.value = ModelDownloadState(
                        status = DownloadStatus.ERROR,
                        activeModelId = preset.id,
                        bytesDownloaded = savedBytes,
                        totalBytes = preset.expectedBytes,
                        percent = computePercent(savedBytes, preset.expectedBytes),
                        errorMessage = e.message ?: "网络下载异常",
                    )
                    false
                } finally {
                    synchronized(transferLock) {
                        if (activeDownloadJob === job) {
                            activeDownloadJob = null
                        }
                    }
                }
            }
        }

    suspend fun importModelFromUri(context: Context, uri: Uri): Result<File> =
        withContext(Dispatchers.IO) {
            try {
                val appCtx = context.applicationContext
                val displayName = resolveDisplayName(appCtx, uri)
                val dir = modelsDir(appCtx)
                appCtx.contentResolver.openInputStream(uri)?.use { input ->
                    importModelFromStream(input, dir, displayName)
                } ?: Result.failure(IllegalStateException("无法读取所选文件"))
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Exception) {
                Result.failure(e)
            }
        }

    internal suspend fun importModelFromStream(
        input: InputStream,
        dir: File,
        rawDisplayName: String,
    ): Result<File> = withContext(Dispatchers.IO) {
        if (!dir.exists()) dir.mkdirs()
        val safeName = sanitizeGgufFileName(rawDisplayName)
        val partFile = File(dir, "$safeName.import.part")
        val destFile = File(dir, safeName)
        var renamed = false
        try {
            val header = ByteArray(4)
            val firstRead = readFullyUpTo(input, header)
            if (firstRead < 4 || !isValidGgufMagic(header)) {
                return@withContext Result.failure(
                    IllegalArgumentException("所选文件不是有效的 GGUF 模型（缺少 GGUF 文件头）")
                )
            }

            val buffer = ByteArray(64 * 1024)
            FileOutputStream(partFile, false).use { output ->
                output.write(header, 0, firstRead)
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val read = input.read(buffer)
                    if (read < 0) break
                    if (read > 0) output.write(buffer, 0, read)
                }
                output.flush()
            }

            if (!isValidGgufFile(partFile)) {
                return@withContext Result.failure(
                    IllegalArgumentException("导入的模型文件损坏或大小异常")
                )
            }

            if (destFile.exists()) {
                destFile.delete()
            }
            if (!partFile.renameTo(destFile)) {
                return@withContext Result.failure(IllegalStateException("保存导入模型失败"))
            }
            renamed = true
            Result.success(destFile)
        } catch (ce: CancellationException) {
            throw ce
        } catch (e: Exception) {
            Result.failure(e)
        } finally {
            if (!renamed && partFile.exists()) {
                partFile.delete()
            }
        }
    }

    internal suspend fun deletePresetInDir(dir: File, preset: LocalModelPreset): Boolean {
        val finalFile = File(dir, preset.fileName)
        val partFile = File(dir, "${preset.fileName}.part")
        if (activeDownloadJob != null && _downloadState.value.activeModelId == preset.id) {
            cancelDownload()
        }
        OpenJevLocalEngine.unloadAndAwait()
        val deletedFinal = when {
            !finalFile.exists() -> true
            finalFile.isDirectory -> finalFile.deleteRecursively()
            else -> finalFile.delete()
        }
        if (partFile.exists()) partFile.delete()
        if (_downloadState.value.activeModelId == preset.id) {
            _downloadState.value = ModelDownloadState()
        }
        return deletedFinal
    }

    suspend fun deletePresetModel(context: Context, presetId: String): Boolean {
        val preset = findPreset(presetId) ?: return false
        return deletePresetInDir(modelsDir(context), preset)
    }

    suspend fun deleteCustomModel(context: Context, path: String): Boolean {
        if (path.isBlank()) return false
        val target = File(path)
        val modelsRoot = modelsDir(context).canonicalFile
        OpenJevLocalEngine.unloadAndAwait()
        return try {
            val canonicalTarget = target.canonicalFile
            if (canonicalTarget.parentFile == modelsRoot && canonicalTarget.exists()) {
                if (canonicalTarget.isDirectory) canonicalTarget.deleteRecursively() else canonicalTarget.delete()
            } else {
                false
            }
        } catch (_: Exception) {
            false
        }
    }

    private fun openRedirectedConnection(
        initialUrl: String,
        rangeStart: Long,
        maxRedirects: Int = 5,
    ): Pair<HttpURLConnection, String> {
        var currentUrl = initialUrl
        for (hop in 0..maxRedirects) {
            val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                instanceFollowRedirects = false
                connectTimeout = 15_000
                readTimeout = 30_000
                setRequestProperty("User-Agent", "VoidInput-Android/${BuildConfig.VERSION_NAME}")
                if (rangeStart > 0L) {
                    setRequestProperty("Range", "bytes=$rangeStart-")
                }
            }
            val code = conn.responseCode
            if (code in listOf(301, 302, 303, 307, 308)) {
                val location = conn.getHeaderField("Location")
                conn.disconnect()
                if (location.isNullOrBlank()) {
                    throw IllegalStateException("重定向缺少 Location 头 (HTTP $code)")
                }
                currentUrl = URL(URL(currentUrl), location).toString()
                continue
            }
            return conn to currentUrl
        }
        throw IllegalStateException("模型下载地址重定向次数过多")
    }

    private fun resolveDisplayName(context: Context, uri: Uri): String {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
            if (cursor.moveToFirst()) {
                val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                if (idx >= 0) {
                    val name = cursor.getString(idx)
                    if (!name.isNullOrBlank()) return name
                }
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/') ?: "imported-model.gguf"
    }

    private fun sanitizeGgufFileName(rawName: String): String {
        val base = rawName
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('.')
            .ifBlank { "imported-model" }
        return if (base.endsWith(".gguf", ignoreCase = true)) base else "$base.gguf"
    }

    private fun readFullyUpTo(input: InputStream, buf: ByteArray): Int {
        var total = 0
        while (total < buf.size) {
            val n = input.read(buf, total, buf.size - total)
            if (n < 0) break
            total += n
        }
        return total
    }

    private fun computePercent(downloaded: Long, total: Long): Int {
        if (total <= 0L) return 0
        return ((downloaded * 100L) / total).toInt().coerceIn(0, 100)
    }
}
