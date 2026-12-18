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

enum class ModelFormat {
    GGUF,
    LITERTLM,
    LITERT_DIRECT,
}

data class ModelBundleFile(
    val fileName: String,
    val url: String,
    val expectedBytes: Long = 0L,
)

data class LocalModelPreset(
    val id: String,
    val displayName: String,
    val fileName: String,
    val url: String,
    val expectedBytes: Long,
    val badge: String,
    val description: String,
    val format: ModelFormat = ModelFormat.GGUF,
    val bundleFiles: List<ModelBundleFile> = emptyList(),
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
 * Manages curated public GGUF presets (resumable/atomic HTTP download) and local `.gguf` SAF imports
 * inside `context.filesDir/models/`.
 */
object LocalModelManager {
    const val DEFAULT_MODEL_ID = "qwen3-0.6b-q4"
    const val DEFAULT_NPU_MODEL_ID = "gemma4-e2b-it-tensor-g6"
    const val CUSTOM_MODEL_ID = "custom"

    private const val QWEN3_0_6B_LITERT_BASE_URL =
        "https://huggingface.co/tgeng7/VoidInput-Qwen3-0.6B-LiteRT/resolve/main"

    val NPU_PRESETS: List<LocalModelPreset> = listOf(
        LocalModelPreset(
            id = "gemma4-e2b-it-tensor-g6",
            displayName = "Gemma 4 E2B-IT (Tensor G6 NPU)",
            fileName = "gemma-4-E2B-it_Google_Tensor_G6.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it_Google_Tensor_G6.litertlm",
            expectedBytes = 3_453_960_202L,
            badge = "推荐 · 中文最强",
            description = "约 3.29 GB · Google 官方 Tensor G6 AOT 编译（Apache-2.0），支持中英混输与古诗同音纠错",
            format = ModelFormat.LITERTLM,
        ),
        LocalModelPreset(
            id = "gemma3-1b-it-tensor-g6-int8",
            displayName = "Gemma 3 1B-IT (Tensor G6 NPU · int8)",
            fileName = "Gemma3-1B-IT_int8_aot_ekv4096_G6.litertlm",
            url = "https://huggingface.co/litert-community/Gemma3-1B-IT-Tensor-NPU/resolve/main/Gemma3-1B-IT_int8_aot_ekv4096_G6.litertlm",
            expectedBytes = 2_110_160_272L,
            badge = "轻量 · 快速加载",
            description = "约 2.01 GB · 社区 Tensor G6 int8 编译包，体积较小、加载更快",
            format = ModelFormat.LITERTLM,
        ),
        LocalModelPreset(
            id = "qwen3-0.6b-litert-direct",
            displayName = "Qwen3-0.6B (System-1 Direct LiteRT · int8)",
            fileName = "qwen3-0.6b-tensor-g6",
            url = "$QWEN3_0_6B_LITERT_BASE_URL/model_decode_aot_g6.tflite",
            expectedBytes = 2_040_790_608L,
            badge = "System-1 · AOT NPU",
            description = "约 1.90 GB · Tensor G6 离线 AOT（INT8 dynamic_wi8_afp32，cache=512，prefill_16 + prefill_32 + decode，bf16 + burst，decode=extensive / prefill=moderate）",
            format = ModelFormat.LITERT_DIRECT,
            bundleFiles = listOf(
                ModelBundleFile(
                    fileName = "model_prefill_16_aot_g6.tflite",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/model_prefill_16_aot_g6.tflite",
                    expectedBytes = 624_895_616L,
                ),
                ModelBundleFile(
                    fileName = "model_prefill_32_aot_g6.tflite",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/model_prefill_32_aot_g6.tflite",
                    expectedBytes = 624_528_768L,
                ),
                ModelBundleFile(
                    fileName = "model_decode_aot_g6.tflite",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/model_decode_aot_g6.tflite",
                    expectedBytes = 620_614_816L,
                ),
                ModelBundleFile(
                    fileName = "embedder_quantized.tflite",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/embedder_quantized.tflite",
                    expectedBytes = 159_233_152L,
                ),
                ModelBundleFile(
                    fileName = "auxiliary.tflite",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/auxiliary.tflite",
                    expectedBytes = 94_880L,
                ),
                ModelBundleFile(
                    fileName = "tokenizer.json",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/tokenizer.json",
                    expectedBytes = 11_422_650L,
                ),
                ModelBundleFile(
                    fileName = "config.json",
                    url = "$QWEN3_0_6B_LITERT_BASE_URL/config.json",
                    expectedBytes = 726L,
                ),
            ),
        ),
    )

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

    fun isValidModelFile(file: File, format: ModelFormat): Boolean = when (format) {
        ModelFormat.GGUF -> isValidGgufFile(file)
        ModelFormat.LITERTLM -> OpenJevNpuCapabilities.isValidLiteRtLmFile(file)
        ModelFormat.LITERT_DIRECT -> OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(file)
    }

    private fun isValidBundleFile(file: File, fileName: String, expectedBytes: Long = 0L): Boolean {
        if (!file.isFile || file.length() <= 0L) return false
        if (expectedBytes > 0L && file.length() != expectedBytes) return false
        return if (fileName.endsWith(".tflite", ignoreCase = true)) {
            OpenJevNpuCapabilities.isValidTfLiteFile(file)
        } else {
            true
        }
    }

    internal fun isPresetDownloadedInDir(dir: File, preset: LocalModelPreset): Boolean {
        val target = File(dir, preset.fileName)
        if (preset.bundleFiles.isNotEmpty()) {
            if (!OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(target)) return false
            return preset.bundleFiles.all { bf ->
                isValidBundleFile(File(target, bf.fileName), bf.fileName, bf.expectedBytes)
            }
        }
        return isValidModelFile(target, preset.format)
    }

    fun calculateModelSizeBytes(file: File): Long {
        if (!file.exists()) return 0L
        if (file.isFile) return file.length()
        return file.listFiles()?.sumOf { child ->
            if (child.isFile) child.length() else calculateModelSizeBytes(child)
        } ?: 0L
    }

    fun modelsDir(context: Context): File {
        return File(context.applicationContext.filesDir, "models").apply {
            if (!exists()) mkdirs()
        }
    }

    fun findPreset(id: String): LocalModelPreset? = PRESETS.firstOrNull { it.id == id }

    fun findNpuPreset(id: String): LocalModelPreset? = NPU_PRESETS.firstOrNull { it.id == id }

    fun findAnyPreset(id: String): LocalModelPreset? = findPreset(id) ?: findNpuPreset(id)

    fun getPresetFile(context: Context, presetId: String): File? {
        val preset = findPreset(presetId) ?: return null
        val file = File(modelsDir(context), preset.fileName)
        return if (isValidGgufFile(file)) file else null
    }

    fun getNpuPresetFile(context: Context, presetId: String): File? {
        val preset = findNpuPreset(presetId) ?: return null
        val dir = modelsDir(context)
        return if (isPresetDownloadedInDir(dir, preset)) File(dir, preset.fileName) else null
    }

    fun getPresetPartBytes(context: Context, presetId: String): Long {
        val preset = findAnyPreset(presetId) ?: return 0L
        return getPresetPartBytesInDir(modelsDir(context), preset)
    }

    internal fun getPresetPartBytesInDir(dir: File, preset: LocalModelPreset): Long {
        if (preset.bundleFiles.isNotEmpty()) {
            if (isPresetDownloadedInDir(dir, preset)) return 0L
            val bundleDir = File(dir, preset.fileName)
            if (!bundleDir.isDirectory) return 0L
            return preset.bundleFiles.sumOf { bf ->
                val f = File(bundleDir, bf.fileName)
                val p = File(bundleDir, "${bf.fileName}.part")
                when {
                    isValidBundleFile(f, bf.fileName, bf.expectedBytes) -> f.length()
                    p.isFile -> p.length()
                    else -> 0L
                }
            }
        }
        val part = File(dir, "${preset.fileName}.part")
        return if (part.isFile) part.length() else 0L
    }

    fun resolveActiveModelFile(context: Context, settings: VoidInputAndroidSettings): File? {
        if (settings.localModelId == CUSTOM_MODEL_ID || settings.localModelPath.isNotBlank()) {
            val custom = File(settings.localModelPath)
            if (isValidGgufFile(custom)) return custom
        }
        return getPresetFile(context, settings.localModelId)
    }

    fun resolveActiveNpuModelFile(context: Context, settings: VoidInputAndroidSettings): File? {
        if (settings.npuModelId == CUSTOM_MODEL_ID || settings.npuModelPath.isNotBlank()) {
            val custom = File(settings.npuModelPath)
            if (OpenJevNpuCapabilities.isValidAnyNpuModel(custom)) return custom
        }
        return getNpuPresetFile(context, settings.npuModelId)
    }

    /**
     * Discover any local System-1 LiteRT split-cache NPU bundle directories (e.g. `qwen3-0.6b-tensor-g6/`)
     * placed under `context.filesDir/models/`.
     */
    fun findLocalDirectNpuBundles(context: Context): List<File> {
        val dir = modelsDir(context)
        val entries = dir.listFiles() ?: return emptyList()
        return entries
            .filter { OpenJevNpuCapabilities.isValidSystemOneLiteRtBundle(it) }
            .sortedBy { it.name }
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
                    if (preset.format == ModelFormat.LITERTLM || preset.format == ModelFormat.LITERT_DIRECT) {
                        OpenJevLocalEngine.unloadAndAwait()
                        OpenJevNpuEngine.unloadAndAwait()
                        val prefs = VoidInputPrefs(appCtx)
                        val current = prefs.loadSettings()
                        prefs.saveSettings(
                            current.copy(
                                openjevMode = VoidInputPrefs.OPENJEV_MODE_NPU,
                                npuModelId = preset.id,
                                npuModelPath = "",
                            )
                        )
                    } else {
                        OpenJevNpuEngine.unloadAndAwait()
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
    }

    fun startImportNpuFromUri(context: Context, uri: Uri) {
        val appCtx = context.applicationContext
        synchronized(transferLock) {
            if (activeDownloadJob?.isActive == true) return
            _importState.value = ModelImportState(
                status = ImportStatus.IMPORTING,
                message = "正在校验并导入 .litertlm NPU 模型...",
            )
            activeDownloadJob = managerScope.launch {
                try {
                    val result = importNpuModelFromUri(appCtx, uri)
                    result.onSuccess { destFile ->
                        OpenJevLocalEngine.unloadAndAwait()
                        OpenJevNpuEngine.unloadAndAwait()
                        val prefs = VoidInputPrefs(appCtx)
                        val current = prefs.loadSettings()
                        prefs.saveSettings(
                            current.copy(
                                openjevMode = VoidInputPrefs.OPENJEV_MODE_NPU,
                                npuModelId = CUSTOM_MODEL_ID,
                                npuModelPath = destFile.absolutePath,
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
        validator: (File) -> Boolean,
        invalidFormatMessage: String,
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

            // If server rejected Range (416) or returned a mismatched 206 Content-Range,
            // reset .part and retry once from byte 0.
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

            if (!validator(partFile)) {
                partFile.delete()
                return SingleFileDownloadResult(
                    ok = false,
                    downloadedSoFar = 0L,
                    resolvedTotalBytes = totalBytes,
                    errorMessage = invalidFormatMessage,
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

                if (isPresetDownloadedInDir(dir, preset)) {
                    val existingSize = calculateModelSizeBytes(File(dir, preset.fileName))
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
                    if (preset.bundleFiles.isNotEmpty()) {
                        return@withContext downloadBundlePresetToDir(dir, preset)
                    }

                    val finalFile = File(dir, preset.fileName)
                    val partFile = File(dir, "${preset.fileName}.part")
                    val fmtLabel = if (preset.format == ModelFormat.LITERTLM) "LITERTLM" else "GGUF"
                    val res = downloadSingleFileWithResume(
                        url = preset.url,
                        partFile = partFile,
                        finalFile = finalFile,
                        fallbackExpectedBytes = preset.expectedBytes,
                        validator = { isValidModelFile(it, preset.format) },
                        invalidFormatMessage = "文件校验失败：不是有效的 $fmtLabel 格式",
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
                    val savedBytes = getPresetPartBytesInDir(dir, preset)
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

    private suspend fun downloadBundlePresetToDir(dir: File, preset: LocalModelPreset): Boolean {
        val bundleDir = File(dir, preset.fileName)
        if (!bundleDir.exists()) bundleDir.mkdirs()

        // Remove obsolete split transformer `.tflite` files (e.g. old cache=1280 `model_prefill_32_aot_g6.tflite`)
        // so `ResolveBundleFiles` never mixes incompatible KV-cache lengths in the same directory.
        val expectedNames = preset.bundleFiles.map { it.fileName }.toSet()
        bundleDir.listFiles()?.forEach { child ->
            val name = child.name
            val isSplitMain =
                (name.startsWith("model_prefill_") || name.startsWith("model_decode")) &&
                    (name.endsWith(".tflite") || name.endsWith(".tflite.part"))
            val baseName = name.removeSuffix(".part")
            if (child.isFile && isSplitMain && baseName !in expectedNames) {
                child.delete()
            }
        }

        val resolvedTotals = preset.bundleFiles.map { bf ->
            val existing = File(bundleDir, bf.fileName)
            if (isValidBundleFile(existing, bf.fileName, bf.expectedBytes)) existing.length() else bf.expectedBytes
        }.toMutableList()

        var completedBytes = 0L
        for ((idx, bf) in preset.bundleFiles.withIndex()) {
            currentCoroutineContext().ensureActive()
            val targetFile = File(bundleDir, bf.fileName)
            val partFile = File(bundleDir, "${bf.fileName}.part")

            if (isValidBundleFile(targetFile, bf.fileName, bf.expectedBytes)) {
                if (partFile.exists()) partFile.delete()
                val size = targetFile.length()
                resolvedTotals[idx] = size
                completedBytes += size
                val aggTotal = maxOf(resolvedTotals.sum(), completedBytes)
                _downloadState.value = ModelDownloadState(
                    status = DownloadStatus.DOWNLOADING,
                    activeModelId = preset.id,
                    bytesDownloaded = completedBytes,
                    totalBytes = aggTotal,
                    percent = computePercent(completedBytes, aggTotal),
                )
                continue
            }

            val res = downloadSingleFileWithResume(
                url = bf.url,
                partFile = partFile,
                finalFile = targetFile,
                fallbackExpectedBytes = bf.expectedBytes,
                validator = { isValidBundleFile(it, bf.fileName) },
                invalidFormatMessage = "文件校验失败：${bf.fileName} 格式无效",
                onProgress = { fileDownloaded, fileTotal ->
                    if (fileTotal > 0L) {
                        resolvedTotals[idx] = fileTotal
                    }
                    val aggDownloaded = completedBytes + fileDownloaded
                    val aggTotal = maxOf(resolvedTotals.sum(), aggDownloaded)
                    _downloadState.value = ModelDownloadState(
                        status = DownloadStatus.DOWNLOADING,
                        activeModelId = preset.id,
                        bytesDownloaded = aggDownloaded,
                        totalBytes = aggTotal,
                        percent = computePercent(aggDownloaded, aggTotal),
                    )
                },
            )

            if (!res.ok) {
                val aggDownloaded = completedBytes + res.downloadedSoFar
                val aggTotal = maxOf(resolvedTotals.sum(), aggDownloaded)
                _downloadState.value = ModelDownloadState(
                    status = DownloadStatus.ERROR,
                    activeModelId = preset.id,
                    bytesDownloaded = aggDownloaded,
                    totalBytes = aggTotal,
                    percent = computePercent(aggDownloaded, aggTotal),
                    errorMessage = "${bf.fileName}：${res.errorMessage ?: "下载失败"}",
                )
                return false
            }

            resolvedTotals[idx] = res.finalBytes
            completedBytes += res.finalBytes
        }

        val totalAfterDownload = maxOf(resolvedTotals.sum(), completedBytes)
        _downloadState.value = ModelDownloadState(
            status = DownloadStatus.VERIFYING,
            activeModelId = preset.id,
            bytesDownloaded = completedBytes,
            totalBytes = totalAfterDownload,
            percent = 100,
        )

        if (!isPresetDownloadedInDir(dir, preset)) {
            _downloadState.value = ModelDownloadState(
                status = DownloadStatus.ERROR,
                activeModelId = preset.id,
                errorMessage = "模型包校验失败：缺少有效的 LiteRT System-1 必需文件",
            )
            return false
        }

        val totalFinal = calculateModelSizeBytes(bundleDir)
        _downloadState.value = ModelDownloadState(
            status = DownloadStatus.COMPLETED,
            activeModelId = preset.id,
            bytesDownloaded = totalFinal,
            totalBytes = totalFinal,
            percent = 100,
        )
        return true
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

    suspend fun importNpuModelFromUri(context: Context, uri: Uri): Result<File> =
        withContext(Dispatchers.IO) {
            try {
                val appCtx = context.applicationContext
                val displayName = resolveDisplayName(appCtx, uri)
                val dir = modelsDir(appCtx)
                appCtx.contentResolver.openInputStream(uri)?.use { input ->
                    importNpuModelFromStream(input, dir, displayName)
                } ?: Result.failure(IllegalStateException("无法读取所选文件"))
            } catch (ce: CancellationException) {
                throw ce
            } catch (e: Exception) {
                Result.failure(e)
            }
        }

    internal suspend fun importNpuModelFromStream(
        input: InputStream,
        dir: File,
        rawDisplayName: String,
    ): Result<File> = withContext(Dispatchers.IO) {
        if (!dir.exists()) dir.mkdirs()
        val safeName = sanitizeLiteRtLmFileName(rawDisplayName)
        val partFile = File(dir, "$safeName.import.part")
        val destFile = File(dir, safeName)
        var renamed = false
        try {
            val header = ByteArray(8)
            val firstRead = readFullyUpTo(input, header)
            if (firstRead < 8 || !OpenJevNpuCapabilities.isValidLiteRtLmMagic(header)) {
                return@withContext Result.failure(
                    IllegalArgumentException("所选文件不是有效的 .litertlm 模型（缺少 LITERTLM 文件头）")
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

            if (!OpenJevNpuCapabilities.isValidLiteRtLmFile(partFile)) {
                return@withContext Result.failure(
                    IllegalArgumentException("导入的 NPU 模型文件损坏或大小异常")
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
        if (preset.format == ModelFormat.LITERTLM || preset.format == ModelFormat.LITERT_DIRECT) {
            OpenJevNpuEngine.unloadAndAwait()
        } else {
            OpenJevLocalEngine.unloadAndAwait()
        }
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
        val preset = findAnyPreset(presetId) ?: return false
        return deletePresetInDir(modelsDir(context), preset)
    }

    suspend fun deleteCustomModel(context: Context, path: String): Boolean {
        if (path.isBlank()) return false
        val target = File(path)
        val modelsRoot = modelsDir(context).canonicalFile
        OpenJevLocalEngine.unloadAndAwait()
        OpenJevNpuEngine.unloadAndAwait()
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
                setRequestProperty("User-Agent", "VoidInput-Android/0.8.0")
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

    private fun sanitizeLiteRtLmFileName(rawName: String): String {
        val base = rawName
            .substringAfterLast('/')
            .substringAfterLast('\\')
            .replace(Regex("[^A-Za-z0-9._-]"), "_")
            .trim('.')
            .ifBlank { "imported-npu-model" }
        return if (base.endsWith(".litertlm", ignoreCase = true)) base else "$base.litertlm"
    }

    private fun readFullyUpTo(input: java.io.InputStream, buf: ByteArray): Int {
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
