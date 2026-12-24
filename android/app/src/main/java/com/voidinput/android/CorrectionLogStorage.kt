package com.voidinput.android

import android.content.Context
import android.os.Build
import org.json.JSONObject
import java.io.File

data class CorrectionLogSummary(
    val totalEntries: Int = 0,
    val honeycombCount: Int = 0,
    val fallbackCount: Int = 0,
    val reconvertCount: Int = 0,
    val recentEdits: List<String> = emptyList(),
)

/**
 * Local-only newline-delimited JSON (`corrections.jsonl`) persistence for Android user corrections.
 *
 * Every line conforms to the shared `CorrectionLogEntry` schema so files pulled via
 * `adb pull /sdcard/Android/data/com.voidinput.android/files/corrections.jsonl` can be fed
 * directly into `npm run analyze:corrections -- --file <path>` AND also includes Android-specific
 * touch-stream / OpenJev posterior diagnostics for full-pipeline error attribution.
 */
object CorrectionLogStorage {
    const val FILE_NAME = "corrections.jsonl"
    private const val MAX_LINES = 4_000
    private const val TRIM_KEEP_LINES = 3_000
    private val fileLock = Any()

    fun resolveFile(context: Context): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        if (!dir.exists()) dir.mkdirs()
        return File(dir, FILE_NAME)
    }

    fun appendEntry(
        file: File,
        rawJson: String,
        openjevMode: String = "",
        deviceModel: String = currentDeviceLabel(),
    ) {
        val trimmed = rawJson.trim()
        if (trimmed.isEmpty()) return
        val enriched = try {
            val obj = JSONObject(trimmed)
            if (openjevMode.isNotBlank() && !obj.has("openjevMode")) {
                obj.put("openjevMode", openjevMode)
            }
            if (deviceModel.isNotBlank() && !obj.has("device")) {
                obj.put("device", deviceModel)
            }
            obj.toString()
        } catch (_: Throwable) {
            return
        }
        synchronized(fileLock) {
            val parent = file.parentFile
            if (parent != null && !parent.exists()) parent.mkdirs()
            file.appendText(enriched + "\n")
            // Rolling cap so local log never grows unbounded over months of typing
            if (file.length() > 4_000_000L) {
                trimOldestLinesLocked(file)
            }
        }
    }

    private fun trimOldestLinesLocked(file: File) {
        try {
            val lines = file.readLines().filter { it.isNotBlank() }
            if (lines.size > MAX_LINES) {
                val kept = lines.takeLast(TRIM_KEEP_LINES)
                file.writeText(kept.joinToString("\n") + "\n")
            }
        } catch (_: Throwable) {
            // Best-effort cap
        }
    }

    fun readSummary(file: File): CorrectionLogSummary {
        synchronized(fileLock) {
            if (!file.exists()) return CorrectionLogSummary()
            var total = 0
            var honeycomb = 0
            var fallback = 0
            var reconvert = 0
            val recent = ArrayDeque<String>(6)
            try {
                file.forEachLine { line ->
                    val t = line.trim()
                    if (t.isEmpty()) return@forEachLine
                    val obj = JSONObject(t)
                    total += 1
                    when (obj.optString("channel", "honeycomb")) {
                        "fallback_strip" -> fallback += 1
                        "force_reconvert_zh", "force_reconvert_en" -> reconvert += 1
                        else -> honeycomb += 1
                    }
                    val edits = obj.optJSONArray("edits")
                    if (edits != null && edits.length() > 0) {
                        val e0 = edits.optJSONObject(0)
                        val from = e0?.optString("from", "").orEmpty()
                        val to = e0?.optString("to", "").orEmpty()
                        if (from.isNotEmpty() && to.isNotEmpty()) {
                            if (recent.size >= 4) recent.removeFirst()
                            recent.addLast("$from→$to")
                        }
                    }
                }
            } catch (_: Throwable) {
                // Best-effort summary
            }
            return CorrectionLogSummary(
                totalEntries = total,
                honeycombCount = honeycomb,
                fallbackCount = fallback,
                reconvertCount = reconvert,
                recentEdits = recent.toList().reversed(),
            )
        }
    }

    fun clear(file: File) {
        synchronized(fileLock) {
            if (file.exists()) file.delete()
        }
    }

    fun currentDeviceLabel(): String = "${Build.MANUFACTURER} ${Build.MODEL}".trim()
}
