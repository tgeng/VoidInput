package com.voidinput.android

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.BufferedReader
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.net.HttpURLConnection
import java.net.URL

data class OpenJevHealthResult(
    val ok: Boolean,
    val message: String,
)

class OpenJevClient {
    suspend fun checkHealth(baseUrl: String): OpenJevHealthResult = withContext(Dispatchers.IO) {
        val clean = baseUrl.trim().trimEnd('/')
        if (clean.isEmpty()) {
            return@withContext OpenJevHealthResult(false, "未配置地址（离线 Layer 1 模式）")
        }
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$clean/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 1800
                readTimeout = 1800
            }
            val code = conn.responseCode
            if (code in 200..299) {
                OpenJevHealthResult(true, "已连接 ($code)")
            } else {
                OpenJevHealthResult(false, "HTTP $code")
            }
        } catch (e: Exception) {
            OpenJevHealthResult(false, e.message ?: "连接失败")
        } finally {
            conn?.disconnect()
        }
    }

    suspend fun score(baseUrl: String, requestBodyJson: String): String? =
        withContext(Dispatchers.IO) {
            val clean = baseUrl.trim().trimEnd('/')
            if (clean.isEmpty()) return@withContext null
            var conn: HttpURLConnection? = null
            try {
                conn = (URL("$clean/v1/system_one/score").openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    doOutput = true
                    connectTimeout = 1500
                    readTimeout = 2000
                    setRequestProperty("Content-Type", "application/json; charset=utf-8")
                }
                OutputStreamWriter(conn.outputStream, Charsets.UTF_8).use { writer ->
                    writer.write(requestBodyJson)
                    writer.flush()
                }
                if (conn.responseCode !in 200..299) {
                    return@withContext null
                }
                BufferedReader(InputStreamReader(conn.inputStream, Charsets.UTF_8)).use { reader ->
                    reader.readText()
                }
            } catch (_: Exception) {
                null
            } finally {
                conn?.disconnect()
            }
        }
}
