package com.voidinput.android

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.os.Bundle
import android.widget.Toast
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat

/**
 * Lightweight translucent Activity launched from [VoidInputImeService] strictly when
 * `RECORD_AUDIO` has not yet been granted, allowing the native Android permission dialog to
 * appear directly over the user's active app without navigating away to MainActivity.
 */
class VoicePermissionActivity : Activity() {
    companion object {
        private const val REQ_RECORD_AUDIO = 4091
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            finish()
            return
        }
        ActivityCompat.requestPermissions(
            this,
            arrayOf(Manifest.permission.RECORD_AUDIO),
            REQ_RECORD_AUDIO,
        )
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray,
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == REQ_RECORD_AUDIO) {
            val granted = grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED
            val message = if (granted) {
                "麦克风权限已开启，句号上划即可开始语音输入"
            } else {
                "未授予麦克风权限，无法使用内置语音输入"
            }
            Toast.makeText(applicationContext, message, Toast.LENGTH_SHORT).show()
        }
        finish()
    }
}
