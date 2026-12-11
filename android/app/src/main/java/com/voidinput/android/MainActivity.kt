package com.voidinput.android

import android.content.Intent
import android.os.Bundle
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val prefs = VoidInputPrefs(this)
        val openJevClient = OpenJevClient()

        setContent {
            val colors = if (isSystemInDarkTheme()) darkColorScheme() else lightColorScheme()
            MaterialTheme(colorScheme = colors) {
                VoidInputSetupScreen(
                    prefs = prefs,
                    openJevClient = openJevClient,
                    onEnableIme = {
                        startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
                    },
                    onSwitchIme = {
                        val imm = getSystemService(INPUT_METHOD_SERVICE) as InputMethodManager
                        imm.showInputMethodPicker()
                    },
                )
            }
        }
    }
}

@OptIn(
    ExperimentalMaterial3Api::class,
    androidx.compose.foundation.layout.ExperimentalLayoutApi::class,
)
@Composable
private fun VoidInputSetupScreen(
    prefs: VoidInputPrefs,
    openJevClient: OpenJevClient,
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    var settings by remember { mutableStateOf(prefs.loadSettings()) }
    var sandboxText by remember { mutableStateOf("") }
    var openjevStatus by remember { mutableStateOf("未测试（离线 Layer 1 默认已就绪）") }

    fun updateSettings(next: VoidInputAndroidSettings) {
        settings = next
        prefs.saveSettings(next)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("忘筌 · VoidInput", fontWeight = FontWeight.Bold)
                        Text(
                            "Android MVP · v${BuildConfig.VERSION_NAME}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            )
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 16.dp, vertical = 12.dp),
            verticalArrangement = Arrangement.spacedBy(14.dp),
        ) {
            // Setup wizard card
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "快速启用（2 步）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        "零选词框小鹤双拼 + 英文混输 · 100% 本地离线核心 · 支持 Pixel Fold 展开分体键盘",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                    ) {
                        Button(
                            onClick = onEnableIme,
                            modifier = Modifier.weight(1f),
                        ) {
                            Text("1. 启用忘筌")
                        }
                        OutlinedButton(
                            onClick = onSwitchIme,
                            modifier = Modifier.weight(1f),
                        ) {
                            Text("2. 切换输入法")
                        }
                    }
                }
            }

            // Built-in live typing sandbox
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        "即时试打沙盒",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    OutlinedTextField(
                        value = sandboxText,
                        onValueChange = { sandboxText = it },
                        label = { Text("点此试试空间容错混输（如故意按偏 womd / reavt）") },
                        placeholder = { Text("按住顶部字符拖动松手蜂巢选字 · 或点击再点击 · 空格滑动移光标") },
                        minLines = 3,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }

            // Input scheme selector (all 7 mainstream Shuangpin schemes live in v0.5.0!)
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        "双拼方案（7 套全支持 · 通用词库）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    androidx.compose.foundation.layout.FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        ShuangpinSchemeOption.entries.forEach { scheme ->
                            FilterChip(
                                selected = settings.inputScheme == scheme.id,
                                onClick = { updateSettings(settings.copy(inputScheme = scheme.id)) },
                                label = { Text(scheme.displayName) },
                            )
                        }
                        FilterChip(
                            selected = false,
                            onClick = {},
                            enabled = false,
                            label = { Text("全拼（即将推出）") },
                        )
                    }
                }
            }

            // Foldable & Keyboard settings
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "键盘与折叠屏布局",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        SplitKeyboardMode.entries.forEach { mode ->
                            val label = when (mode) {
                                SplitKeyboardMode.AUTO -> "折叠屏自动分体"
                                SplitKeyboardMode.ALWAYS -> "始终分体"
                                SplitKeyboardMode.OFF -> "紧凑单手"
                            }
                            FilterChip(
                                selected = settings.splitMode == mode,
                                onClick = { updateSettings(settings.copy(splitMode = mode)) },
                                label = { Text(label) },
                            )
                        }
                    }

                    SettingSwitchRow(
                        title = "键帽显示双拼键位提示",
                        checked = settings.showXiaoheHints,
                        onCheckedChange = { updateSettings(settings.copy(showXiaoheHints = it)) },
                    )
                    SettingSwitchRow(
                        title = "按键触感震动",
                        checked = settings.hapticEnabled,
                        onCheckedChange = { updateSettings(settings.copy(hapticEnabled = it)) },
                    )
                    SettingSwitchRow(
                        title = "中文语境自动全角标点",
                        checked = settings.autoPunctuation,
                        onCheckedChange = { updateSettings(settings.copy(autoPunctuation = it)) },
                    )
                    SettingSwitchRow(
                        title = "中英文自动加空格",
                        checked = settings.autoSpaceCjkLatin,
                        onCheckedChange = { updateSettings(settings.copy(autoSpaceCjkLatin = it)) },
                    )
                }
            }

            // Optional Layer 2 OpenJev remote server (LAN / Tailscale)
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "可选 Layer 2 AI 语义自愈（OpenJev）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        "留空即 100% 本地离线运行。也可填写局域网或 Tailscale 上的 OpenJev 地址（如 http://100.x.y.z:8765）。",
                        style = MaterialTheme.typography.bodySmall,
                    )
                    OutlinedTextField(
                        value = settings.openjevUrl,
                        onValueChange = { updateSettings(settings.copy(openjevUrl = it)) },
                        label = { Text("OpenJev 服务地址（可选）") },
                        placeholder = { Text("http://100.x.y.z:8765") },
                        singleLine = true,
                        modifier = Modifier.fillMaxWidth(),
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        OutlinedButton(
                            onClick = {
                                openjevStatus = "检测中..."
                                scope.launch {
                                    val res = openJevClient.checkHealth(settings.openjevUrl)
                                    openjevStatus = if (res.ok) "✅ ${res.message}" else "⚠ ${res.message}"
                                }
                            }
                        ) {
                            Text("测试连接")
                        }
                        Text(
                            text = openjevStatus,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun SettingSwitchRow(
    title: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(title, style = MaterialTheme.typography.bodyMedium)
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}
