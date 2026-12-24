package com.voidinput.android

import android.content.Intent
import android.os.Bundle
import android.os.SystemClock
import android.provider.Settings
import android.view.MotionEvent
import android.view.inputmethod.InputMethodManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.changedToUpIgnoreConsumed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.launch
import java.io.File

class MainActivity : ComponentActivity() {
    override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
        TouchForceSnapshotBus.onMotionEvent(ev)
        return super.dispatchTouchEvent(ev)
    }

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

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        @Suppress("DEPRECATION")
        if (level >= TRIM_MEMORY_BACKGROUND ||
            level == TRIM_MEMORY_RUNNING_LOW ||
            level == TRIM_MEMORY_RUNNING_CRITICAL
        ) {
            OpenJevLocalEngine.unload()
            OpenJevNpuEngine.unload()
        }
    }
}

@OptIn(
    ExperimentalMaterial3Api::class,
    ExperimentalLayoutApi::class,
)
@Composable
private fun VoidInputSetupScreen(
    prefs: VoidInputPrefs,
    openJevClient: OpenJevClient,
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()
    var settings by remember { mutableStateOf(prefs.loadSettings()) }
    var sandboxText by remember { mutableStateOf("") }
    var remoteStatus by remember { mutableStateOf("未测试（点击右侧按钮检测远程服务）") }
    var localTestStatus by remember { mutableStateOf("下载或导入 GGUF 后可在此一键实测端侧概率推理") }
    var localTesting by remember { mutableStateOf(false) }
    var npuTestStatus by remember { mutableStateOf("下载或导入 .litertlm 模型后可在此一键实测 Tensor NPU 约束推理") }
    var npuTesting by remember { mutableStateOf(false) }
    var modelRevision by remember { mutableIntStateOf(0) }
    val downloadState by LocalModelManager.downloadState.collectAsState()
    val importState by LocalModelManager.importState.collectAsState()

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                settings = prefs.loadSettings()
                modelRevision++
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
        }
    }

    LaunchedEffect(downloadState.status, downloadState.activeModelId) {
        when (downloadState.status) {
            DownloadStatus.COMPLETED -> {
                settings = prefs.loadSettings()
                modelRevision++
                val preset = downloadState.activeModelId?.let { LocalModelManager.findAnyPreset(it) }
                val presetName = preset?.displayName ?: "模型"
                if (preset?.format == ModelFormat.LITERTLM || preset?.format == ModelFormat.LITERT_DIRECT) {
                    npuTestStatus = "✅ $presetName 下载完成并已启用"
                } else {
                    localTestStatus = "✅ $presetName 下载完成并已启用"
                }
            }
            DownloadStatus.CANCELLED, DownloadStatus.ERROR -> {
                modelRevision++
            }
            else -> Unit
        }
    }

    LaunchedEffect(importState.status) {
        if (importState.status == ImportStatus.COMPLETED) {
            settings = prefs.loadSettings()
            modelRevision++
            if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_NPU) {
                npuTestStatus = "已切换为导入 NPU 模型，可点击「测试 NPU 推理」验证"
            } else {
                localTestStatus = "已切换为导入模型，可点击「测试离线推理」验证"
            }
        }
    }

    fun updateSettings(next: VoidInputAndroidSettings) {
        settings = next
        prefs.saveSettings(next)
    }

    val importGgufLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        LocalModelManager.startImportFromUri(context, uri)
    }

    val importNpuLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument(),
    ) { uri ->
        if (uri == null) return@rememberLauncherForActivityResult
        LocalModelManager.startImportNpuFromUri(context, uri)
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("忘筌 · VoidInput", fontWeight = FontWeight.Bold)
                        Text(
                            "Android · v${BuildConfig.VERSION_NAME}",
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
                        "零选词框全拼 / 双拼 + 英文滑行混输 · 支持端侧离线 GGUF OpenJev 与折叠屏自动分体键盘",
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

            // Input scheme selector
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    Text(
                        "输入方案（全拼 + 7 套双拼 · 通用词库）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    FlowRow(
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
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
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
                        title = "大屏左右分体悬浮（类 iPad，中间透明可点击、边角缩放）",
                        checked = settings.splitFloatingKeyboard,
                        onCheckedChange = { updateSettings(settings.copy(splitFloatingKeyboard = it)) },
                    )
                    SettingSwitchRow(
                        title = "小屏单手悬浮键盘（可自由拖拽与缩放）",
                        checked = settings.floatingKeyboard,
                        onCheckedChange = { updateSettings(settings.copy(floatingKeyboard = it)) },
                    )
                    SettingSwitchRow(
                        title = "键帽显示双拼键位提示",
                        checked = settings.showXiaoheHints,
                        onCheckedChange = { updateSettings(settings.copy(showXiaoheHints = it)) },
                    )
                    SettingSwitchRow(
                        title = "按键触感震动（免打扰/睡眠自动静音）",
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

            // Built-in Smart Rambling Voice Dictation Card (Gemini Audio / Gemini Text / Local Offline Fallback)
            var showVoiceApiKey by remember { mutableStateOf(false) }
            var voiceTesting by remember { mutableStateOf(false) }
            var voiceTestStatus by remember { mutableStateOf("") }
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "语音听写与智能整理（句号上划）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        "支持按住说话（左划取消）与快划锁定自由说；联网时可用 Gemini 多模态直传实现类 Gboard 级中英混说与 Rambling 自我纠正，离线时自动无感回退至本地模型。",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        val voiceModes = listOf(
                            VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO to "Gemini 音频直传 (推荐)",
                            VoidInputPrefs.VOICE_MODE_LOCAL to "本地离线模型",
                            VoidInputPrefs.VOICE_MODE_RAW_ONLY to "仅语音原文",
                        )
                        voiceModes.forEach { (modeKey, modeLabel) ->
                            FilterChip(
                                selected = settings.voiceMode == modeKey,
                                onClick = { updateSettings(settings.copy(voiceMode = modeKey)) },
                                label = { Text(modeLabel) },
                            )
                        }
                    }

                    val activeFallbackModelFile = remember(modelRevision, downloadState, settings.localModelId, settings.localModelPath) {
                        LocalModelManager.resolveActiveModelFile(context, settings)
                    }
                    Text(
                        text = if (activeFallbackModelFile != null) {
                            "离线回退模型：${activeFallbackModelFile.name}（无网络或未填 Key 时自动切换）"
                        } else {
                            "离线回退：未下载本地 GGUF 模型，离线时将使用系统语音 + 基础标点"
                        },
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )

                    val isGeminiVoiceMode = settings.voiceMode == VoidInputPrefs.VOICE_MODE_GEMINI_AUDIO
                    if (isGeminiVoiceMode) {
                        OutlinedTextField(
                            value = settings.voiceGeminiApiKey,
                            onValueChange = { updateSettings(settings.copy(voiceGeminiApiKey = it)) },
                            label = { Text("Gemini API Key（Google AI Studio）") },
                            placeholder = { Text("AIza...") },
                            singleLine = true,
                            visualTransformation = if (showVoiceApiKey) {
                                VisualTransformation.None
                            } else {
                                PasswordVisualTransformation()
                            },
                            trailingIcon = {
                                TextButton(onClick = { showVoiceApiKey = !showVoiceApiKey }) {
                                    Text(if (showVoiceApiKey) "隐藏" else "显示")
                                }
                            },
                            modifier = Modifier.fillMaxWidth(),
                        )

                        val selectableModels = remember(settings.voiceCachedModels) {
                            (settings.voiceCachedModels + GeminiModelCatalog.CURATED_FALLBACK_MODELS)
                                .distinct()
                                .take(10)
                        }
                        Text(
                            text = if (settings.voiceCachedModels.isNotEmpty()) {
                                "可用模型（已按语音低延迟排序，点击选择）："
                            } else {
                                "推荐模型（填完 Key 点击下方按钮可实时拉取账号全部可用模型）："
                            },
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        FlowRow(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            selectableModels.forEach { modelId ->
                                FilterChip(
                                    selected = settings.voiceGeminiModel == modelId,
                                    onClick = { updateSettings(settings.copy(voiceGeminiModel = modelId)) },
                                    label = { Text(modelId) },
                                )
                            }
                        }

                        OutlinedTextField(
                            value = settings.voiceGeminiModel,
                            onValueChange = { updateSettings(settings.copy(voiceGeminiModel = it)) },
                            label = { Text("当前模型 ID（支持手动输入）") },
                            placeholder = { Text(VoidInputPrefs.DEFAULT_VOICE_GEMINI_MODEL) },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                        )

                        OutlinedTextField(
                            value = settings.voiceGeminiBaseUrl,
                            onValueChange = { updateSettings(settings.copy(voiceGeminiBaseUrl = it)) },
                            label = { Text("自定义 API 地址（可选，留空直连 Google）") },
                            placeholder = { Text(GeminiModelCatalog.DEFAULT_BASE_URL) },
                            singleLine = true,
                            modifier = Modifier.fillMaxWidth(),
                        )

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(10.dp),
                        ) {
                            Button(
                                enabled = !voiceTesting && settings.voiceGeminiApiKey.isNotBlank(),
                                onClick = {
                                    voiceTesting = true
                                    voiceTestStatus = "正在拉取可用模型并测试连接..."
                                    scope.launch {
                                        val res = GeminiVoiceClient.fetchAvailableModelsAndTest(
                                            apiKey = settings.voiceGeminiApiKey,
                                            selectedModel = settings.voiceGeminiModel,
                                            baseUrl = settings.voiceGeminiBaseUrl,
                                        )
                                        voiceTesting = false
                                        if (res.availableModels.isNotEmpty()) {
                                            val nextModel = if (settings.voiceGeminiModel in res.availableModels) {
                                                settings.voiceGeminiModel
                                            } else {
                                                res.availableModels.first()
                                            }
                                            updateSettings(
                                                settings.copy(
                                                    voiceCachedModels = res.availableModels.take(12),
                                                    voiceGeminiModel = nextModel,
                                                )
                                            )
                                        }
                                        voiceTestStatus = if (res.ok) "✅ ${res.summary}" else "⚠ ${res.summary}"
                                    }
                                },
                            ) {
                                Text(if (voiceTesting) "检测中..." else "拉取可用模型并测试")
                            }
                        }

                        if (voiceTestStatus.isNotBlank()) {
                            Text(
                                text = voiceTestStatus,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (voiceTestStatus.startsWith("⚠")) {
                                    MaterialTheme.colorScheme.error
                                } else {
                                    MaterialTheme.colorScheme.primary
                                },
                            )
                        }
                    }
                }
            }

            // Interactive Mac Force Touch Trackpad Training & Calibration Card
            ForceTouchCalibrationCard(
                calibration = settings.forceTouchCalibration,
                hapticEnabled = settings.hapticEnabled && !VoidKeyHaptics.isSystemDndOrSleepActive(context),
                onCalibrationChanged = { nextCal ->
                    updateSettings(settings.copy(forceTouchCalibration = nextCal))
                },
            )

            // Layer 2 OpenJev AI Semantic Rescoring Card (Local GGUF / Remote HTTP / Off)
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Text(
                        "Layer 2 AI 语义自愈（OpenJev）",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        val modeOptions = listOf(
                            VoidInputPrefs.OPENJEV_MODE_LOCAL to "本地离线模型 (GGUF)",
                            VoidInputPrefs.OPENJEV_MODE_NPU to "Tensor NPU (实验)",
                            VoidInputPrefs.OPENJEV_MODE_REMOTE to "远程 OpenJev (HTTP)",
                            VoidInputPrefs.OPENJEV_MODE_OFF to "关闭（仅词库+规则）",
                        )
                        modeOptions.forEach { (modeKey, modeLabel) ->
                            FilterChip(
                                selected = settings.openjevMode == modeKey,
                                onClick = {
                                    if (modeKey != VoidInputPrefs.OPENJEV_MODE_LOCAL) {
                                        OpenJevLocalEngine.unload()
                                    }
                                    if (modeKey != VoidInputPrefs.OPENJEV_MODE_NPU) {
                                        OpenJevNpuEngine.unload()
                                    }
                                    updateSettings(settings.copy(openjevMode = modeKey))
                                },
                                label = { Text(modeLabel) },
                            )
                        }
                    }

                    when (settings.openjevMode) {
                        VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
                            Text(
                                "纯端侧 llama.cpp ARM64 条件对数概率直读：零网络上传，键盘关闭 5 分钟后自动释放内存。",
                                style = MaterialTheme.typography.bodySmall,
                            )

                            if (!OpenJevNative.isAvailable) {
                                Text(
                                    "⚠ 当前运行环境未检测到 libvoidinput_openjev.so 原生推理库（请使用 arm64-v8a 真机安装包）。",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.error,
                                )
                            }

                            // Recompute downloaded status whenever modelRevision or downloadState updates
                            val activeFile = remember(modelRevision, downloadState, settings.localModelId, settings.localModelPath) {
                                LocalModelManager.resolveActiveModelFile(context, settings)
                            }

                            LocalModelManager.PRESETS.forEach { preset ->
                                val downloadedFile = remember(modelRevision, downloadState) {
                                    LocalModelManager.getPresetFile(context, preset.id)
                                }
                                val partBytes = remember(modelRevision, downloadState) {
                                    LocalModelManager.getPresetPartBytes(context, preset.id)
                                }
                                val isSelected = settings.localModelId == preset.id
                                val isThisDownloading =
                                    downloadState.activeModelId == preset.id &&
                                        (downloadState.status == DownloadStatus.DOWNLOADING ||
                                            downloadState.status == DownloadStatus.VERIFYING)

                                Surface(
                                    shape = MaterialTheme.shapes.medium,
                                    tonalElevation = if (isSelected) 4.dp else 1.dp,
                                    border = if (isSelected && downloadedFile != null) {
                                        BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary)
                                    } else {
                                        BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                                    },
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Column(
                                        modifier = Modifier.padding(12.dp),
                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Text(
                                                text = preset.displayName,
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = preset.badge,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = MaterialTheme.colorScheme.primary,
                                            )
                                        }
                                        Text(
                                            text = preset.description,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )

                                        if (isThisDownloading) {
                                            LinearProgressIndicator(
                                                progress = { downloadState.percent / 100f },
                                                modifier = Modifier.fillMaxWidth(),
                                            )
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                val progressLabel = if (downloadState.status == DownloadStatus.VERIFYING) {
                                                    "正在校验 GGUF 文件头..."
                                                } else {
                                                    "${LocalModelManager.formatBytes(downloadState.bytesDownloaded)} / ${LocalModelManager.formatBytes(downloadState.totalBytes)} (${downloadState.percent}%)"
                                                }
                                                Text(
                                                    text = progressLabel,
                                                    style = MaterialTheme.typography.bodySmall,
                                                )
                                                TextButton(
                                                    onClick = { LocalModelManager.cancelDownload() },
                                                ) {
                                                    Text("取消")
                                                }
                                            }
                                        } else {
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                if (downloadedFile != null) {
                                                    val sizeLabel = LocalModelManager.formatBytes(downloadedFile.length())
                                                    if (isSelected) {
                                                        Button(
                                                            onClick = {},
                                                            enabled = false,
                                                        ) {
                                                            Text("已启用 ($sizeLabel)")
                                                        }
                                                    } else {
                                                        OutlinedButton(
                                                            onClick = {
                                                                scope.launch {
                                                                    OpenJevLocalEngine.unloadAndAwait()
                                                                    updateSettings(
                                                                        settings.copy(
                                                                            localModelId = preset.id,
                                                                            localModelPath = "",
                                                                        )
                                                                    )
                                                                }
                                                            },
                                                        ) {
                                                            Text("启用 ($sizeLabel)")
                                                        }
                                                    }
                                                    TextButton(
                                                        onClick = {
                                                            scope.launch {
                                                                LocalModelManager.deletePresetModel(context, preset.id)
                                                                modelRevision++
                                                                if (settings.localModelId == preset.id) {
                                                                    localTestStatus = "已删除 ${preset.displayName}"
                                                                }
                                                            }
                                                        },
                                                    ) {
                                                        Text("删除")
                                                    }
                                                } else {
                                                    val anyTransferring =
                                                        downloadState.status == DownloadStatus.DOWNLOADING ||
                                                            downloadState.status == DownloadStatus.VERIFYING ||
                                                            importState.status == ImportStatus.IMPORTING
                                                    Button(
                                                        enabled = !anyTransferring,
                                                        onClick = {
                                                            LocalModelManager.startPresetDownload(context, preset)
                                                        },
                                                    ) {
                                                        Text(
                                                            if (partBytes > 0L) {
                                                                "继续下载 (已存 ${LocalModelManager.formatBytes(partBytes)})"
                                                            } else {
                                                                "下载模型"
                                                            }
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if (downloadState.status == DownloadStatus.ERROR && !downloadState.errorMessage.isNullOrBlank()) {
                                Text(
                                    text = "⚠ ${downloadState.errorMessage}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.error,
                                )
                            }

                            // Custom imported model summary (if active)
                            if (settings.localModelId == LocalModelManager.CUSTOM_MODEL_ID && settings.localModelPath.isNotBlank()) {
                                val customFile = File(settings.localModelPath)
                                val customValid = LocalModelManager.isValidGgufFile(customFile)
                                Surface(
                                    shape = MaterialTheme.shapes.medium,
                                    tonalElevation = 4.dp,
                                    border = BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(12.dp),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = "本地导入：${customFile.name}",
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = if (customValid) {
                                                    "已启用 · ${LocalModelManager.formatBytes(customFile.length())}"
                                                } else {
                                                    "文件不存在或已失效"
                                                },
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                        }
                                        TextButton(
                                            onClick = {
                                                scope.launch {
                                                    LocalModelManager.deleteCustomModel(context, settings.localModelPath)
                                                    updateSettings(
                                                        settings.copy(
                                                            localModelId = LocalModelManager.DEFAULT_MODEL_ID,
                                                            localModelPath = "",
                                                        )
                                                    )
                                                    modelRevision++
                                                }
                                            },
                                        ) {
                                            Text("移除")
                                        }
                                    }
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                val anyTransferring =
                                    downloadState.status == DownloadStatus.DOWNLOADING ||
                                        downloadState.status == DownloadStatus.VERIFYING ||
                                        importState.status == ImportStatus.IMPORTING
                                OutlinedButton(
                                    modifier = Modifier.weight(1f),
                                    enabled = !anyTransferring,
                                    onClick = {
                                        importGgufLauncher.launch(arrayOf("*/*"))
                                    },
                                ) {
                                    Text(if (importState.status == ImportStatus.IMPORTING) "导入中..." else "从手机导入 .gguf 文件")
                                }
                                Button(
                                    modifier = Modifier.weight(1f),
                                    enabled = !localTesting && activeFile != null && OpenJevNative.isAvailable,
                                    onClick = {
                                        val modelPath = activeFile?.absolutePath ?: return@Button
                                        localTesting = true
                                        localTestStatus = "正在加载模型并运行 2 句中文消歧自检..."
                                        scope.launch {
                                            val res = OpenJevLocalEngine.runSelfTest(modelPath)
                                            localTesting = false
                                            localTestStatus = if (res.ok) "✅ ${res.summary}" else "⚠ ${res.summary}"
                                        }
                                    },
                                ) {
                                    Text(if (localTesting) "推理中..." else "测试离线推理")
                                }
                            }

                            if (!importState.message.isNullOrBlank()) {
                                Text(
                                    text = importState.message!!,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            }
                            Text(
                                text = localTestStatus,
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }

                        VoidInputPrefs.OPENJEV_MODE_NPU -> {
                            val hasTensorNpu = remember { OpenJevNpuCapabilities.hasTensorEdgeTpuVendorLibs() }
                            Text(
                                "Google LiteRT-LM + EdgeTPU NPU 硬件加速：通过 LLGuidance 音节/候选正则约束单次解码，零幻觉且显著降低 CPU 发热。",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            Text(
                                text = if (hasTensorNpu) {
                                    "✅ 已检测到 Google Tensor EdgeTPU NPU 运行时 (libedgetpu_litert.so)"
                                } else {
                                    "⚠ 当前设备未检测到 libedgetpu_litert.so（仅支持 Pixel Tensor NPU 机型）"
                                },
                                style = MaterialTheme.typography.bodySmall,
                                color = if (hasTensorNpu) {
                                    MaterialTheme.colorScheme.primary
                                } else {
                                    MaterialTheme.colorScheme.error
                                },
                            )

                            val activeNpuFile = remember(modelRevision, downloadState, settings.npuModelId, settings.npuModelPath) {
                                LocalModelManager.resolveActiveNpuModelFile(context, settings)
                            }

                            LocalModelManager.NPU_PRESETS.forEach { preset ->
                                val downloadedFile = remember(modelRevision, downloadState) {
                                    LocalModelManager.getNpuPresetFile(context, preset.id)
                                }
                                val partBytes = remember(modelRevision, downloadState) {
                                    LocalModelManager.getPresetPartBytes(context, preset.id)
                                }
                                val isSelected = settings.npuModelId == preset.id
                                val isThisDownloading =
                                    downloadState.activeModelId == preset.id &&
                                        (downloadState.status == DownloadStatus.DOWNLOADING ||
                                            downloadState.status == DownloadStatus.VERIFYING)

                                Surface(
                                    shape = MaterialTheme.shapes.medium,
                                    tonalElevation = if (isSelected) 4.dp else 1.dp,
                                    border = if (isSelected && downloadedFile != null) {
                                        BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary)
                                    } else {
                                        BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant)
                                    },
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Column(
                                        modifier = Modifier.padding(12.dp),
                                        verticalArrangement = Arrangement.spacedBy(6.dp),
                                    ) {
                                        Row(
                                            modifier = Modifier.fillMaxWidth(),
                                            horizontalArrangement = Arrangement.SpaceBetween,
                                            verticalAlignment = Alignment.CenterVertically,
                                        ) {
                                            Text(
                                                text = preset.displayName,
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = preset.badge,
                                                style = MaterialTheme.typography.labelSmall,
                                                color = MaterialTheme.colorScheme.primary,
                                            )
                                        }
                                        Text(
                                            text = preset.description,
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )

                                        if (isThisDownloading) {
                                            LinearProgressIndicator(
                                                progress = { downloadState.percent / 100f },
                                                modifier = Modifier.fillMaxWidth(),
                                            )
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.SpaceBetween,
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                val progressLabel = if (downloadState.status == DownloadStatus.VERIFYING) {
                                                    if (preset.format == ModelFormat.LITERT_DIRECT) {
                                                        "正在校验 System-1 LiteRT 模型包..."
                                                    } else {
                                                        "正在校验 LITERTLM 文件头..."
                                                    }
                                                } else {
                                                    "${LocalModelManager.formatBytes(downloadState.bytesDownloaded)} / ${LocalModelManager.formatBytes(downloadState.totalBytes)} (${downloadState.percent}%)"
                                                }
                                                Text(
                                                    text = progressLabel,
                                                    style = MaterialTheme.typography.bodySmall,
                                                )
                                                TextButton(
                                                    onClick = { LocalModelManager.cancelDownload() },
                                                ) {
                                                    Text("取消")
                                                }
                                            }
                                        } else {
                                            Row(
                                                modifier = Modifier.fillMaxWidth(),
                                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                                verticalAlignment = Alignment.CenterVertically,
                                            ) {
                                                if (downloadedFile != null) {
                                                    val sizeLabel = LocalModelManager.formatBytes(
                                                        LocalModelManager.calculateModelSizeBytes(downloadedFile)
                                                    )
                                                    if (isSelected) {
                                                        Button(
                                                            onClick = {},
                                                            enabled = false,
                                                        ) {
                                                            Text("已启用 ($sizeLabel)")
                                                        }
                                                    } else {
                                                        OutlinedButton(
                                                            onClick = {
                                                                scope.launch {
                                                                    OpenJevNpuEngine.unloadAndAwait()
                                                                    updateSettings(
                                                                        settings.copy(
                                                                            npuModelId = preset.id,
                                                                            npuModelPath = "",
                                                                        )
                                                                    )
                                                                }
                                                            },
                                                        ) {
                                                            Text("启用 ($sizeLabel)")
                                                        }
                                                    }
                                                    TextButton(
                                                        onClick = {
                                                            scope.launch {
                                                                LocalModelManager.deletePresetModel(context, preset.id)
                                                                modelRevision++
                                                                if (settings.npuModelId == preset.id) {
                                                                    npuTestStatus = "已删除 ${preset.displayName}"
                                                                }
                                                            }
                                                        },
                                                    ) {
                                                        Text("删除")
                                                    }
                                                } else {
                                                    val anyTransferring =
                                                        downloadState.status == DownloadStatus.DOWNLOADING ||
                                                            downloadState.status == DownloadStatus.VERIFYING ||
                                                            importState.status == ImportStatus.IMPORTING
                                                    Button(
                                                        enabled = !anyTransferring,
                                                        onClick = {
                                                            LocalModelManager.startPresetDownload(context, preset)
                                                        },
                                                    ) {
                                                        Text(
                                                            if (partBytes > 0L) {
                                                                "继续下载 (已存 ${LocalModelManager.formatBytes(partBytes)})"
                                                            } else {
                                                                "下载模型"
                                                            }
                                                        )
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            if (downloadState.status == DownloadStatus.ERROR && !downloadState.errorMessage.isNullOrBlank()) {
                                Text(
                                    text = "⚠ ${downloadState.errorMessage}",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.error,
                                )
                            }

                            val localDirectBundles = remember(modelRevision, downloadState, settings.npuModelPath) {
                                val presetDirNames = LocalModelManager.NPU_PRESETS
                                    .filter { it.format == ModelFormat.LITERT_DIRECT }
                                    .map { it.fileName }
                                    .toSet()
                                LocalModelManager.findLocalDirectNpuBundles(context)
                                    .filter { it.name !in presetDirNames }
                            }
                            for (bundleDir in localDirectBundles) {
                                val isBundleSelected =
                                    settings.npuModelId == LocalModelManager.CUSTOM_MODEL_ID &&
                                        settings.npuModelPath == bundleDir.absolutePath
                                val bundleBytes = remember(bundleDir, modelRevision) {
                                    LocalModelManager.calculateModelSizeBytes(bundleDir)
                                }
                                Surface(
                                    shape = MaterialTheme.shapes.medium,
                                    tonalElevation = if (isBundleSelected) 4.dp else 1.dp,
                                    border = if (isBundleSelected) BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary) else null,
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(12.dp),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = "System-1 Direct NPU：${bundleDir.name}",
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = "直读原始 Logits · ${LocalModelManager.formatBytes(bundleBytes)}",
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                        }
                                        if (isBundleSelected) {
                                            Text(
                                                text = "使用中",
                                                style = MaterialTheme.typography.labelMedium,
                                                color = MaterialTheme.colorScheme.primary,
                                            )
                                        } else {
                                            OutlinedButton(
                                                onClick = {
                                                    scope.launch {
                                                        OpenJevNpuEngine.unloadAndAwait()
                                                        updateSettings(
                                                            settings.copy(
                                                                npuModelId = LocalModelManager.CUSTOM_MODEL_ID,
                                                                npuModelPath = bundleDir.absolutePath,
                                                            )
                                                        )
                                                        modelRevision++
                                                    }
                                                },
                                            ) {
                                                Text("启用")
                                            }
                                        }
                                    }
                                }
                            }

                            if (settings.npuModelId == LocalModelManager.CUSTOM_MODEL_ID &&
                                settings.npuModelPath.isNotBlank() &&
                                localDirectBundles.none { it.absolutePath == settings.npuModelPath }
                            ) {
                                val customFile = File(settings.npuModelPath)
                                val customValid = OpenJevNpuCapabilities.isValidAnyNpuModel(customFile)
                                Surface(
                                    shape = MaterialTheme.shapes.medium,
                                    tonalElevation = 4.dp,
                                    border = BorderStroke(1.5.dp, MaterialTheme.colorScheme.primary),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    Row(
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .padding(12.dp),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Column(modifier = Modifier.weight(1f)) {
                                            Text(
                                                text = "本地导入：${customFile.name}",
                                                style = MaterialTheme.typography.titleSmall,
                                                fontWeight = FontWeight.SemiBold,
                                            )
                                            Text(
                                                text = if (customValid) {
                                                    "已启用 · ${LocalModelManager.formatBytes(customFile.length())}"
                                                } else {
                                                    "文件不存在或已失效"
                                                },
                                                style = MaterialTheme.typography.bodySmall,
                                            )
                                        }
                                        TextButton(
                                            onClick = {
                                                scope.launch {
                                                    LocalModelManager.deleteCustomModel(context, settings.npuModelPath)
                                                    updateSettings(
                                                        settings.copy(
                                                            npuModelId = LocalModelManager.DEFAULT_NPU_MODEL_ID,
                                                            npuModelPath = "",
                                                        )
                                                    )
                                                    modelRevision++
                                                }
                                            },
                                        ) {
                                            Text("移除")
                                        }
                                    }
                                }
                            }

                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                val anyTransferring =
                                    downloadState.status == DownloadStatus.DOWNLOADING ||
                                        downloadState.status == DownloadStatus.VERIFYING ||
                                        importState.status == ImportStatus.IMPORTING
                                OutlinedButton(
                                    modifier = Modifier.weight(1f),
                                    enabled = !anyTransferring,
                                    onClick = {
                                        importNpuLauncher.launch(arrayOf("*/*"))
                                    },
                                ) {
                                    Text(if (importState.status == ImportStatus.IMPORTING) "导入中..." else "导入 .litertlm")
                                }
                                Button(
                                    modifier = Modifier.weight(1f),
                                    enabled = !npuTesting && activeNpuFile != null && hasTensorNpu,
                                    onClick = {
                                        val modelFile = activeNpuFile ?: return@Button
                                        val cacheDir = File(context.applicationContext.cacheDir, "litertlm").apply {
                                            if (!exists()) mkdirs()
                                        }
                                        val cfg = NpuEngineInitConfig(
                                            modelPath = modelFile.absolutePath,
                                            nativeLibraryDir = context.applicationInfo.nativeLibraryDir,
                                            cacheDir = cacheDir.absolutePath,
                                            maxNumTokens = 1024,
                                        )
                                        npuTesting = true
                                        npuTestStatus = "正在初始化 Tensor NPU 并运行 2 句中文约束推理自检..."
                                        scope.launch {
                                            val res = OpenJevNpuEngine.runSelfTest(cfg)
                                            npuTesting = false
                                            npuTestStatus = when {
                                                !res.ok -> "⚠ ${res.summary}"
                                                res.summary.contains("nonCpuFull=0") && !res.summary.contains("nonCpuFull=1") ->
                                                    "⚠ 未命中 NPU，已回退 CPU（端侧 ODC 编译仅允许系统白名单或离线 AOT 模型；日常建议切回本地 GGUF Qwen3-0.6B）\n${res.summary}"
                                                res.summary.contains("nonCpuFull=0") ->
                                                    "⚠ 部分子图回退 CPU，请留意以下详情：\n${res.summary}"
                                                else -> "✅ ${res.summary}"
                                            }
                                        }
                                    },
                                ) {
                                    Text(if (npuTesting) "NPU 推理中..." else "测试 NPU 推理")
                                }
                            }

                            if (!importState.message.isNullOrBlank()) {
                                Text(
                                    text = importState.message!!,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            }
                            Text(
                                text = npuTestStatus,
                                style = MaterialTheme.typography.bodySmall,
                                color = if (npuTestStatus.startsWith("⚠")) {
                                    MaterialTheme.colorScheme.error
                                } else {
                                    MaterialTheme.colorScheme.onSurface
                                },
                            )
                        }

                        VoidInputPrefs.OPENJEV_MODE_REMOTE -> {
                            Text(
                                "连接电脑或局域网 / Tailscale 上运行的 OpenJev 服务（scripts/openjev-server.py）。",
                                style = MaterialTheme.typography.bodySmall,
                            )
                            OutlinedTextField(
                                value = settings.openjevUrl,
                                onValueChange = { updateSettings(settings.copy(openjevUrl = it)) },
                                label = { Text("OpenJev 服务地址") },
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
                                        remoteStatus = "检测中..."
                                        scope.launch {
                                            val res = openJevClient.checkHealth(settings.openjevUrl)
                                            remoteStatus = if (res.ok) "✅ ${res.message}" else "⚠ ${res.message}"
                                        }
                                    }
                                ) {
                                    Text("测试连接")
                                }
                                Text(
                                    text = remoteStatus,
                                    style = MaterialTheme.typography.bodySmall,
                                )
                            }
                        }

                        else -> {
                            Text(
                                "当前以 0 MB 额外内存运行：使用本地双拼/英文词库与启发式语义纠偏实时护航，不加载大模型、不发起任何网络请求。",
                                style = MaterialTheme.typography.bodySmall,
                            )
                        }
                    }
                }
            }

            Spacer(modifier = Modifier.height(16.dp))
        }
    }
}

@Composable
private fun ForceTouchCalibrationCard(
    calibration: ForceTouchCalibration,
    hapticEnabled: Boolean,
    onCalibrationChanged: (ForceTouchCalibration) -> Unit,
) {
    val view = LocalView.current
    val density = LocalDensity.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val surfaceVariant = MaterialTheme.colorScheme.surfaceVariant
    val outlineColor = MaterialTheme.colorScheme.outlineVariant
    val onSurface = MaterialTheme.colorScheme.onSurface
    val onSurfaceVariant = MaterialTheme.colorScheme.onSurfaceVariant

    val latestCalibration by rememberUpdatedState(calibration)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestOnCalibrationChanged by rememberUpdatedState(onCalibrationChanged)

    // 0 = free test mode, 1 = 3-round guided calibration mode
    var trainingActive by remember { mutableStateOf(false) }
    var trainingRoundIdx by remember { mutableIntStateOf(0) }
    // Sub-step within each round: 0 = light glide, 1 = press down & drag, 2 = lighten without lifting
    var trainingStep by remember { mutableIntStateOf(0) }
    var recordedRounds by remember { mutableStateOf<List<ForceTouchTrainingRound>>(emptyList()) }
    var statusMessage by remember { mutableStateOf("") }

    var liveFusedForce by remember { mutableFloatStateOf(0f) }
    var liveBaseline by remember { mutableFloatStateOf(calibration.glideReference) }
    var livePressThresh by remember { mutableFloatStateOf(calibration.glideReference + calibration.effectivePressDelta()) }
    var liveReleaseThresh by remember { mutableFloatStateOf(calibration.glideReference) }
    var livePressed by remember { mutableStateOf(false) }
    var livePressureRaw by remember { mutableFloatStateOf(0f) }
    var liveMajorDp by remember { mutableFloatStateOf(0f) }
    var livePointerPos by remember { mutableStateOf<Offset?>(null) }

    val latestTrainingActive by rememberUpdatedState(trainingActive)
    val latestRoundIdx by rememberUpdatedState(trainingRoundIdx)
    val latestRecordedRounds by rememberUpdatedState(recordedRounds)

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    "触控板压感选区（模拟 Mac 触控板）",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.SemiBold,
                )
            }
            Text(
                "空格滑动移光标时，加力按压即震动「按下」开始拖选文字，拖选时可适当放松，放轻至松开阈值即震动「松开」完成选区。",
                style = MaterialTheme.typography.bodySmall,
                color = onSurfaceVariant,
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                FilterChip(
                    selected = !trainingActive,
                    onClick = {
                        trainingActive = false
                        statusMessage = ""
                    },
                    label = { Text("自由试手感") },
                )
                FilterChip(
                    selected = trainingActive,
                    onClick = {
                        trainingActive = true
                        trainingRoundIdx = 0
                        trainingStep = 0
                        recordedRounds = emptyList()
                        statusMessage = "请按提示完成 3 轮「轻滑 → 重按拖动 → 放轻」训练"
                    },
                    label = { Text("3 轮压感训练校准") },
                )
            }

            // Interactive touchpad surface (both Free Test AND Guided 3-Round Calibration)
            val padBorderColor = if (livePressed) primaryColor else outlineColor
            val padBgColor = if (livePressed) {
                primaryColor.copy(alpha = 0.14f)
            } else {
                surfaceVariant.copy(alpha = 0.55f)
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(168.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(padBgColor)
                    .border(if (livePressed) 2.dp else 1.dp, padBorderColor, RoundedCornerShape(14.dp))
                    .pointerInput(Unit) {
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            down.consume()
                            val tracker = ForceTouchTracker(latestCalibration)
                            var curStep = 0
                            val glideSamples = ArrayList<Float>(32)
                            var glideStartMs = SystemClock.uptimeMillis()
                            var roundGlideMed = 0f
                            var pressPeak = 0f
                            val holdSamples = ArrayList<Float>(32)
                            var pressPhaseStartMs = 0L
                            var releaseMin = 1f
                            var roundFinishedThisTouch = false

                            if (latestTrainingActive) {
                                trainingStep = 0
                            }
                            livePointerPos = down.position
                            livePressed = false

                            try {
                                while (true) {
                                    val event = awaitPointerEvent()
                                    val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                    val nowMs = SystemClock.uptimeMillis()
                                    livePointerPos = change.position

                                    val snap = TouchForceSnapshotBus.getForPointer(down.id.value.toInt())
                                    val rawP = snap?.pressure ?: change.pressure
                                    val rawMaj = snap?.touchMajorPx ?: 0f
                                    val rawMin = snap?.touchMinorPx ?: 0f
                                    val fused = ForceTouchSignalFusion.computeFusedForce(
                                        pressure = rawP,
                                        touchMajorPx = rawMaj,
                                        touchMinorPx = rawMin,
                                        density = density.density,
                                    )
                                    livePressureRaw = rawP
                                    liveMajorDp = rawMaj / density.density

                                    if (latestTrainingActive && !roundFinishedThisTouch) {
                                        liveFusedForce = fused
                                        when (curStep) {
                                            0 -> {
                                                // Step 0: Collect ~420ms of light gliding baseline
                                                if (nowMs - glideStartMs >= 60L) {
                                                    glideSamples.add(fused)
                                                }
                                                if (glideSamples.size >= 14 && (nowMs - glideStartMs) >= 480L) {
                                                    val sorted = glideSamples.sorted()
                                                    roundGlideMed = sorted[sorted.size / 2]
                                                    liveBaseline = roundGlideMed
                                                    livePressThresh = roundGlideMed + 0.09f
                                                    curStep = 1
                                                    trainingStep = 1
                                                    pressPeak = roundGlideMed
                                                    holdSamples.clear()
                                                    pressPhaseStartMs = 0L
                                                    VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                                }
                                            }
                                            1 -> {
                                                // Step 1: Detect deliberate firm press + brief drag hold
                                                if (fused > pressPeak) pressPeak = fused
                                                if (fused >= roundGlideMed + 0.065f) {
                                                    if (pressPhaseStartMs == 0L) {
                                                        pressPhaseStartMs = nowMs
                                                        livePressed = true
                                                        VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_DOWN)
                                                    }
                                                    holdSamples.add(fused)
                                                    if (holdSamples.size >= 12 && (nowMs - pressPhaseStartMs) >= 380L) {
                                                        curStep = 2
                                                        trainingStep = 2
                                                        releaseMin = fused
                                                    }
                                                }
                                            }
                                            2 -> {
                                                // Step 2: Detect intentional lightening without lifting
                                                if (fused < releaseMin) releaseMin = fused
                                                val dropTarget = roundGlideMed + (pressPeak - roundGlideMed) * 0.45f
                                                liveReleaseThresh = dropTarget
                                                if (fused <= dropTarget) {
                                                    livePressed = false
                                                    VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_UP)
                                                    val sortedHold = holdSamples.sorted()
                                                    val holdMed = sortedHold.getOrNull(sortedHold.size / 2) ?: pressPeak
                                                    val round = ForceTouchTrainingRound(
                                                        glideMedian = roundGlideMed,
                                                        pressPeak = pressPeak,
                                                        dragHoldMedian = holdMed,
                                                        releaseLow = releaseMin,
                                                    )
                                                    val nextRounds = latestRecordedRounds + round
                                                    recordedRounds = nextRounds
                                                    roundFinishedThisTouch = true
                                                    if (nextRounds.size >= 3) {
                                                        val newCal = ForceTouchCalibrator.computeCalibration(
                                                            rounds = nextRounds,
                                                            currentSensitivityScale = latestCalibration.sensitivityScale,
                                                        )
                                                        latestOnCalibrationChanged(newCal)
                                                        trainingActive = false
                                                        trainingRoundIdx = 0
                                                        trainingStep = 0
                                                        statusMessage = "✅ 3 轮校准完成！按下增量 Δ=${"%.2f".format(newCal.pressDelta)}，松开回差 ${(newCal.releaseRatio * 100).toInt()}%，可直接下方试手感。"
                                                    } else {
                                                        trainingRoundIdx = nextRounds.size
                                                        trainingStep = 0
                                                        statusMessage = "已完成 ${nextRounds.size}/3 轮，请抬手后开始第 ${nextRounds.size + 1} 轮。"
                                                    }
                                                }
                                            }
                                        }
                                    } else if (!latestTrainingActive) {
                                        // Free test mode using live ForceTouchTracker
                                        tracker.updateCalibration(latestCalibration)
                                        val step = tracker.onFusedForceSample(
                                            timeMs = nowMs,
                                            xPx = change.position.x,
                                            yPx = change.position.y,
                                            fusedForce = fused,
                                            density = density.density,
                                        )
                                        liveFusedForce = step.filteredForce
                                        liveBaseline = step.baseline
                                        livePressThresh = step.pressThreshold
                                        liveReleaseThresh = step.releaseThreshold
                                        livePressed = step.state == ForceTouchState.PRESSED
                                        when (step.event) {
                                            ForceTouchEvent.PRESS_DOWN -> {
                                                VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_DOWN)
                                            }
                                            ForceTouchEvent.RELEASE_UP -> {
                                                VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_UP)
                                            }
                                            ForceTouchEvent.NONE -> Unit
                                        }
                                    }

                                    if (change.changedToUpIgnoreConsumed() || !change.pressed) {
                                        change.consume()
                                        break
                                    }
                                    change.consume()
                                }
                            } finally {
                                livePressed = false
                                livePointerPos = null
                                liveFusedForce = 0f
                                if (latestTrainingActive && !roundFinishedThisTouch) {
                                    trainingStep = 0
                                    statusMessage = "第 ${latestRoundIdx + 1}/3 轮未完成（请勿中途抬手），请重试一次。"
                                }
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                // Live glowing touch indicator inside the pad
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val ptr = livePointerPos
                    if (ptr != null) {
                        val radius = if (livePressed) 34.dp.toPx() else 20.dp.toPx()
                        drawCircle(
                            color = primaryColor.copy(alpha = if (livePressed) 0.28f else 0.16f),
                            radius = radius,
                            center = ptr,
                        )
                        drawCircle(
                            color = primaryColor,
                            radius = if (livePressed) 10.dp.toPx() else 6.dp.toPx(),
                            center = ptr,
                        )
                    }
                }

                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier.padding(horizontal = 16.dp),
                ) {
                    val mainPrompt = if (trainingActive) {
                        val r = (trainingRoundIdx + 1).coerceAtMost(3)
                        when (trainingStep) {
                            0 -> "第 $r/3 轮 · ① 轻轻在区域内滑动"
                            1 -> "第 $r/3 轮 · ② 不抬手，用力按下去并略微拖动"
                            else -> "第 $r/3 轮 · ③ 不抬手，放轻手指直至震动松开"
                        }
                    } else {
                        when {
                            livePressed -> "✦ 已按下（拖选文字中）· 放轻可松开"
                            livePointerPos != null -> "⊹ 轻滑移光标 · 加力按压触发点击"
                            else -> "在此区域模拟触控板：轻滑 → 重按 → 放轻"
                        }
                    }
                    Text(
                        text = mainPrompt,
                        color = if (livePressed) primaryColor else onSurface,
                        fontSize = 14.sp,
                        fontWeight = FontWeight.SemiBold,
                        textAlign = TextAlign.Center,
                    )
                    Text(
                        text = "融合力度 ${"%.2f".format(liveFusedForce)} · 电容压感 ${"%.2f".format(livePressureRaw)} · 接触直径 ${"%.0f".format(liveMajorDp)}dp",
                        color = onSurfaceVariant,
                        fontSize = 11.5.sp,
                    )
                }
            }

            // Live Force Meter with T_up (release) and T_down (press) threshold markers
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(14.dp)
                    .clip(RoundedCornerShape(7.dp))
                    .background(surfaceVariant),
            ) {
                val maxScale = 0.85f
                val fillFrac = (liveFusedForce / maxScale).coerceIn(0f, 1f)
                drawRoundRect(
                    color = if (livePressed) primaryColor else primaryColor.copy(alpha = 0.55f),
                    size = Size(size.width * fillFrac, size.height),
                    cornerRadius = CornerRadius(7.dp.toPx(), 7.dp.toPx()),
                )
                val upX = ((liveReleaseThresh / maxScale).coerceIn(0f, 1f)) * size.width
                val downX = ((livePressThresh / maxScale).coerceIn(0f, 1f)) * size.width
                drawLine(
                    color = Color(0xFF16A34A),
                    start = Offset(upX, 0f),
                    end = Offset(upX, size.height),
                    strokeWidth = 2.5.dp.toPx(),
                )
                drawLine(
                    color = Color(0xFFDC2626),
                    start = Offset(downX, 0f),
                    end = Offset(downX, size.height),
                    strokeWidth = 2.5.dp.toPx(),
                )
            }

            Text(
                text = buildString {
                    if (calibration.calibratedSamples > 0) {
                        append("已个人校准（${calibration.calibratedSamples} 轮）· ")
                    } else {
                        append("默认参数 · ")
                    }
                    append("按下增量 Δ=${"%.2f".format(calibration.effectivePressDelta())} · 绿线=松开阈值 · 红线=按下阈值")
                },
                style = MaterialTheme.typography.bodySmall,
                color = onSurfaceVariant,
            )

            // Sensitivity fine-tune slider (lighter <-> firmer press)
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text("灵敏(轻按)", style = MaterialTheme.typography.labelSmall, color = onSurfaceVariant)
                Slider(
                    value = calibration.sensitivityScale,
                    onValueChange = { nextScale ->
                        onCalibrationChanged(calibration.copy(sensitivityScale = nextScale))
                    },
                    valueRange = 0.65f..1.45f,
                    modifier = Modifier.weight(1f),
                )
                Text("稳重(重按)", style = MaterialTheme.typography.labelSmall, color = onSurfaceVariant)
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    onClick = {
                        trainingActive = false
                        recordedRounds = emptyList()
                        statusMessage = "已恢复默认压感参数"
                        onCalibrationChanged(ForceTouchCalibration.DEFAULT)
                    },
                ) {
                    Text("恢复默认")
                }
                if (statusMessage.isNotBlank()) {
                    Text(
                        text = statusMessage,
                        style = MaterialTheme.typography.bodySmall,
                        color = primaryColor,
                        modifier = Modifier
                            .weight(1f)
                            .padding(start = 10.dp),
                    )
                }
            }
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
