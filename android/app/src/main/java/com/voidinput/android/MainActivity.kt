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
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.expandVertically
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.shrinkVertically
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Badge
import androidx.compose.material3.BadgedBox
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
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
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.changedToUpIgnoreConsumed
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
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
            var liveThemeConfig by remember { mutableStateOf(prefs.loadSettings().themeConfig) }
            val effectiveDark = liveThemeConfig.mode.resolveIsDark(isSystemInDarkTheme())
            val resolvedPalette = rememberKeyboardPalette(liveThemeConfig)
            val baseScheme = if (effectiveDark) darkColorScheme() else lightColorScheme()
            val colors = if (liveThemeConfig.preset != KeyboardThemePreset.DEFAULT || liveThemeConfig.hasAccentOverride) {
                baseScheme.copy(
                    primary = resolvedPalette.accentBg,
                    onPrimary = resolvedPalette.accentText,
                )
            } else {
                baseScheme
            }
            MaterialTheme(colorScheme = colors) {
                VoidInputSetupScreen(
                    prefs = prefs,
                    openJevClient = openJevClient,
                    onThemeConfigChanged = { liveThemeConfig = it },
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

private enum class SettingsTab(
    val label: String,
) {
    INPUT("输入"),
    APPEARANCE("外观"),
    AI_VOICE("AI 语音"),
    CALIBRATION("校准"),
}

@OptIn(
    ExperimentalMaterial3Api::class,
    ExperimentalLayoutApi::class,
)
@Composable
private fun VoidInputSetupScreen(
    prefs: VoidInputPrefs,
    openJevClient: OpenJevClient,
    onThemeConfigChanged: (KeyboardThemeConfig) -> Unit = {},
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()
    var settings by remember { mutableStateOf(prefs.loadSettings()) }
    var selectedTab by rememberSaveable { mutableStateOf(SettingsTab.INPUT) }
    var sandboxExpanded by rememberSaveable { mutableStateOf(false) }
    var sandboxText by rememberSaveable { mutableStateOf("") }

    var showVoiceApiKey by remember { mutableStateOf(false) }
    var voiceTesting by remember { mutableStateOf(false) }
    var voiceTestStatus by remember { mutableStateOf("") }
    var remoteStatus by remember { mutableStateOf("未测试（点击右侧按钮检测远程服务）") }
    var localTestStatus by remember { mutableStateOf("下载或导入 GGUF 后可在此一键实测端侧概率推理") }
    var localTesting by remember { mutableStateOf(false) }
    var npuTestStatus by remember { mutableStateOf("下载或导入 .litertlm 模型后可在此一键实测 Tensor NPU 约束推理") }
    var npuTesting by remember { mutableStateOf(false) }
    var modelRevision by remember { mutableIntStateOf(0) }
    val downloadState by LocalModelManager.downloadState.collectAsState()
    val importState by LocalModelManager.importState.collectAsState()
    val scrollStates = remember { SettingsTab.entries.associateWith { ScrollState(0) } }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                val refreshed = prefs.loadSettings()
                settings = refreshed
                onThemeConfigChanged(refreshed.themeConfig)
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
        onThemeConfigChanged(next.themeConfig)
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

    val isModelTransferActive =
        downloadState.status == DownloadStatus.DOWNLOADING ||
            downloadState.status == DownloadStatus.VERIFYING ||
            importState.status == ImportStatus.IMPORTING

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("忘筌 · VoidInput", fontWeight = FontWeight.Bold)
                        Text(
                            "Android · v${BuildConfig.VERSION_NAME}",
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                },
                actions = {
                    FilledTonalButton(
                        onClick = { sandboxExpanded = !sandboxExpanded },
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                        modifier = Modifier.padding(end = 10.dp),
                    ) {
                        Text(
                            text = if (sandboxExpanded) "收起试打" else "试打沙盒",
                            style = MaterialTheme.typography.labelLarge,
                        )
                    }
                },
            )
        },
        bottomBar = {
            NavigationBar {
                SettingsTab.entries.forEach { tab ->
                    val selected = selectedTab == tab
                    NavigationBarItem(
                        selected = selected,
                        onClick = { selectedTab = tab },
                        alwaysShowLabel = true,
                        label = {
                            Text(
                                text = tab.label,
                                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                            )
                        },
                        icon = {
                            val iconTint = if (selected) {
                                MaterialTheme.colorScheme.onSecondaryContainer
                            } else {
                                MaterialTheme.colorScheme.onSurfaceVariant
                            }
                            if (tab == SettingsTab.AI_VOICE && isModelTransferActive) {
                                BadgedBox(badge = { Badge() }) {
                                    SettingsTabIcon(tab = tab, tint = iconTint)
                                }
                            } else {
                                SettingsTabIcon(tab = tab, tint = iconTint)
                            }
                        },
                    )
                }
            }
        },
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
        ) {
            // Sticky collapsible typing sandbox accessible from every tab
            AnimatedVisibility(
                visible = sandboxExpanded,
                enter = expandVertically() + fadeIn(),
                exit = shrinkVertically() + fadeOut(),
            ) {
                Surface(
                    tonalElevation = 3.dp,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 16.dp, vertical = 10.dp),
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically,
                        ) {
                            Text(
                                "即时试打沙盒",
                                style = MaterialTheme.typography.labelLarge,
                                fontWeight = FontWeight.SemiBold,
                            )
                            if (sandboxText.isNotEmpty()) {
                                TextButton(
                                    onClick = { sandboxText = "" },
                                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 2.dp),
                                ) {
                                    Text("清空")
                                }
                            }
                        }
                        OutlinedTextField(
                            value = sandboxText,
                            onValueChange = { sandboxText = it },
                            label = { Text("点此测试当前键盘配置（如 womd / reavt）") },
                            placeholder = { Text("空格触控板移光标/压感框选 · 退格左滑删除 · 句号上划语音") },
                            minLines = 2,
                            maxLines = 4,
                            modifier = Modifier.fillMaxWidth(),
                        )
                    }
                }
            }

            val currentScrollState = scrollStates.getValue(selectedTab)
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .verticalScroll(currentScrollState)
                    .padding(horizontal = 16.dp, vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp),
            ) {
                when (selectedTab) {
                    SettingsTab.INPUT -> {
                        // Setup wizard card (compact)
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Text(
                                    "快速启用与切换",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.SemiBold,
                                )
                                Text(
                                    "零选词框全拼 / 双拼 + 英文滑行混输 · 空格触控板光标与蜂巢选字",
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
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

                        // Input scheme & fuzzy pinyin selector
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

                                HorizontalDivider(modifier = Modifier.padding(vertical = 4.dp))
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically,
                                ) {
                                    Column(modifier = Modifier.weight(1f)) {
                                        Text(
                                            "模糊音（全拼 / 双拼通用）",
                                            style = MaterialTheme.typography.titleSmall,
                                            fontWeight = FontWeight.SemiBold,
                                        )
                                        Text(
                                            if (settings.fuzzyPinyin.isEmpty()) {
                                                "当前未开启（零开销）· 可按需勾选声母或韵母模糊音"
                                            } else {
                                                "已开启 ${settings.fuzzyPinyin.size} 项模糊音"
                                            },
                                            style = MaterialTheme.typography.bodySmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                                        )
                                    }
                                    if (settings.fuzzyPinyin.isNotEmpty()) {
                                        TextButton(
                                            onClick = { updateSettings(settings.copy(fuzzyPinyin = emptySet())) },
                                        ) {
                                            Text("全部关闭")
                                        }
                                    }
                                }
                                Text(
                                    "声母模糊音",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    FuzzyPinyinOption.entries.filter { it.isInitial }.forEach { opt ->
                                        val enabled = opt.id in settings.fuzzyPinyin
                                        FilterChip(
                                            selected = enabled,
                                            onClick = {
                                                val next = if (enabled) {
                                                    settings.fuzzyPinyin - opt.id
                                                } else {
                                                    settings.fuzzyPinyin + opt.id
                                                }
                                                updateSettings(settings.copy(fuzzyPinyin = next))
                                            },
                                            label = { Text(opt.label) },
                                        )
                                    }
                                }
                                Text(
                                    "韵母模糊音（前后鼻音）",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    FuzzyPinyinOption.entries.filter { !it.isInitial }.forEach { opt ->
                                        val enabled = opt.id in settings.fuzzyPinyin
                                        FilterChip(
                                            selected = enabled,
                                            onClick = {
                                                val next = if (enabled) {
                                                    settings.fuzzyPinyin - opt.id
                                                } else {
                                                    settings.fuzzyPinyin + opt.id
                                                }
                                                updateSettings(settings.copy(fuzzyPinyin = next))
                                            },
                                            label = { Text(opt.label) },
                                        )
                                    }
                                }
                            }
                        }

                        // Typing habits & tactile feedback
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Text(
                                    "打字习惯与触感反馈",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.SemiBold,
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
                                SettingSwitchRow(
                                    title = "英文首句与 I 自动大写",
                                    checked = settings.autoCapitalize,
                                    onCheckedChange = { updateSettings(settings.copy(autoCapitalize = it)) },
                                )
                                SettingSwitchRow(
                                    title = "按键触感震动",
                                    subtitle = "睡眠/免打扰模式仅静音打字，保留触控板反馈",
                                    checked = settings.hapticEnabled,
                                    onCheckedChange = { updateSettings(settings.copy(hapticEnabled = it)) },
                                )
                            }
                        }
                    }

                    SettingsTab.APPEARANCE -> {
                        // Theme & Custom Color Appearance Card
                        KeyboardThemeSettingsCard(
                            themeConfig = settings.themeConfig,
                            onThemeConfigChanged = { nextTheme ->
                                updateSettings(settings.copy(themeConfig = nextTheme))
                            },
                        )

                        // Foldable & Keyboard layout settings
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Text(
                                    "键盘形态与折叠屏布局",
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
                                    title = "大屏左右分体悬浮（类 iPad）",
                                    subtitle = "中间透明可点击、支持边角缩放",
                                    checked = settings.splitFloatingKeyboard,
                                    onCheckedChange = { updateSettings(settings.copy(splitFloatingKeyboard = it)) },
                                )
                                SettingSwitchRow(
                                    title = "小屏单手悬浮键盘",
                                    subtitle = "可自由拖拽位置与缩放尺寸",
                                    checked = settings.floatingKeyboard,
                                    onCheckedChange = { updateSettings(settings.copy(floatingKeyboard = it)) },
                                )
                                SettingSwitchRow(
                                    title = "键帽显示双拼键位提示",
                                    checked = settings.showXiaoheHints,
                                    onCheckedChange = { updateSettings(settings.copy(showXiaoheHints = it)) },
                                )
                            }
                        }
                    }

                    SettingsTab.AI_VOICE -> {
                        // Built-in Smart Rambling Voice Dictation Card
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

                        // Layer 2 OpenJev AI Semantic Rescoring Card (Local GGUF / Tensor NPU / Remote HTTP / Off)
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
                                                                Button(
                                                                    enabled = !isModelTransferActive,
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
                                            OutlinedButton(
                                                modifier = Modifier.weight(1f),
                                                enabled = !isModelTransferActive,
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
                                                                Button(
                                                                    enabled = !isModelTransferActive,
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
                                            OutlinedButton(
                                                modifier = Modifier.weight(1f),
                                                enabled = !isModelTransferActive,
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
                    }

                    SettingsTab.CALIBRATION -> {
                        // Interactive Mac Force Touch Numbered-Target Course & Telemetry Calibration Card
                        ForceTouchCalibrationCard(
                            calibration = settings.forceTouchCalibration,
                            hapticEnabled = settings.hapticEnabled,
                            onCalibrationChanged = { nextCal ->
                                updateSettings(settings.copy(forceTouchCalibration = nextCal))
                            },
                        )

                        // Local Correction Log & Accuracy Diagnostics Card
                        val correctionLogFile = remember(context) { CorrectionLogStorage.resolveFile(context) }
                        var correctionSummary by remember(modelRevision) {
                            mutableStateOf(CorrectionLogStorage.readSummary(correctionLogFile))
                        }
                        Card(modifier = Modifier.fillMaxWidth()) {
                            Column(
                                modifier = Modifier.padding(16.dp),
                                verticalArrangement = Arrangement.spacedBy(10.dp),
                            ) {
                                Text(
                                    "准确率诊断与本地改字日志",
                                    style = MaterialTheme.typography.titleMedium,
                                    fontWeight = FontWeight.SemiBold,
                                )
                                SettingSwitchRow(
                                    title = "本地改字日志",
                                    subtitle = "仅存本机，记录蜂巢改字与中英强转以排查准确率瓶颈",
                                    checked = settings.logCorrections,
                                    onCheckedChange = { updateSettings(settings.copy(logCorrections = it)) },
                                )
                                if (settings.logCorrections || correctionSummary.totalEntries > 0) {
                                    HorizontalDivider(modifier = Modifier.padding(vertical = 2.dp))
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically,
                                    ) {
                                        Column(
                                            modifier = Modifier.weight(1f),
                                            verticalArrangement = Arrangement.spacedBy(4.dp),
                                        ) {
                                            Text(
                                                text = "已记录 ${correctionSummary.totalEntries} 次改字（蜂巢 ${correctionSummary.honeycombCount} · 候选条 ${correctionSummary.fallbackCount} · 中英强转 ${correctionSummary.reconvertCount}）",
                                                style = MaterialTheme.typography.bodySmall,
                                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                            )
                                            if (correctionSummary.recentEdits.isNotEmpty()) {
                                                Text(
                                                    text = "最近：${correctionSummary.recentEdits.joinToString("、")}",
                                                    style = MaterialTheme.typography.bodySmall,
                                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                                )
                                            }
                                        }
                                        if (correctionSummary.totalEntries > 0) {
                                            TextButton(
                                                onClick = {
                                                    CorrectionLogStorage.clear(correctionLogFile)
                                                    correctionSummary = CorrectionLogSummary()
                                                },
                                            ) {
                                                Text("清空日志")
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                Spacer(modifier = Modifier.height(12.dp))
            }
        }
    }
}

@Composable
private fun SettingsTabIcon(
    tab: SettingsTab,
    tint: Color,
) {
    Canvas(modifier = Modifier.size(22.dp)) {
        val w = size.width
        val h = size.height
        val sw = 1.8.dp.toPx()
        val stroke = Stroke(width = sw, cap = StrokeCap.Round, join = StrokeJoin.Round)
        when (tab) {
            SettingsTab.INPUT -> {
                // Minimal keyboard outline + key dots + spacebar
                drawRoundRect(
                    color = tint,
                    topLeft = Offset(w * 0.08f, h * 0.22f),
                    size = Size(w * 0.84f, h * 0.56f),
                    cornerRadius = CornerRadius(3.dp.toPx(), 3.dp.toPx()),
                    style = stroke,
                )
                val dotR = 1.15.dp.toPx()
                for (i in 0..3) {
                    val cx = w * (0.24f + i * 0.173f)
                    drawCircle(color = tint, radius = dotR, center = Offset(cx, h * 0.42f))
                }
                drawLine(
                    color = tint,
                    start = Offset(w * 0.30f, h * 0.62f),
                    end = Offset(w * 0.70f, h * 0.62f),
                    strokeWidth = sw,
                    cap = StrokeCap.Round,
                )
            }
            SettingsTab.APPEARANCE -> {
                // Palette circle with swatch dots
                drawCircle(
                    color = tint,
                    radius = w * 0.39f,
                    center = Offset(w * 0.50f, h * 0.50f),
                    style = stroke,
                )
                val dotR = 1.45.dp.toPx()
                drawCircle(color = tint, radius = dotR, center = Offset(w * 0.36f, h * 0.40f))
                drawCircle(color = tint, radius = dotR, center = Offset(w * 0.58f, h * 0.35f))
                drawCircle(color = tint, radius = dotR, center = Offset(w * 0.65f, h * 0.56f))
                drawCircle(color = tint, radius = dotR * 1.1f, center = Offset(w * 0.40f, h * 0.62f))
            }
            SettingsTab.AI_VOICE -> {
                // Four-point AI sparkle star + micro accent dot
                val path = Path().apply {
                    moveTo(w * 0.48f, h * 0.12f)
                    quadraticTo(w * 0.52f, h * 0.46f, w * 0.86f, h * 0.50f)
                    quadraticTo(w * 0.52f, h * 0.54f, w * 0.48f, h * 0.88f)
                    quadraticTo(w * 0.44f, h * 0.54f, w * 0.10f, h * 0.50f)
                    quadraticTo(w * 0.44f, h * 0.46f, w * 0.48f, h * 0.12f)
                    close()
                }
                drawPath(path = path, color = tint, style = stroke)
                drawCircle(color = tint, radius = 1.4.dp.toPx(), center = Offset(w * 0.80f, h * 0.22f))
            }
            SettingsTab.CALIBRATION -> {
                // Precision target crosshair
                val c = Offset(w * 0.50f, h * 0.50f)
                drawCircle(color = tint, radius = w * 0.34f, center = c, style = stroke)
                drawCircle(color = tint, radius = 2.0.dp.toPx(), center = c)
                drawLine(color = tint, start = Offset(w * 0.50f, h * 0.08f), end = Offset(w * 0.50f, h * 0.24f), strokeWidth = sw, cap = StrokeCap.Round)
                drawLine(color = tint, start = Offset(w * 0.50f, h * 0.76f), end = Offset(w * 0.50f, h * 0.92f), strokeWidth = sw, cap = StrokeCap.Round)
                drawLine(color = tint, start = Offset(w * 0.08f, h * 0.50f), end = Offset(w * 0.24f, h * 0.50f), strokeWidth = sw, cap = StrokeCap.Round)
                drawLine(color = tint, start = Offset(w * 0.76f, h * 0.50f), end = Offset(w * 0.92f, h * 0.50f), strokeWidth = sw, cap = StrokeCap.Round)
            }
        }
    }
}

@Composable
private fun ForceTouchCalibrationCard(
    calibration: ForceTouchCalibration,
    hapticEnabled: Boolean,
    onCalibrationChanged: (ForceTouchCalibration) -> Unit,
) {
    val context = LocalContext.current
    val view = LocalView.current
    val density = LocalDensity.current
    val primaryColor = MaterialTheme.colorScheme.primary
    val surfaceVariant = MaterialTheme.colorScheme.surfaceVariant
    val outlineColor = MaterialTheme.colorScheme.outlineVariant
    val onSurface = MaterialTheme.colorScheme.onSurface
    val onSurfaceVariant = MaterialTheme.colorScheme.onSurfaceVariant

    val telemetryFile = remember(context) { ForceTouchTelemetryStorage.resolveFile(context) }
    val sessionId = remember { "s_${System.currentTimeMillis()}" }

    val latestCalibration by rememberUpdatedState(calibration)
    val latestHaptic by rememberUpdatedState(hapticEnabled)
    val latestOnCalibrationChanged by rememberUpdatedState(onCalibrationChanged)

    // false = "collect" (data collection & auto-calibration), true = "verify" (strict live tracker test)
    var verifyMode by remember { mutableStateOf(false) }
    var targets by remember { mutableStateOf(TargetCourseGenerator.generateTargets(count = 5)) }
    var activeTargetIdx by remember { mutableIntStateOf(0) } // 0..4 (5 = awaiting tail flush)
    var sessionRoundNum by remember { mutableIntStateOf(1) }
    var savedSummary by remember { mutableStateOf(ForceTouchTelemetryStorage.readSummary(telemetryFile)) }
    var statusMessage by remember { mutableStateOf("") }

    var canvasWidthPx by remember { mutableFloatStateOf(1f) }
    var canvasHeightPx by remember { mutableFloatStateOf(1f) }
    var cursorNormX by remember { mutableFloatStateOf(0.5f) }
    var cursorNormY by remember { mutableFloatStateOf(0.5f) }
    var cursorInTarget by remember { mutableStateOf(false) }
    var fingerActive by remember { mutableStateOf(false) }
    var falseTriggerFlashUntilMs by remember { mutableStateOf(0L) }
    var roundFalseTriggersCount by remember { mutableIntStateOf(0) }

    var liveTrendRatio by remember { mutableFloatStateOf(0f) }
    var livePressureRaw by remember { mutableFloatStateOf(0f) }
    var liveMajorDp by remember { mutableFloatStateOf(0f) }
    var liveMinorDp by remember { mutableFloatStateOf(0f) }

    // Mutable per-round buffers persisted across finger lifts within the same 1..5 round
    val roundFrames = remember { mutableListOf<TelemetryFrameRecord>() }
    val roundHits = remember { mutableListOf<TelemetryHitRecord>() }
    val roundFalseTriggers = remember { mutableListOf<TelemetryFalseTriggerRecord>() }
    val sessionTrainingRounds = remember { mutableListOf<ForceTouchTrainingRound>() }
    val roundStartMsRef = remember { longArrayOf(-1L) }

    val latestVerifyMode by rememberUpdatedState(verifyMode)
    val latestTargets by rememberUpdatedState(targets)
    val latestCanvasW by rememberUpdatedState(canvasWidthPx)
    val latestCanvasH by rememberUpdatedState(canvasHeightPx)

    val targetRadiusDp = 18f
    val hitAimRadiusDp = 24f

    fun resetRoundBuffers(generateFreshTargets: Boolean) {
        roundFrames.clear()
        roundHits.clear()
        roundFalseTriggers.clear()
        roundStartMsRef[0] = -1L
        activeTargetIdx = 0
        roundFalseTriggersCount = 0
        cursorInTarget = false
        if (generateFreshTargets) {
            targets = TargetCourseGenerator.generateTargets(count = 5)
        }
    }

    fun finalizeAndPersistRound() {
        if (roundHits.isEmpty() && roundFrames.isEmpty()) return
        val wDp = (latestCanvasW / density.density).coerceAtLeast(1f)
        val hDp = (latestCanvasH / density.density).coerceAtLeast(1f)
        val log = ForceTouchRoundLog(
            sessionId = sessionId,
            roundNumber = sessionRoundNum,
            mode = if (latestVerifyMode) "verify" else "collect",
            timestampEpochMs = System.currentTimeMillis(),
            deviceModel = ForceTouchTelemetryStorage.currentDeviceLabel(),
            density = density.density,
            canvasWidthDp = wDp,
            canvasHeightDp = hDp,
            targetRadiusDp = targetRadiusDp,
            targets = latestTargets.toList(),
            hits = roundHits.toList(),
            falseTriggers = roundFalseTriggers.toList(),
            frames = roundFrames.toList(),
        )
        try {
            ForceTouchTelemetryStorage.appendRound(telemetryFile, log)
            savedSummary = ForceTouchTelemetryStorage.readSummary(telemetryFile)
        } catch (_: Throwable) {
            // Keep UI responsive even if storage write fails
        }

        if (!latestVerifyMode && roundHits.isNotEmpty()) {
            val maxNoise = roundHits.maxOf { it.glideNoiseExpand }.coerceIn(0.02f, 0.14f)
            val peaks = roundHits.map { it.pressExpandPeak }.sorted()
            val medPeak = peaks[peaks.size / 2].coerceAtLeast(0.12f)
            sessionTrainingRounds.add(
                ForceTouchTrainingRound(
                    glideNoiseExpand = maxNoise,
                    pressExpandPeak = medPeak,
                    releaseContractPeak = 0.14f,
                ),
            )
            if (sessionTrainingRounds.size >= 3) {
                val newCal = ForceTouchCalibrator.computeCalibration(
                    rounds = sessionTrainingRounds,
                    currentSensitivityScale = latestCalibration.sensitivityScale,
                )
                latestOnCalibrationChanged(newCal)
                statusMessage = "✅ 第 $sessionRoundNum 轮已记录并更新个人校准（阈值 +${(newCal.effectivePressExpandRatio() * 100).toInt()}%），可继续多打几轮丰富数据！"
            } else {
                statusMessage = "✅ 第 $sessionRoundNum 轮已保存（${roundFrames.size} 帧），继续按顺序点按新圆圈（建议 3~5 轮）"
            }
        } else {
            statusMessage = "✅ 验收第 $sessionRoundNum 轮完成：5/5 命中，滑动误触 ${roundFalseTriggers.size} 次"
        }

        android.util.Log.i(
            "VoidInputForceData",
            "Saved round=$sessionRoundNum mode=${log.mode} hits=${log.hits.size} fp=${log.falseTriggers.size} frames=${log.frames.size}",
        )
        sessionRoundNum += 1
        resetRoundBuffers(generateFreshTargets = true)
    }

    // Auto-flush completed round after the 280ms post-hit tail even if user holds finger completely motionless
    LaunchedEffect(activeTargetIdx, targets) {
        if (activeTargetIdx >= targets.size && roundHits.isNotEmpty()) {
            kotlinx.coroutines.delay(320L)
            if (activeTargetIdx >= targets.size && roundHits.isNotEmpty()) {
                finalizeAndPersistRound()
            }
        }
    }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            Text(
                "触控板压感打点采集 & 校准",
                style = MaterialTheme.typography.titleMedium,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                "在下方触控板区单指滑动，控制上方光标按 1 → 5 顺序移动并自然按压圆圈。所有 240Hz 原始压感/椭圆/朝向/位移数据会自动落盘，既用于自动校准也可导出分析优化手感。",
                style = MaterialTheme.typography.bodySmall,
                color = onSurfaceVariant,
            )

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                FilterChip(
                    selected = !verifyMode,
                    onClick = {
                        verifyMode = false
                        resetRoundBuffers(generateFreshTargets = true)
                        statusMessage = "采集模式：按 1 → 5 自然力度点按，重复 3~5 轮即可采集完整样本并自动校准"
                    },
                    label = { Text("打点采集 & 校准") },
                )
                FilterChip(
                    selected = verifyMode,
                    onClick = {
                        verifyMode = true
                        resetRoundBuffers(generateFreshTargets = true)
                        statusMessage = "实测验收：使用当前正式算法，检验 1 → 5 命中率与滑动误触"
                    },
                    label = { Text("实测验收") },
                )
            }

            // TOP CANVAS: Virtual screen with 5 randomly positioned numbered circles & live cursor
            val nowUiMs = SystemClock.uptimeMillis()
            val showFalseFlash = nowUiMs < falseTriggerFlashUntilMs
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(216.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(surfaceVariant.copy(alpha = 0.45f))
                    .border(
                        width = if (showFalseFlash) 2.dp else 1.dp,
                        color = when {
                            showFalseFlash -> Color(0xFFD97706)
                            cursorInTarget -> Color(0xFF16A34A)
                            else -> outlineColor
                        },
                        shape = RoundedCornerShape(14.dp),
                    )
                    .onSizeChanged { sz ->
                        canvasWidthPx = sz.width.toFloat().coerceAtLeast(1f)
                        canvasHeightPx = sz.height.toFloat().coerceAtLeast(1f)
                    },
            ) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val w = size.width
                    val h = size.height
                    val rPx = targetRadiusDp.dp.toPx()

                    // Subtle optical dot grid
                    val gridStep = 28.dp.toPx()
                    var gx = gridStep
                    while (gx < w) {
                        var gy = gridStep
                        while (gy < h) {
                            drawCircle(
                                color = outlineColor.copy(alpha = 0.28f),
                                radius = 1.2.dp.toPx(),
                                center = Offset(gx, gy),
                            )
                            gy += gridStep
                        }
                        gx += gridStep
                    }

                    // Faint guide segment connecting consecutive targets
                    for (i in 0 until targets.size - 1) {
                        val a = targets[i]
                        val b = targets[i + 1]
                        drawLine(
                            color = outlineColor.copy(alpha = if (i < activeTargetIdx) 0.18f else 0.35f),
                            start = Offset(a.normX * w, a.normY * h),
                            end = Offset(b.normX * w, b.normY * h),
                            strokeWidth = 1.2.dp.toPx(),
                        )
                    }

                    val textPaint = android.graphics.Paint().apply {
                        isAntiAlias = true
                        textAlign = android.graphics.Paint.Align.CENTER
                        textSize = 15.sp.toPx()
                        typeface = android.graphics.Typeface.DEFAULT_BOLD
                    }
                    val fm = textPaint.fontMetrics
                    val textOffsetY = -(fm.ascent + fm.descent) * 0.5f

                    for ((idx, target) in targets.withIndex()) {
                        val cx = target.normX * w
                        val cy = target.normY * h
                        val isDone = idx < activeTargetIdx
                        val isCurrent = idx == activeTargetIdx

                        when {
                            isDone -> {
                                drawCircle(
                                    color = Color(0xFF16A34A).copy(alpha = 0.22f),
                                    radius = rPx,
                                    center = Offset(cx, cy),
                                )
                                drawCircle(
                                    color = Color(0xFF16A34A),
                                    radius = rPx,
                                    center = Offset(cx, cy),
                                    style = Stroke(width = 2.dp.toPx()),
                                )
                                textPaint.color = android.graphics.Color.rgb(22, 163, 74)
                                drawContext.canvas.nativeCanvas.drawText("✓", cx, cy + textOffsetY, textPaint)
                            }
                            isCurrent -> {
                                val ringColor = if (cursorInTarget) Color(0xFF16A34A) else primaryColor
                                drawCircle(
                                    color = ringColor.copy(alpha = if (cursorInTarget) 0.26f else 0.16f),
                                    radius = rPx * if (cursorInTarget) 1.38f else 1.25f,
                                    center = Offset(cx, cy),
                                )
                                drawCircle(
                                    color = ringColor,
                                    radius = rPx,
                                    center = Offset(cx, cy),
                                )
                                textPaint.color = android.graphics.Color.WHITE
                                drawContext.canvas.nativeCanvas.drawText("${target.number}", cx, cy + textOffsetY, textPaint)
                            }
                            else -> {
                                drawCircle(
                                    color = surfaceVariant.copy(alpha = 0.85f),
                                    radius = rPx * 0.92f,
                                    center = Offset(cx, cy),
                                )
                                drawCircle(
                                    color = outlineColor,
                                    radius = rPx * 0.92f,
                                    center = Offset(cx, cy),
                                    style = Stroke(width = 1.5.dp.toPx()),
                                )
                                textPaint.color = android.graphics.Color.argb(170, 120, 126, 138)
                                drawContext.canvas.nativeCanvas.drawText("${target.number}", cx, cy + textOffsetY, textPaint)
                            }
                        }
                    }

                    // Live virtual trackpad cursor reticle
                    val ptrX = cursorNormX * w
                    val ptrY = cursorNormY * h
                    val cursorColor = when {
                        showFalseFlash -> Color(0xFFD97706)
                        cursorInTarget -> Color(0xFF16A34A)
                        else -> primaryColor
                    }
                    drawCircle(
                        color = cursorColor.copy(alpha = if (fingerActive) 0.24f else 0.12f),
                        radius = if (fingerActive) 13.dp.toPx() else 9.dp.toPx(),
                        center = Offset(ptrX, ptrY),
                    )
                    drawCircle(
                        color = Color.White,
                        radius = 5.5.dp.toPx(),
                        center = Offset(ptrX, ptrY),
                    )
                    drawCircle(
                        color = cursorColor,
                        radius = 4.dp.toPx(),
                        center = Offset(ptrX, ptrY),
                    )
                }

                // Top-left live HUD badge
                val activeNum = (activeTargetIdx + 1).coerceAtMost(targets.size)
                Text(
                    text = when {
                        showFalseFlash -> "⚠ 滑动中误触（$roundFalseTriggersCount 次）"
                        activeTargetIdx >= targets.size -> "✓ 本轮完成，正在收尾..."
                        cursorInTarget -> "● 已瞄准 #$activeNum · 自然按压"
                        else -> "第 $sessionRoundNum 轮 · 请移至 #$activeNum"
                    },
                    fontSize = 11.5.sp,
                    fontWeight = FontWeight.SemiBold,
                    color = when {
                        showFalseFlash -> Color(0xFFD97706)
                        cursorInTarget -> Color(0xFF16A34A)
                        else -> onSurface
                    },
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(horizontal = 10.dp, vertical = 6.dp),
                )
            }

            // BOTTOM TRACKPAD SURFACE: Relative mouse control (mirrors real Spacebar trackpad)
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(138.dp)
                    .clip(RoundedCornerShape(14.dp))
                    .background(if (fingerActive) primaryColor.copy(alpha = 0.11f) else surfaceVariant.copy(alpha = 0.65f))
                    .border(
                        width = if (fingerActive) 2.dp else 1.dp,
                        color = if (fingerActive) primaryColor else outlineColor,
                        shape = RoundedCornerShape(14.dp),
                    )
                    .pointerInput(Unit) {
                        val accelRefPx = with(density) { 10.dp.toPx() }.coerceAtLeast(1f)
                        awaitEachGesture {
                            val down = awaitFirstDown(requireUnconsumed = false)
                            down.consume()
                            val pointerId = down.id.value.toInt()
                            var lastPos = down.position
                            var prevTimeMs = SystemClock.uptimeMillis()
                            fingerActive = true
                            TouchForceSnapshotBus.clearHighRateSamples()
                            TouchForceSnapshotBus.highRateCaptureEnabled = true

                            val tracker = ForceTouchTracker(latestCalibration)
                            var localEmaS = 0f
                            var hasLocalEma = false
                            var enteredTargetAtMs = -1L
                            var entryMinS = Float.MAX_VALUE
                            var entryMinPressure = Float.MAX_VALUE
                            var gentleExpandSinceMs = -1L
                            var gentlePressSinceMs = -1L
                            var dwellStillSinceMs = -1L
                            var maxGlideNoiseThisHop = 0.03f
                            var onTargetPeakExpand = 0f
                            var postHitTailUntilMs = -1L
                            var postHitBaseS = 0f
                            var pendingRoundFlush = false
                            var lastHitIdx = -1

                            if (roundStartMsRef[0] < 0L) {
                                roundStartMsRef[0] = prevTimeMs
                            }

                            try {
                                while (true) {
                                    val event = awaitPointerEvent()
                                    val change = event.changes.firstOrNull { it.id == down.id } ?: break
                                    val nowMs = SystemClock.uptimeMillis()
                                    val isUp = change.changedToUpIgnoreConsumed() || !change.pressed

                                    val dxPx = change.position.x - lastPos.x
                                    val dyPx = change.position.y - lastPos.y
                                    lastPos = change.position
                                    val dtMs = (nowMs - prevTimeMs).coerceAtLeast(1L)
                                    prevTimeMs = nowMs

                                    val stepDistPx = kotlin.math.hypot(dxPx.toDouble(), dyPx.toDouble()).toFloat()
                                    val speedDpPerSec = ((stepDistPx / density.density) * 1000f) / dtMs.toFloat()
                                    val accel = 1f + (stepDistPx / (accelRefPx * 1.15f)).coerceIn(0f, 1.25f)
                                    val cW = latestCanvasW.coerceAtLeast(1f)
                                    val cH = latestCanvasH.coerceAtLeast(1f)
                                    if (!isUp && stepDistPx > 0.01f) {
                                        cursorNormX = (cursorNormX + (dxPx * accel) / cW).coerceIn(0.03f, 0.97f)
                                        cursorNormY = (cursorNormY + (dyPx * accel) / cH).coerceIn(0.05f, 0.95f)
                                    }

                                    // Compute distance to current active target
                                    val curTargets = latestTargets
                                    val tgtIdx = activeTargetIdx
                                    val activeTgt = curTargets.getOrNull(tgtIdx)
                                    val distToTargetDp = if (activeTgt != null) {
                                        val dxT = (cursorNormX - activeTgt.normX) * cW
                                        val dyT = (cursorNormY - activeTgt.normY) * cH
                                        kotlin.math.hypot(dxT.toDouble(), dyT.toDouble()).toFloat() / density.density
                                    } else {
                                        999f
                                    }
                                    val inTargetNow = activeTgt != null && distToTargetDp <= hitAimRadiusDp
                                    cursorInTarget = inTargetNow

                                    // Drain full native-rate MotionEvent samples (up to 240Hz)
                                    val rawBatch = TouchForceSnapshotBus.drainHighRateSamples(pointerId)
                                    val fallbackSnap = TouchForceSnapshotBus.getForPointer(pointerId)
                                    val samples = if (rawBatch.isNotEmpty()) {
                                        rawBatch
                                    } else {
                                        listOf(
                                            fallbackSnap ?: TouchForceSnapshot(
                                                pointerId = pointerId,
                                                pressure = change.pressure,
                                                touchMajorPx = 0f,
                                                touchMinorPx = 0f,
                                                size = 0f,
                                                eventTimeMs = nowMs,
                                                xPx = change.position.x,
                                                yPx = change.position.y,
                                                actionMasked = if (isUp) MotionEvent.ACTION_UP else MotionEvent.ACTION_MOVE,
                                            ),
                                        )
                                    }

                                    var trackerFiredThisTick = false
                                    var lastStep: ForceTouchStepResult? = null
                                    var latestSample = samples.last()

                                    for (s in samples) {
                                        latestSample = s
                                        val fused = ForceTouchSignalFusion.computeFusedForce(
                                            pressure = s.pressure,
                                            touchMajorPx = s.touchMajorPx,
                                            touchMinorPx = s.touchMinorPx,
                                            density = density.density,
                                        )
                                        localEmaS = if (!hasLocalEma) {
                                            hasLocalEma = true
                                            fused
                                        } else {
                                            localEmaS * 0.55f + fused * 0.45f
                                        }
                                        tracker.updateCalibration(latestCalibration)
                                        val sampleXPx = if (s.xPx != 0f || s.yPx != 0f) s.xPx else change.position.x
                                        val sampleYPx = if (s.xPx != 0f || s.yPx != 0f) s.yPx else change.position.y
                                        val step = tracker.onSample(
                                            timeMs = s.eventTimeMs,
                                            xPx = sampleXPx,
                                            yPx = sampleYPx,
                                            pressure = s.pressure,
                                            touchMajorPx = s.touchMajorPx,
                                            touchMinorPx = s.touchMinorPx,
                                            density = density.density,
                                        )
                                        lastStep = step
                                        if (step.event == ForceTouchEvent.PRESS_DOWN) {
                                            trackerFiredThisTick = true
                                        }

                                        val relMs = (nowMs - roundStartMsRef[0]).coerceAtLeast(0L)
                                        val inTail = nowMs <= postHitTailUntilMs
                                        val phaseStr = when {
                                            inTail -> "POST_HIT_TAIL"
                                            inTargetNow -> "ON_TARGET"
                                            else -> "GLIDE"
                                        }
                                        // Update peak expansion during the post-hit tail using v3 2D-area+pressure score
                                        if (inTail && lastHitIdx in roundHits.indices) {
                                            val tailScore = maxOf(
                                                step.shortWindowDeltaRatio,
                                                if (postHitBaseS > 0.05f) ((localEmaS - postHitBaseS) / postHitBaseS.coerceAtLeast(0.18f)).coerceAtLeast(0f) else 0f,
                                            )
                                            val prevHit = roundHits[lastHitIdx]
                                            if (tailScore > prevHit.pressExpandPeak) {
                                                roundHits[lastHitIdx] = prevHit.copy(pressExpandPeak = tailScore)
                                            }
                                        }

                                        if (roundFrames.size < 18_000) {
                                            roundFrames.add(
                                                TelemetryFrameRecord(
                                                    relTimeMs = relMs,
                                                    eventTimeMs = s.eventTimeMs,
                                                    actionMasked = s.actionMasked,
                                                    fingerXDp = (if (s.xPx > 0f) s.xPx else change.position.x) / density.density,
                                                    fingerYDp = (if (s.yPx > 0f) s.yPx else change.position.y) / density.density,
                                                    cursorNormX = cursorNormX,
                                                    cursorNormY = cursorNormY,
                                                    activeTargetNumber = activeTgt?.number ?: (curTargets.size + 1),
                                                    inTarget = inTargetNow,
                                                    distToTargetDp = distToTargetDp,
                                                    phase = phaseStr,
                                                    pressure = s.pressure,
                                                    touchMajorPx = s.touchMajorPx,
                                                    touchMinorPx = s.touchMinorPx,
                                                    toolMajorPx = s.toolMajorPx,
                                                    toolMinorPx = s.toolMinorPx,
                                                    orientation = s.orientation,
                                                    size = s.size,
                                                    fusedForce = fused,
                                                    shortWindowDeltaRatio = step.shortWindowDeltaRatio,
                                                    recentTravelDp = step.recentTravelDp,
                                                    trackerEvent = if (step.event == ForceTouchEvent.PRESS_DOWN) 1 else 0,
                                                    trackerState = if (step.state == ForceTouchState.PRESSED) 1 else 0,
                                                ),
                                            )
                                        }
                                    }

                                    livePressureRaw = latestSample.pressure
                                    liveMajorDp = latestSample.touchMajorPx / density.density
                                    liveMinorDp = latestSample.touchMinorPx / density.density
                                    liveTrendRatio = lastStep?.shortWindowDeltaRatio ?: 0f

                                    val inTailCooldown = nowMs <= postHitTailUntilMs
                                    if (pendingRoundFlush && (nowMs > postHitTailUntilMs || isUp)) {
                                        pendingRoundFlush = false
                                        finalizeAndPersistRound()
                                    } else if (activeTgt != null && !inTailCooldown) {
                                        if (!inTargetNow) {
                                            // Pure GLIDE phase outside active target
                                            enteredTargetAtMs = -1L
                                            entryMinS = Float.MAX_VALUE
                                            entryMinPressure = Float.MAX_VALUE
                                            gentleExpandSinceMs = -1L
                                            gentlePressSinceMs = -1L
                                            dwellStillSinceMs = -1L
                                            onTargetPeakExpand = 0f

                                            val trend = lastStep?.shortWindowDeltaRatio ?: 0f
                                            if (trend > maxGlideNoiseThisHop) {
                                                maxGlideNoiseThisHop = trend.coerceAtMost(0.18f)
                                            }
                                            if (trackerFiredThisTick) {
                                                val relMs = (nowMs - roundStartMsRef[0]).coerceAtLeast(0L)
                                                roundFalseTriggers.add(
                                                    TelemetryFalseTriggerRecord(
                                                        relTimeMs = relMs,
                                                        activeTargetNumber = activeTgt.number,
                                                        distToTargetDp = distToTargetDp,
                                                        shortWindowDeltaRatio = trend,
                                                        recentTravelDp = lastStep?.recentTravelDp ?: 0f,
                                                    ),
                                                )
                                                roundFalseTriggersCount = roundFalseTriggers.size
                                                if (latestVerifyMode) {
                                                    falseTriggerFlashUntilMs = nowMs + 650L
                                                    VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.SUBTLE_TICK)
                                                }
                                                // Reset tracker so subsequent hops still test cleanly
                                                tracker.reset()
                                            }
                                        } else {
                                            // ON_TARGET phase: cursor is aimed inside active circle #k
                                            if (enteredTargetAtMs < 0L) {
                                                enteredTargetAtMs = nowMs
                                                entryMinS = localEmaS
                                                entryMinPressure = latestSample.pressure
                                                gentleExpandSinceMs = -1L
                                                gentlePressSinceMs = -1L
                                                dwellStillSinceMs = -1L
                                                onTargetPeakExpand = 0f
                                            } else {
                                                if (localEmaS < entryMinS) entryMinS = localEmaS
                                                if (latestSample.pressure < entryMinPressure) entryMinPressure = latestSample.pressure
                                            }

                                            val timeOnTargetMs = nowMs - enteredTargetAtMs
                                            val localExpand = ((localEmaS - entryMinS) / entryMinS.coerceAtLeast(0.18f)).coerceAtLeast(0f)
                                            val localPressRise = (latestSample.pressure - entryMinPressure).coerceAtLeast(0f)
                                            val curTrend = lastStep?.shortWindowDeltaRatio ?: 0f
                                            onTargetPeakExpand = maxOf(onTargetPeakExpand, localExpand, curTrend)

                                            var confirmSrc: String? = null
                                            if (trackerFiredThisTick) {
                                                confirmSrc = "tracker"
                                            } else if (!latestVerifyMode && timeOnTargetMs >= 35L) {
                                                // Gentle unbiased confirmation in Data Collection mode
                                                val gentleExpOk = localExpand >= 0.08f &&
                                                    (localEmaS - entryMinS) >= 0.024f &&
                                                    speedDpPerSec < 180f
                                                if (gentleExpOk) {
                                                    if (gentleExpandSinceMs < 0L) gentleExpandSinceMs = nowMs
                                                    else if (nowMs - gentleExpandSinceMs >= 20L) confirmSrc = "gentle_expand"
                                                } else {
                                                    gentleExpandSinceMs = -1L
                                                }

                                                val gentlePOk = localPressRise >= 0.22f && speedDpPerSec < 180f
                                                if (confirmSrc == null && gentlePOk) {
                                                    if (gentlePressSinceMs < 0L) gentlePressSinceMs = nowMs
                                                    else if (nowMs - gentlePressSinceMs >= 20L) confirmSrc = "gentle_pressure"
                                                } else if (!gentlePOk) {
                                                    gentlePressSinceMs = -1L
                                                }

                                                if (confirmSrc == null && speedDpPerSec < 40f) {
                                                    if (dwellStillSinceMs < 0L) dwellStillSinceMs = nowMs
                                                    else if (nowMs - dwellStillSinceMs >= 750L) confirmSrc = "dwell"
                                                } else if (speedDpPerSec >= 40f) {
                                                    dwellStillSinceMs = -1L
                                                }

                                                if (confirmSrc == null && isUp && timeOnTargetMs >= 80L) {
                                                    confirmSrc = "lift"
                                                }
                                            }

                                            if (confirmSrc != null) {
                                                VoidKeyHaptics.emit(view, latestHaptic, VoidKeyHaptics.Kind.FORCE_CLICK_DOWN)
                                                val relMs = (nowMs - roundStartMsRef[0]).coerceAtLeast(0L)
                                                roundHits.add(
                                                    TelemetryHitRecord(
                                                        targetNumber = activeTgt.number,
                                                        relTimeMs = relMs,
                                                        confirmSource = confirmSrc,
                                                        glideNoiseExpand = maxGlideNoiseThisHop,
                                                        pressExpandPeak = onTargetPeakExpand.coerceAtLeast(0.08f),
                                                    ),
                                                )
                                                lastHitIdx = roundHits.lastIndex
                                                postHitBaseS = entryMinS.coerceAtMost(localEmaS)
                                                postHitTailUntilMs = nowMs + 280L
                                                maxGlideNoiseThisHop = 0.03f
                                                enteredTargetAtMs = -1L
                                                tracker.reset()

                                                val nextIdx = tgtIdx + 1
                                                activeTargetIdx = nextIdx
                                                if (nextIdx >= curTargets.size) {
                                                    pendingRoundFlush = true
                                                    if (isUp) {
                                                        pendingRoundFlush = false
                                                        finalizeAndPersistRound()
                                                    }
                                                }
                                            }
                                        }
                                    }

                                    if (isUp) {
                                        if (pendingRoundFlush) {
                                            pendingRoundFlush = false
                                            finalizeAndPersistRound()
                                        }
                                        change.consume()
                                        break
                                    }
                                    change.consume()
                                }
                            } finally {
                                TouchForceSnapshotBus.highRateCaptureEnabled = false
                                TouchForceSnapshotBus.clearHighRateSamples()
                                fingerActive = false
                                liveTrendRatio = 0f
                            }
                        }
                    },
                contentAlignment = Alignment.Center,
            ) {
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                    modifier = Modifier.padding(horizontal = 16.dp),
                ) {
                    Text(
                        text = if (fingerActive) {
                            "⊹ 触控板滑动中 · 移到高亮圆圈后自然按压"
                        } else {
                            "触控板操作区：在此单指滑动，按 1 → 5 依次点按上方圆圈"
                        },
                        color = if (fingerActive) primaryColor else onSurface,
                        fontSize = 13.5.sp,
                        fontWeight = FontWeight.SemiBold,
                        textAlign = TextAlign.Center,
                    )
                    Text(
                        text = "短时扩张 ${"+%.0f%%".format(liveTrendRatio.coerceAtLeast(0f) * 100f)} · 椭圆 ${"%.0f".format(liveMajorDp)}×${"%.0f".format(liveMinorDp)}dp · 压感 ${"%.2f".format(livePressureRaw)}",
                        color = onSurfaceVariant,
                        fontSize = 11.5.sp,
                    )
                }
            }

            // Unidirectional Short-Window Expansion Meter (0% ──▶ +35%)
            val effPress = calibration.effectivePressExpandRatio()
            Canvas(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(12.dp)
                    .clip(RoundedCornerShape(6.dp))
                    .background(surfaceVariant),
            ) {
                val maxPct = 0.35f
                val normFill = (liveTrendRatio / maxPct).coerceIn(0f, 1f)
                if (normFill > 0f) {
                    drawRect(
                        color = primaryColor.copy(alpha = 0.78f),
                        size = Size(size.width * normFill, size.height),
                    )
                }
                val pressX = ((effPress / maxPct).coerceIn(0f, 1f)) * size.width
                drawLine(
                    color = Color(0xFFDC2626),
                    start = Offset(pressX, 0f),
                    end = Offset(pressX, size.height),
                    strokeWidth = 2.5.dp.toPx(),
                )
            }

            Text(
                text = buildString {
                    append("已采集 ${savedSummary.rounds} 轮（${savedSummary.hits} 次打点 · ${savedSummary.frames} 帧）")
                    append(" · 阈值 +${(effPress * 100).toInt()}%(红线)")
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
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                OutlinedButton(
                    onClick = {
                        resetRoundBuffers(generateFreshTargets = true)
                        statusMessage = "已重新随机生成 1 → 5 圆圈"
                    },
                ) {
                    Text("重出圆圈")
                }
                OutlinedButton(
                    onClick = {
                        ForceTouchTelemetryStorage.clear(telemetryFile)
                        savedSummary = TelemetrySummary()
                        sessionTrainingRounds.clear()
                        resetRoundBuffers(generateFreshTargets = true)
                        statusMessage = "已清空历史采集样本"
                    },
                ) {
                    Text("清空样本")
                }
                OutlinedButton(
                    onClick = {
                        sessionTrainingRounds.clear()
                        statusMessage = "已恢复默认压感参数"
                        onCalibrationChanged(ForceTouchCalibration.DEFAULT)
                    },
                ) {
                    Text("恢复默认")
                }
            }

            if (statusMessage.isNotBlank()) {
                Text(
                    text = statusMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = primaryColor,
                )
            }
        }
    }
}

@Composable
private fun SettingSwitchRow(
    title: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit,
    subtitle: String? = null,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Column(
            modifier = Modifier
                .weight(1f)
                .padding(end = 12.dp),
            verticalArrangement = Arrangement.spacedBy(2.dp),
        ) {
            Text(title, style = MaterialTheme.typography.bodyMedium)
            if (!subtitle.isNullOrBlank()) {
                Text(
                    text = subtitle,
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
        Switch(checked = checked, onCheckedChange = onCheckedChange)
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun KeyboardThemeSettingsCard(
    themeConfig: KeyboardThemeConfig,
    onThemeConfigChanged: (KeyboardThemeConfig) -> Unit,
) {
    val systemDark = isSystemInDarkTheme()
    val previewPalette = rememberKeyboardPalette(themeConfig, systemDark)
    val effectiveDark = previewPalette.isDark
    var accentHexInput by remember(themeConfig.accentOverrideArgb) {
        mutableStateOf(
            if (themeConfig.accentOverrideArgb != 0) {
                KeyboardThemeResolver.formatHexColor(themeConfig.accentOverrideArgb)
            } else {
                ""
            }
        )
    }
    var customBgHexInput by remember(themeConfig.customBgArgb) {
        mutableStateOf(
            if (themeConfig.customBgArgb != 0) {
                KeyboardThemeResolver.formatHexColor(themeConfig.customBgArgb)
            } else {
                ""
            }
        )
    }
    var customKeyHexInput by remember(themeConfig.customKeyArgb) {
        mutableStateOf(
            if (themeConfig.customKeyArgb != 0) {
                KeyboardThemeResolver.formatHexColor(themeConfig.customKeyArgb)
            } else {
                ""
            }
        )
    }

    Card(modifier = Modifier.fillMaxWidth()) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween,
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        "主题与配色外观",
                        style = MaterialTheme.typography.titleMedium,
                        fontWeight = FontWeight.SemiBold,
                    )
                    Text(
                        "默认跟随系统自动切换明暗，支持主题预设、系统动态色与自定义颜色",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                if (themeConfig != KeyboardThemeConfig.DEFAULT) {
                    TextButton(onClick = { onThemeConfigChanged(KeyboardThemeConfig.DEFAULT) }) {
                        Text("恢复默认")
                    }
                }
            }

            // Live Mini-Keyboard Preview
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = previewPalette.bg,
                border = BorderStroke(1.dp, previewPalette.hintText.copy(alpha = 0.22f)),
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 8.dp, vertical = 9.dp),
                    verticalArrangement = Arrangement.spacedBy(5.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        listOf("q" to "iu", "w" to "ei", "e" to "e", "r" to "uan", "t" to "ue", "y" to "un", "u" to "sh", "i" to "ch").forEach { (k, h) ->
                            Box(
                                modifier = Modifier
                                    .weight(1f)
                                    .height(30.dp)
                                    .clip(RoundedCornerShape(6.dp))
                                    .background(previewPalette.keyBg),
                                contentAlignment = Alignment.Center,
                            ) {
                                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                    Text(k, color = previewPalette.keyText, fontSize = 11.sp, fontWeight = FontWeight.Medium)
                                    Text(h, color = previewPalette.hintText, fontSize = 7.sp)
                                }
                            }
                        }
                    }
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        Box(
                            modifier = Modifier
                                .weight(1.1f)
                                .height(28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(previewPalette.funcKeyBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("?123", color = previewPalette.keyText, fontSize = 10.sp)
                        }
                        Box(
                            modifier = Modifier
                                .weight(0.95f)
                                .height(28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(previewPalette.accentBg.copy(alpha = 0.22f)),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("忘", color = previewPalette.accentBg, fontSize = 10.sp, fontWeight = FontWeight.Bold)
                        }
                        Box(
                            modifier = Modifier
                                .weight(2.8f)
                                .height(28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(previewPalette.keyBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("忘筌 · 实时预览", color = previewPalette.hintText, fontSize = 9.sp)
                        }
                        Box(
                            modifier = Modifier
                                .weight(0.9f)
                                .height(28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(previewPalette.funcKeyBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("⌫", color = previewPalette.keyText, fontSize = 11.sp)
                        }
                        Box(
                            modifier = Modifier
                                .weight(1.3f)
                                .height(28.dp)
                                .clip(RoundedCornerShape(6.dp))
                                .background(previewPalette.accentBg),
                            contentAlignment = Alignment.Center,
                        ) {
                            Text("发送", color = previewPalette.accentText, fontSize = 10.sp, fontWeight = FontWeight.SemiBold)
                        }
                    }
                }
            }

            // 1. Light / Dark Mode selector (default: SYSTEM)
            Text(
                "明暗模式",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                ThemeMode.entries.forEach { mode ->
                    FilterChip(
                        selected = themeConfig.mode == mode,
                        onClick = { onThemeConfigChanged(themeConfig.copy(mode = mode)) },
                        label = {
                            Text(
                                if (mode == ThemeMode.SYSTEM) {
                                    "${mode.label}（当前${if (systemDark) "深色" else "浅色"}）"
                                } else {
                                    mode.label
                                }
                            )
                        },
                    )
                }
            }

            // 2. Theme Presets with live color swatch previews
            Text(
                "主题预设",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                KeyboardThemePreset.entries.forEach { preset ->
                    val selected = themeConfig.preset == preset
                    val swatchBg = Color(if (effectiveDark) preset.previewDarkBg else preset.previewLightBg)
                    val swatchKey = Color(if (effectiveDark) preset.previewDarkKey else preset.previewLightKey)
                    val swatchAccent = Color(if (effectiveDark) preset.previewDarkAccent else preset.previewLightAccent)
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = if (selected) {
                            MaterialTheme.colorScheme.primary.copy(alpha = 0.14f)
                        } else {
                            MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.55f)
                        },
                        border = BorderStroke(
                            width = if (selected) 1.5.dp else 1.dp,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.outline.copy(alpha = 0.25f)
                            },
                        ),
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .clickable { onThemeConfigChanged(themeConfig.copy(preset = preset)) },
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(swatchBg)
                                        .border(0.6.dp, Color.Gray.copy(alpha = 0.5f), CircleShape)
                                )
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(swatchKey)
                                        .border(0.6.dp, Color.Gray.copy(alpha = 0.5f), CircleShape)
                                )
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(swatchAccent)
                                )
                            }
                            Text(
                                text = preset.label,
                                style = MaterialTheme.typography.labelMedium,
                                fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Normal,
                            )
                        }
                    }
                }
            }

            // 3. Accent Color Override Swatches (works on ANY preset!)
            Text(
                "自定义强调色（回车键 / 蜂巢高亮 / 光标指针）",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            ColorSwatchRow(
                swatches = KeyboardThemeConfig.ACCENT_SWATCHES,
                selectedArgb = themeConfig.accentOverrideArgb,
                defaultPreviewColor = previewPalette.accentBg,
                onSelect = { argb ->
                    onThemeConfigChanged(themeConfig.copy(accentOverrideArgb = argb))
                },
            )
            HexColorInputRow(
                label = "强调色 Hex（如 #2F81F7）",
                value = accentHexInput,
                onValueChange = { raw ->
                    accentHexInput = raw
                    val parsed = KeyboardThemeResolver.parseHexColor(raw)
                    if (raw.isBlank()) {
                        if (themeConfig.accentOverrideArgb != 0) {
                            onThemeConfigChanged(themeConfig.copy(accentOverrideArgb = 0))
                        }
                    } else if (parsed != null && parsed != themeConfig.accentOverrideArgb) {
                        onThemeConfigChanged(themeConfig.copy(accentOverrideArgb = parsed))
                    }
                },
            )

            // 4. Custom Background & Keycap Colors (expanded when CUSTOM preset is selected)
            if (themeConfig.preset == KeyboardThemePreset.CUSTOM) {
                HorizontalDivider(modifier = Modifier.padding(vertical = 2.dp))
                Text(
                    "自定义键盘底色（文字对比度自动按 WCAG 适配）",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                ColorSwatchRow(
                    swatches = KeyboardThemeConfig.CUSTOM_BG_SWATCHES,
                    selectedArgb = themeConfig.customBgArgb,
                    defaultPreviewColor = previewPalette.bg,
                    onSelect = { argb ->
                        onThemeConfigChanged(themeConfig.copy(customBgArgb = argb))
                    },
                )
                HexColorInputRow(
                    label = "底色 Hex（如 #0F172A）",
                    value = customBgHexInput,
                    onValueChange = { raw ->
                        customBgHexInput = raw
                        val parsed = KeyboardThemeResolver.parseHexColor(raw)
                        if (raw.isBlank()) {
                            if (themeConfig.customBgArgb != 0) {
                                onThemeConfigChanged(themeConfig.copy(customBgArgb = 0))
                            }
                        } else if (parsed != null && parsed != themeConfig.customBgArgb) {
                            onThemeConfigChanged(themeConfig.copy(customBgArgb = parsed))
                        }
                    },
                )

                Text(
                    "自定义键帽颜色",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                ColorSwatchRow(
                    swatches = KeyboardThemeConfig.CUSTOM_KEY_SWATCHES,
                    selectedArgb = themeConfig.customKeyArgb,
                    defaultPreviewColor = previewPalette.keyBg,
                    onSelect = { argb ->
                        onThemeConfigChanged(themeConfig.copy(customKeyArgb = argb))
                    },
                )
                HexColorInputRow(
                    label = "键帽色 Hex（如 #1E293B）",
                    value = customKeyHexInput,
                    onValueChange = { raw ->
                        customKeyHexInput = raw
                        val parsed = KeyboardThemeResolver.parseHexColor(raw)
                        if (raw.isBlank()) {
                            if (themeConfig.customKeyArgb != 0) {
                                onThemeConfigChanged(themeConfig.copy(customKeyArgb = 0))
                            }
                        } else if (parsed != null && parsed != themeConfig.customKeyArgb) {
                            onThemeConfigChanged(themeConfig.copy(customKeyArgb = parsed))
                        }
                    },
                )
            }
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun ColorSwatchRow(
    swatches: List<Pair<String, Int>>,
    selectedArgb: Int,
    defaultPreviewColor: Color,
    onSelect: (Int) -> Unit,
) {
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        swatches.forEach { (label, argb) ->
            val selected = selectedArgb == argb
            val fill = if (argb == 0) defaultPreviewColor else Color(argb)
            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                modifier = Modifier
                    .clip(RoundedCornerShape(8.dp))
                    .clickable { onSelect(argb) }
                    .padding(horizontal = 3.dp, vertical = 2.dp),
            ) {
                Box(
                    modifier = Modifier
                        .size(28.dp)
                        .clip(CircleShape)
                        .background(fill)
                        .border(
                            width = if (selected) 2.5.dp else 1.dp,
                            color = if (selected) {
                                MaterialTheme.colorScheme.primary
                            } else {
                                MaterialTheme.colorScheme.outline.copy(alpha = 0.45f)
                            },
                            shape = CircleShape,
                        ),
                    contentAlignment = Alignment.Center,
                ) {
                    if (selected) {
                        val checkColor = Color(KeyboardThemeResolver.bestForegroundFor(if (argb == 0) 0xFF2F81F7.toInt() else argb))
                        Text("✓", color = checkColor, fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }
                Text(
                    text = label,
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    fontSize = 10.sp,
                )
            }
        }
    }
}

@Composable
private fun HexColorInputRow(
    label: String,
    value: String,
    onValueChange: (String) -> Unit,
) {
    val parsed = KeyboardThemeResolver.parseHexColor(value)
    val isInvalid = value.isNotBlank() && parsed == null
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        OutlinedTextField(
            value = value,
            onValueChange = { if (it.length <= 7) onValueChange(it) },
            label = { Text(label) },
            singleLine = true,
            isError = isInvalid,
            modifier = Modifier.weight(1f),
        )
        Box(
            modifier = Modifier
                .size(34.dp)
                .clip(RoundedCornerShape(8.dp))
                .background(if (parsed != null) Color(parsed) else MaterialTheme.colorScheme.surfaceVariant)
                .border(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.4f), RoundedCornerShape(8.dp)),
        )
    }
}
