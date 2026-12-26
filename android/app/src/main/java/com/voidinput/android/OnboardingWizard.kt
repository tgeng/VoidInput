package com.voidinput.android

import android.content.Context
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.compose.BackHandler
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.LinearEasing
import androidx.compose.animation.core.RepeatMode
import androidx.compose.animation.core.animateFloat
import androidx.compose.animation.core.infiniteRepeatable
import androidx.compose.animation.core.rememberInfiniteTransition
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.slideInHorizontally
import androidx.compose.animation.slideOutHorizontally
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.ExperimentalFoundationApi
import androidx.compose.foundation.background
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
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusEvent
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

internal enum class OnboardingStep(
    val badge: String,
    val title: String,
    val subtitle: String,
) {
    ZERO_CANDIDATE_BAR(
        badge = "与众不同的输入哲学",
        title = "没有选词框，像英文一样畅快直出",
        subtitle = "传统输入法让你边打边低头翻页找 1/2/3；忘筌取消了顶部候选条，让你一口气写完，端侧 AI 在后台静默纠错。",
    ),
    TAP_AND_HONEYCOMB(
        badge = "点字改字 · 六边形蜂巢",
        title = "点字弹出双字胶囊，一滑蜂巢选字",
        subtitle = "平时零弹窗不打扰；想改哪个字直接点它附近，光标上方立刻浮现左右两字（如 汽 | 真），点中即弹六边形蜂巢原地修改。",
    ),
    VOICE_DICTATION(
        badge = "领先传统输入法的语音体验",
        title = "懂语义的长语音，不再逐字机械转写",
        subtitle = "除了 Gboard 之外，极少有输入法能自然整理凌乱口语。句号键上划即说，中英混说、去口癖、补标点与条理一步到位。",
    ),
    PRIVACY_NO_BACKEND(
        badge = "零自建后端 · 隐私设计",
        title = "只需信任谷歌，不需要信任我们",
        subtitle = "忘筌没有自己的服务器，默认 100% 本机离线运行；即便开启高级 Gemini 语音，也由手机直连 Google 官方接口。",
    ),
    QUICK_SETUP(
        badge = "立即上手",
        title = "启用忘筌，现在就试打第一句",
        subtitle = "两步开启键盘并立刻试打；以后随时可在设置中重新打开本向导。",
    ),
}

/** Check whether VoidInput IME is enabled in Android system keyboard settings. */
internal fun isVoidInputImeEnabled(context: Context): Boolean {
    val imm = context.getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager ?: return false
    return runCatching {
        imm.enabledInputMethodList.any { it.packageName == context.packageName }
    }.getOrDefault(false)
}

/** Check whether VoidInput IME is currently selected as the active default keyboard. */
internal fun isVoidInputImeSelected(context: Context): Boolean {
    return runCatching {
        val current = Settings.Secure.getString(
            context.contentResolver,
            Settings.Secure.DEFAULT_INPUT_METHOD,
        ).orEmpty()
        current.startsWith("${context.packageName}/")
    }.getOrDefault(false)
}

/**
 * Full-screen interactive onboarding wizard shown on first launch and re-openable anytime from
 * Settings. Includes live looping Compose animations demonstrating zero-candidate-bar AI healing,
 * direct tap-to-edit dual-char pill + Honeycomb, rambling voice cleanup, and zero-backend privacy.
 */
@OptIn(ExperimentalLayoutApi::class, ExperimentalFoundationApi::class)
@Composable
internal fun VoidInputOnboardingWizard(
    settings: VoidInputAndroidSettings,
    onSelectInputScheme: (String) -> Unit,
    onEnableIme: () -> Unit,
    onSwitchIme: () -> Unit,
    onOpenAiSettings: () -> Unit,
    onFinish: () -> Unit,
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val scope = rememberCoroutineScope()
    val steps = OnboardingStep.entries
    var stepIndex by rememberSaveable { mutableIntStateOf(0) }
    var imeEnabled by remember { mutableStateOf(isVoidInputImeEnabled(context)) }
    var imeSelected by remember { mutableStateOf(isVoidInputImeSelected(context)) }
    var tryItText by rememberSaveable { mutableStateOf("") }
    val tryItBringIntoView = remember { BringIntoViewRequester() }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            if (event == Lifecycle.Event.ON_RESUME) {
                imeEnabled = isVoidInputImeEnabled(context)
                imeSelected = isVoidInputImeSelected(context)
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose { lifecycleOwner.lifecycle.removeObserver(observer) }
    }

    BackHandler(enabled = true) {
        if (stepIndex > 0) {
            stepIndex--
        } else {
            onFinish()
        }
    }

    val isLastStep = stepIndex == steps.lastIndex

    Surface(
        modifier = Modifier.fillMaxSize(),
        color = MaterialTheme.colorScheme.background,
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .statusBarsPadding()
                .navigationBarsPadding()
                .imePadding(),
        ) {
            // Top bar: progress label + Skip button
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 20.dp, vertical = 10.dp),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(
                    text = "忘筌新手向导 · ${stepIndex + 1} / ${steps.size}",
                    style = MaterialTheme.typography.labelLarge,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    fontWeight = FontWeight.Medium,
                )
                TextButton(
                    onClick = onFinish,
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text(if (isLastStep) "进入设置" else "跳过")
                }
            }

            // Animated step content
            AnimatedContent(
                targetState = stepIndex,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                transitionSpec = {
                    val forward = targetState >= initialState
                    val slideIn = slideInHorizontally(tween(260)) { w -> if (forward) w / 4 else -w / 4 } +
                        fadeIn(tween(220))
                    val slideOut = slideOutHorizontally(tween(220)) { w -> if (forward) -w / 4 else w / 4 } +
                        fadeOut(tween(180))
                    slideIn togetherWith slideOut
                },
                label = "onboarding_step",
            ) { idx ->
                val step = steps[idx]
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .verticalScroll(rememberScrollState())
                        .padding(horizontal = 20.dp, vertical = 4.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    if (step != OnboardingStep.QUICK_SETUP) {
                        // Live looping animated demo card on pages 1-4
                        OnboardingAnimatedDemoCard(step = step)
                    }

                    // Step badge pill
                    Surface(
                        shape = RoundedCornerShape(999.dp),
                        color = MaterialTheme.colorScheme.primaryContainer,
                    ) {
                        Text(
                            text = step.badge,
                            style = MaterialTheme.typography.labelMedium,
                            color = MaterialTheme.colorScheme.onPrimaryContainer,
                            fontWeight = FontWeight.SemiBold,
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 5.dp),
                        )
                    }

                    Text(
                        text = step.title,
                        style = MaterialTheme.typography.headlineSmall,
                        fontWeight = FontWeight.Bold,
                        color = MaterialTheme.colorScheme.onBackground,
                    )
                    Text(
                        text = step.subtitle,
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        lineHeight = 22.sp,
                    )

                    when (step) {
                        OnboardingStep.ZERO_CANDIDATE_BAR -> {
                            OnboardingBulletCard(
                                items = listOf(
                                    "不用等候选词" to "直接连续敲完整句（支持全拼、小鹤等 7 套双拼与英文滑行混输），文字直接上屏，思路不被选词框打断。",
                                    "端侧 AI 静默自愈" to "停顿或打完标点后，本机小模型（Qwen3）在后台按上下文自动修正同音字与误触，无需手动翻页。",
                                    "与传统输入法的区别" to "前 10 分钟可能会不习惯“头顶空空的”——请放心继续打下去，信任整句纠错，很快就会爱上无遮挡输入。",
                                ),
                            )
                        }

                        OnboardingStep.TAP_AND_HONEYCOMB -> {
                            OnboardingBulletCard(
                                items = listOf(
                                    "直接点字改字（推荐主力）" to "点到某个错字附近时，光标正上方会浮现左右两字胶囊（如「汽 | 真」），点中左半或右半即刻展开「六边形蜂巢」选字，不怕点偏改到隔壁字；选定后该字永久锁定，AI 绝不改回。",
                                    "进阶高手技巧 · 空格触控板" to "按住空格键滑动可在全屏无遮挡移动光标；停在字上松手直接弹蜂巢；滑动中稍微加重按压进入框选，可复制、括号包裹或强制中英重译。",
                                    "退格左滑 & 快捷手势" to "退格键向左滑可红框预览整段删除（滑回起点取消）；逗号上划粘贴；按住 Shift / ?123 滑按快速输入大写与符号。",
                                ),
                            )
                        }

                        OnboardingStep.VOICE_DICTATION -> {
                            OnboardingBulletCard(
                                items = listOf(
                                    "句号键上划即说" to "按住句号上划开始说话，松手自动整理上屏（滑到取消区可放弃）；轻划松手进入自由长说模式，支持超长口述自动静音分段。",
                                    "自然口语整理（对标 Gboard）" to "支持中英混说、自动剔除“嗯/那个/然后”等口癖与重复、还原问句与标点、按条理组织内容，显著领先传统输入法的机械逐字听写。",
                                    "在线极速 + 离线兜底" to "在「AI」设置里填入你自己的 Gemini API Key 即可解锁极速多语种直传理解；断网时自动切回本机离线语音 + 端侧 Qwen 整理。",
                                ),
                            )
                            OutlinedButton(
                                onClick = onOpenAiSettings,
                                modifier = Modifier.fillMaxWidth(),
                            ) {
                                Text("去「AI」页配置端侧模型或 Gemini 语音 →")
                            }
                        }

                        OnboardingStep.PRIVACY_NO_BACKEND -> {
                            OnboardingBulletCard(
                                items = listOf(
                                    "零自建后端服务器" to "忘筌没有自己的云端服务器，不收集、不上报、不分析你的任何按键、剪贴板或输入内容。",
                                    "默认 100% 本机离线" to "词库、个人自学习习惯以及端侧 Qwen3 纠错模型全部运行在手机本地，断网也能完整使用。",
                                    "只需信任谷歌，无需信任我们" to "开启可选的 Gemini 语音时，请求会用你自己的 API Key 由手机直接发往 Google 官方接口，不经过任何第三方中转；API Key 经 Android Keystore 硬件加密且禁用云端备份。",
                                ),
                            )
                        }

                        OnboardingStep.QUICK_SETUP -> {
                            // Put the Try-It input field HIGH on the screen + imePadding + BringIntoView
                            // so raising the keyboard NEVER covers what the user is typing!
                            OutlinedTextField(
                                value = tryItText,
                                onValueChange = { tryItText = it },
                                label = { Text("立刻试打第一句（点击错字看双字胶囊 · 句号上划试语音）") },
                                placeholder = { Text("点此调起忘筌：直接打整句，或点字试蜂巢改字") },
                                minLines = 2,
                                maxLines = 4,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .bringIntoViewRequester(tryItBringIntoView)
                                    .onFocusEvent { state ->
                                        if (state.isFocused) {
                                            scope.launch {
                                                delay(180L)
                                                tryItBringIntoView.bringIntoView()
                                            }
                                        }
                                    },
                            )

                            Card(
                                modifier = Modifier.fillMaxWidth(),
                                colors = CardDefaults.cardColors(
                                    containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
                                ),
                            ) {
                                Column(
                                    modifier = Modifier.padding(14.dp),
                                    verticalArrangement = Arrangement.spacedBy(10.dp),
                                ) {
                                    Text(
                                        text = "第一步：启用并切换到忘筌",
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold,
                                    )
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.spacedBy(10.dp),
                                    ) {
                                        if (imeEnabled) {
                                            FilledTonalButton(
                                                onClick = onEnableIme,
                                                modifier = Modifier.weight(1f),
                                            ) {
                                                Text("✓ 1. 已启用")
                                            }
                                        } else {
                                            Button(
                                                onClick = onEnableIme,
                                                modifier = Modifier.weight(1f),
                                            ) {
                                                Text("1. 启用忘筌")
                                            }
                                        }
                                        if (imeSelected) {
                                            FilledTonalButton(
                                                onClick = onSwitchIme,
                                                modifier = Modifier.weight(1f),
                                            ) {
                                                Text("✓ 2. 已切换")
                                            }
                                        } else {
                                            OutlinedButton(
                                                onClick = onSwitchIme,
                                                modifier = Modifier.weight(1f),
                                            ) {
                                                Text("2. 切换输入法")
                                            }
                                        }
                                    }

                                    Text(
                                        text = "第二步：选择习惯的拼音方案",
                                        style = MaterialTheme.typography.titleSmall,
                                        fontWeight = FontWeight.SemiBold,
                                        modifier = Modifier.padding(top = 2.dp),
                                    )
                                    FlowRow(
                                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                                        verticalArrangement = Arrangement.spacedBy(4.dp),
                                    ) {
                                        ShuangpinSchemeOption.entries.forEach { scheme ->
                                            FilterChip(
                                                selected = settings.inputScheme == scheme.id,
                                                onClick = { onSelectInputScheme(scheme.id) },
                                                label = { Text(scheme.displayName) },
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }

                    Spacer(modifier = Modifier.height(8.dp))
                }
            }

            // Bottom navigation bar: indicator dots + Back / Next / Finish buttons
            Surface(
                tonalElevation = 2.dp,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 20.dp, vertical = 12.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.Center,
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        steps.indices.forEach { i ->
                            val active = i == stepIndex
                            Box(
                                modifier = Modifier
                                    .padding(horizontal = 4.dp)
                                    .height(7.dp)
                                    .width(if (active) 24.dp else 7.dp)
                                    .clip(CircleShape)
                                    .background(
                                        if (active) {
                                            MaterialTheme.colorScheme.primary
                                        } else {
                                            MaterialTheme.colorScheme.outlineVariant
                                        },
                                    ),
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(12.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        if (stepIndex > 0) {
                            OutlinedButton(
                                onClick = { stepIndex-- },
                                modifier = Modifier.weight(1f),
                            ) {
                                Text("上一步")
                            }
                        }
                        Button(
                            onClick = {
                                if (isLastStep) {
                                    onFinish()
                                } else {
                                    stepIndex++
                                }
                            },
                            modifier = Modifier.weight(if (stepIndex > 0) 1.6f else 1f),
                        ) {
                            Text(if (isLastStep) "开始使用忘筌" else "下一步")
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun OnboardingBulletCard(
    items: List<Pair<String, String>>,
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
        ),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)),
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(11.dp),
        ) {
            items.forEach { (heading, body) ->
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp),
                    verticalAlignment = Alignment.Top,
                ) {
                    Box(
                        modifier = Modifier
                            .padding(top = 6.dp)
                            .size(8.dp)
                            .clip(CircleShape)
                            .background(MaterialTheme.colorScheme.primary),
                    )
                    Column(verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        Text(
                            text = heading,
                            style = MaterialTheme.typography.titleSmall,
                            fontWeight = FontWeight.SemiBold,
                            color = MaterialTheme.colorScheme.onSurface,
                        )
                        Text(
                            text = body,
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            lineHeight = 19.sp,
                        )
                    }
                }
            }
        }
    }
}

/**
 * 60fps looping Canvas animation demonstrating each VoidInput pillar visually:
 * 1. Direct zero-candidate-bar typing + silent AI self-healing (`我先在` -> `我现在`)
 * 2. Direct tap on wrong char -> straddling `[ 汽 | 真 ]` pill -> Honeycomb bloom -> `今天天气真好`
 * 3. Swipe up from `.` key -> live voice waveform -> rambling cleanup (`嗯那个...` -> `明天三点开会吧？`)
 * 4. Local offline shield + direct encrypted packets to Google, bypassing crossed-out backend
 */
@Composable
private fun OnboardingAnimatedDemoCard(step: OnboardingStep) {
    val primary = MaterialTheme.colorScheme.primary
    val secondary = MaterialTheme.colorScheme.tertiary
    val surfaceColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.52f)
    val cardBg = MaterialTheme.colorScheme.surface
    val onSurface = MaterialTheme.colorScheme.onSurface
    val onVariant = MaterialTheme.colorScheme.onSurfaceVariant
    val emerald = Color(0xFF10B981)
    val coral = Color(0xFFEF4444)

    val transition = rememberInfiniteTransition(label = "onboarding_demo_${step.name}")
    val progress by transition.animateFloat(
        initialValue = 0f,
        targetValue = 1f,
        animationSpec = infiniteRepeatable(
            animation = tween(durationMillis = 5600, easing = LinearEasing),
            repeatMode = RepeatMode.Restart,
        ),
        label = "demo_t",
    )

    Card(
        modifier = Modifier
            .fillMaxWidth()
            .height(176.dp),
        shape = RoundedCornerShape(20.dp),
        colors = CardDefaults.cardColors(containerColor = surfaceColor),
        border = BorderStroke(1.dp, primary.copy(alpha = 0.24f)),
    ) {
        Canvas(
            modifier = Modifier
                .fillMaxSize()
                .padding(14.dp),
        ) {
            val w = size.width
            val h = size.height
            val cx = w * 0.5f
            val cy = h * 0.5f
            val dp1 = 1.dp.toPx()

            fun drawCenteredText(
                text: String,
                x: Float,
                y: Float,
                sizeSp: Float,
                color: Color,
                bold: Boolean = false,
                align: android.graphics.Paint.Align = android.graphics.Paint.Align.CENTER,
            ) {
                val paint = android.graphics.Paint().apply {
                    isAntiAlias = true
                    textSize = sizeSp * density
                    this.color = color.toArgb()
                    textAlign = align
                    isFakeBoldText = bold
                }
                val fm = paint.fontMetrics
                val baseline = y - (fm.ascent + fm.descent) * 0.5f
                drawContext.canvas.nativeCanvas.drawText(text, x, baseline, paint)
            }

            when (step) {
                OnboardingStep.ZERO_CANDIDATE_BAR -> {
                    // Phase 0..0.46: typing `wo xian zai` directly into editor as `我先在` (NO candidate bar!)
                    // Phase 0.46..0.64: subtle AI shimmer sweep across `先在`
                    // Phase 0.64..0.94: healed to `我现在` with emerald confirmation badge
                    val editorLeft = w * 0.06f
                    val editorW = w * 0.88f
                    val editorTop = h * 0.08f
                    val editorH = h * 0.48f
                    drawRoundRect(
                        color = cardBg.copy(alpha = 0.92f),
                        topLeft = Offset(editorLeft, editorTop),
                        size = Size(editorW, editorH),
                        cornerRadius = CornerRadius(14 * dp1),
                    )
                    drawRoundRect(
                        color = if (progress in 0.64f..0.94f) emerald.copy(alpha = 0.7f) else primary.copy(alpha = 0.42f),
                        topLeft = Offset(editorLeft, editorTop),
                        size = Size(editorW, editorH),
                        cornerRadius = CornerRadius(14 * dp1),
                        style = Stroke(width = 1.5f * dp1),
                    )

                    val displayText = when {
                        progress < 0.14f -> "我"
                        progress < 0.28f -> "我先"
                        progress < 0.64f -> "我先在出发"
                        else -> "我现在出发"
                    }
                    val textX = editorLeft + 18 * dp1
                    val textY = editorTop + editorH * 0.52f
                    val isHealed = progress >= 0.64f
                    drawCenteredText(
                        text = displayText,
                        x = textX,
                        y = textY,
                        sizeSp = 19f,
                        color = onSurface,
                        bold = true,
                        align = android.graphics.Paint.Align.LEFT,
                    )

                    // Highlight box around `先在` / `现在` during AI sweep & healed moment
                    if (progress in 0.44f..0.92f) {
                        val charW = 19f * density
                        val hlLeft = textX + charW * 0.96f
                        val hlW = charW * 2.08f
                        val hlColor = if (isHealed) emerald else primary
                        val alpha = if (isHealed) 0.20f else 0.14f + 0.14f * sin((progress - 0.44f) / 0.20f * PI).toFloat()
                        drawRoundRect(
                            color = hlColor.copy(alpha = alpha.coerceIn(0f, 0.35f)),
                            topLeft = Offset(hlLeft, textY - 14 * dp1),
                            size = Size(hlW, 28 * dp1),
                            cornerRadius = CornerRadius(6 * dp1),
                        )
                    }

                    // Blinking caret at end of text
                    val charCount = displayText.length
                    val caretX = textX + charCount * 19.2f * density + 3 * dp1
                    val blink = ((progress * 14f).toInt() % 2) == 0
                    if (blink) {
                        drawLine(
                            color = primary,
                            start = Offset(caretX, textY - 12 * dp1),
                            end = Offset(caretX, textY + 12 * dp1),
                            strokeWidth = 2.2f * dp1,
                            cap = StrokeCap.Round,
                        )
                    }

                    // Status pill inside editor right side
                    val badgeText = when {
                        progress < 0.46f -> "无选词框 · 直接上屏"
                        progress < 0.64f -> "✦ 端侧 AI 自愈中…"
                        else -> "✓ 已自动修正为「现在」"
                    }
                    val badgeColor = when {
                        progress < 0.46f -> onVariant
                        progress < 0.64f -> primary
                        else -> emerald
                    }
                    drawCenteredText(
                        text = badgeText,
                        x = editorLeft + editorW - 12 * dp1,
                        y = editorTop + editorH - 12 * dp1,
                        sizeSp = 10.5f,
                        color = badgeColor,
                        bold = isHealed,
                        align = android.graphics.Paint.Align.RIGHT,
                    )

                    // Bottom mini keyboard key press ripple showing uninterrupted typing
                    val keys = listOf("w", "o", "x", "i", "a", "n", "z", "a", "i")
                    val activeKey = if (progress < 0.46f) ((progress / 0.46f) * keys.size).toInt().coerceIn(0, keys.lastIndex) else -1
                    val keyW = (editorW - 8 * 4 * dp1) / keys.size
                    val keyTop = h * 0.67f
                    val keyH = 30 * dp1
                    keys.forEachIndexed { i, k ->
                        val kx = editorLeft + i * (keyW + 4 * dp1)
                        val lit = i == activeKey
                        drawRoundRect(
                            color = if (lit) primary else cardBg.copy(alpha = 0.8f),
                            topLeft = Offset(kx, keyTop),
                            size = Size(keyW, keyH),
                            cornerRadius = CornerRadius(7 * dp1),
                        )
                        drawCenteredText(
                            text = k,
                            x = kx + keyW * 0.5f,
                            y = keyTop + keyH * 0.5f,
                            sizeSp = 12f,
                            color = if (lit) Color.White else onVariant,
                            bold = lit,
                        )
                    }
                }

                OnboardingStep.TAP_AND_HONEYCOMB -> {
                    // Phase 0..0.22: shows `今天天汽真好`, finger ripple taps near `汽`
                    // Phase 0.22..0.44: caret at `汽|真` + split dual-char pill `[ ⬡ 汽 | 真 ⬡ ]` pops up!
                    // Phase 0.44..0.78: taps `汽` on left half -> 7-cell Honeycomb blooms, highlights `气`!
                    // Phase 0.78..1.00: text healed to `今天天气真好` with lock badge!
                    val lineY = h * 0.30f
                    val chars = if (progress < 0.78f) listOf("今", "天", "天", "汽", "真", "好") else listOf("今", "天", "天", "气", "真", "好")
                    val charStep = 26 * dp1
                    val startX = cx - (chars.size - 1) * charStep * 0.5f
                    val wrongIdx = 3 // `汽`
                    val caretX = startX + wrongIdx * charStep + charStep * 0.5f // between `汽` and `真`

                    // Mini text bar
                    drawRoundRect(
                        color = cardBg.copy(alpha = 0.9f),
                        topLeft = Offset(w * 0.08f, lineY - 22 * dp1),
                        size = Size(w * 0.84f, 44 * dp1),
                        cornerRadius = CornerRadius(12 * dp1),
                    )
                    chars.forEachIndexed { i, ch ->
                        val x = startX + i * charStep
                        val col = when {
                            i == wrongIdx && progress >= 0.78f -> emerald
                            i == wrongIdx && progress < 0.78f -> coral
                            else -> onSurface
                        }
                        drawCenteredText(ch, x, lineY, 18f, col, bold = i == wrongIdx)
                    }

                    // Caret appears after first tap
                    if (progress in 0.14f..0.78f) {
                        drawLine(
                            color = primary,
                            start = Offset(caretX, lineY - 12 * dp1),
                            end = Offset(caretX, lineY + 12 * dp1),
                            strokeWidth = 2.2f * dp1,
                            cap = StrokeCap.Round,
                        )
                    }

                    // Tap 1 ripple on right half of `汽`
                    if (progress in 0.05f..0.20f) {
                        val rt = (progress - 0.05f) / 0.15f
                        val tapX = startX + wrongIdx * charStep + 5 * dp1
                        drawCircle(
                            color = primary.copy(alpha = (1f - rt) * 0.55f),
                            radius = (6 + 16 * rt) * dp1,
                            center = Offset(tapX, lineY),
                            style = Stroke(width = 2 * dp1),
                        )
                    }

                    // Split dual-char pill `[ ⬡ 汽 | 真 ⬡ ]` floating cleanly above/below caret
                    if (progress in 0.18f..0.48f) {
                        val pillW = 104 * dp1
                        val pillH = 28 * dp1
                        val pillLeft = caretX - pillW * 0.5f
                        val pillTop = lineY + 28 * dp1
                        drawRoundRect(
                            color = cardBg,
                            topLeft = Offset(pillLeft, pillTop),
                            size = Size(pillW, pillH),
                            cornerRadius = CornerRadius(14 * dp1),
                        )
                        // Highlight left half (`汽`) when finger taps it at 0.34..0.48
                        if (progress >= 0.34f) {
                            drawRoundRect(
                                color = primary.copy(alpha = 0.22f),
                                topLeft = Offset(pillLeft + 2 * dp1, pillTop + 2 * dp1),
                                size = Size(pillW * 0.5f - 3 * dp1, pillH - 4 * dp1),
                                cornerRadius = CornerRadius(12 * dp1),
                            )
                        }
                        drawRoundRect(
                            color = primary.copy(alpha = 0.7f),
                            topLeft = Offset(pillLeft, pillTop),
                            size = Size(pillW, pillH),
                            cornerRadius = CornerRadius(14 * dp1),
                            style = Stroke(width = 1.3f * dp1),
                        )
                        drawLine(
                            color = primary.copy(alpha = 0.45f),
                            start = Offset(caretX, pillTop + 6 * dp1),
                            end = Offset(caretX, pillTop + pillH - 6 * dp1),
                            strokeWidth = 1.2f * dp1,
                        )
                        drawCenteredText("⬡ 汽", pillLeft + pillW * 0.25f, pillTop + pillH * 0.5f, 12f, onSurface, bold = true)
                        drawCenteredText("真 ⬡", pillLeft + pillW * 0.75f, pillTop + pillH * 0.5f, 12f, onVariant)
                        drawCenteredText("点「汽」直接改左字，不怕点偏", cx, pillTop + pillH + 16 * dp1, 10.5f, primary)
                    }

                    // Honeycomb shown immediately at full size (0.46..0.78) with flat-top interlocking cells
                    if (progress in 0.46f..0.78f) {
                        val hcX = cx
                        val hcY = h * 0.74f
                        val r = 14.5f * dp1
                        val dist = r * 1.7320508f
                        val ringChars = listOf("气", "器", "企", "弃", "起", "契")

                        fun drawHexCell(center: Offset, label: String, selected: Boolean) {
                            val p = Path()
                            for (k in 0 until 6) {
                                val ang = (60.0 * k) * PI / 180.0
                                val px = center.x + (r * 0.96f * cos(ang)).toFloat()
                                val py = center.y + (r * 0.96f * sin(ang)).toFloat()
                                if (k == 0) p.moveTo(px, py) else p.lineTo(px, py)
                            }
                            p.close()
                            drawPath(p, color = if (selected) primary else cardBg)
                            drawPath(
                                p,
                                color = if (selected) primary else primary.copy(alpha = 0.45f),
                                style = Stroke(width = 1.4f * dp1, join = StrokeJoin.Round),
                            )
                            drawCenteredText(label, center.x, center.y, 11.5f, if (selected) Color.White else onSurface, bold = selected)
                        }

                        drawHexCell(Offset(hcX, hcY), "汽", selected = false)
                        ringChars.forEachIndexed { idx, ch ->
                            val ang = (60.0 * idx - 90.0) * PI / 180.0
                            val nx = hcX + (dist * cos(ang)).toFloat()
                            val ny = hcY + (dist * sin(ang)).toFloat()
                            val isPick = idx == 0 && progress >= 0.62f
                            drawHexCell(Offset(nx, ny), ch, selected = isPick)
                        }
                    }

                    if (progress >= 0.78f) {
                        drawCenteredText("✓ 已替换为「气」并永久锁定", cx, h * 0.72f, 12.5f, emerald, bold = true)
                    }
                }

                OnboardingStep.VOICE_DICTATION -> {
                    // Phase 0..0.46: `.` key swipe up + bouncing waveform + messy speech
                    // Phase 0.46..0.64: AI cleanup sweep
                    // Phase 0.64..1.00: crisp structured result `明天三点开会吧？`
                    val isCleaned = progress >= 0.62f
                    val waveY = h * 0.34f
                    val bars = 15
                    val barGap = 11 * dp1
                    val startX = cx - (bars - 1) * barGap * 0.5f
                    for (i in 0 until bars) {
                        val distFromCenter = kotlin.math.abs(i - bars / 2) / (bars / 2f)
                        val env = (1f - distFromCenter * 0.72f).coerceAtLeast(0.2f)
                        val phase = progress * 24f + i * 0.65f
                        val amp = if (isCleaned) 4 * dp1 else (6f + 22f * env * (0.5f + 0.5f * sin(phase))) * dp1
                        val bx = startX + i * barGap
                        val col = if (isCleaned) emerald.copy(alpha = 0.5f) else if (i % 2 == 0) primary else secondary
                        drawLine(
                            color = col,
                            start = Offset(bx, waveY - amp),
                            end = Offset(bx, waveY + amp),
                            strokeWidth = 4.2f * dp1,
                            cap = StrokeCap.Round,
                        )
                    }

                    // Transcript card transforming from messy spoken rambling to crisp punctuated text
                    val boxTop = h * 0.58f
                    val boxH = h * 0.36f
                    val boxLeft = w * 0.05f
                    val boxW = w * 0.90f
                    drawRoundRect(
                        color = cardBg.copy(alpha = 0.94f),
                        topLeft = Offset(boxLeft, boxTop),
                        size = Size(boxW, boxH),
                        cornerRadius = CornerRadius(12 * dp1),
                    )
                    drawRoundRect(
                        color = if (isCleaned) emerald.copy(alpha = 0.75f) else primary.copy(alpha = 0.4f),
                        topLeft = Offset(boxLeft, boxTop),
                        size = Size(boxW, boxH),
                        cornerRadius = CornerRadius(12 * dp1),
                        style = Stroke(width = 1.4f * dp1),
                    )
                    if (!isCleaned) {
                        drawCenteredText(
                            "“嗯…那个明天三点我们开个会吧对吗”",
                            cx,
                            boxTop + boxH * 0.38f,
                            12.5f,
                            onVariant,
                        )
                        drawCenteredText(
                            "句号上划说话中 · 自动去除口癖与重复…",
                            cx,
                            boxTop + boxH * 0.74f,
                            10.5f,
                            primary,
                        )
                    } else {
                        drawCenteredText(
                            "「明天三点我们开个会吧？」",
                            cx,
                            boxTop + boxH * 0.38f,
                            14.5f,
                            onSurface,
                            bold = true,
                        )
                        drawCenteredText(
                            "✓ 已去口癖 · 保留原意 · 自动还原问号",
                            cx,
                            boxTop + boxH * 0.75f,
                            10.5f,
                            emerald,
                            bold = true,
                        )
                    }
                }

                OnboardingStep.PRIVACY_NO_BACKEND -> {
                    val leftX = w * 0.21f
                    val rightX = w * 0.79f
                    val nodeY = h * 0.38f

                    // Orbiting local-processing halo around Phone Shield
                    val pulseR = (26f + 5f * sin(progress * 4f * PI).toFloat()) * dp1
                    drawCircle(color = emerald.copy(alpha = 0.14f), radius = pulseR, center = Offset(leftX, nodeY))
                    val shield = Path().apply {
                        moveTo(leftX, nodeY - 22 * dp1)
                        lineTo(leftX + 18 * dp1, nodeY - 14 * dp1)
                        lineTo(leftX + 16 * dp1, nodeY + 6 * dp1)
                        quadraticTo(leftX, nodeY + 23 * dp1, leftX, nodeY + 24 * dp1)
                        quadraticTo(leftX, nodeY + 23 * dp1, leftX - 16 * dp1, nodeY + 6 * dp1)
                        lineTo(leftX - 18 * dp1, nodeY - 14 * dp1)
                        close()
                    }
                    drawPath(shield, color = emerald.copy(alpha = 0.22f))
                    drawPath(shield, color = emerald, style = Stroke(width = 2 * dp1, join = StrokeJoin.Round))
                    drawCenteredText("✓", leftX, nodeY + 1 * dp1, 14f, emerald, bold = true)
                    drawCenteredText("本机离线引擎", leftX, nodeY + 38 * dp1, 10.5f, emerald, bold = true)

                    // Right: Google Official API node
                    drawCircle(color = primary.copy(alpha = 0.16f), radius = 22 * dp1, center = Offset(rightX, nodeY))
                    drawCircle(color = primary, radius = 22 * dp1, center = Offset(rightX, nodeY), style = Stroke(width = 2 * dp1))
                    drawCenteredText("G", rightX, nodeY, 16f, primary, bold = true)
                    drawCenteredText("Google 官方 API", rightX, nodeY + 38 * dp1, 10.5f, primary, bold = true)

                    // Direct top encrypted bridge arc + 3 animated packets flying Phone -> Google
                    val arc = Path().apply {
                        moveTo(leftX + 24 * dp1, nodeY - 6 * dp1)
                        quadraticTo(cx, nodeY - 36 * dp1, rightX - 24 * dp1, nodeY - 6 * dp1)
                    }
                    drawPath(arc, color = primary.copy(alpha = 0.35f), style = Stroke(width = 2 * dp1, cap = StrokeCap.Round))
                    for (k in 0 until 3) {
                        val u = (progress * 1.5f + k / 3f) % 1f
                        val oneMinus = 1f - u
                        val p0x = leftX + 24 * dp1
                        val p0y = nodeY - 6 * dp1
                        val p1x = cx
                        val p1y = nodeY - 36 * dp1
                        val p2x = rightX - 24 * dp1
                        val p2y = nodeY - 6 * dp1
                        val px = oneMinus * oneMinus * p0x + 2 * oneMinus * u * p1x + u * u * p2x
                        val py = oneMinus * oneMinus * p0y + 2 * oneMinus * u * p1y + u * u * p2y
                        drawCircle(color = primary, radius = 4.2f * dp1, center = Offset(px, py))
                    }
                    drawCenteredText("可选直连 · 零中转", cx, nodeY - 26 * dp1, 10f, primary, bold = true)

                    // Bottom center: Crossed-out "忘筌自建服务器 (无)"
                    val srvY = h * 0.80f
                    drawRoundRect(
                        color = coral.copy(alpha = 0.10f),
                        topLeft = Offset(cx - 58 * dp1, srvY - 13 * dp1),
                        size = Size(116 * dp1, 26 * dp1),
                        cornerRadius = CornerRadius(8 * dp1),
                    )
                    drawCenteredText("忘筌后端服务器", cx, srvY, 10.5f, onVariant.copy(alpha = 0.65f))
                    drawLine(
                        color = coral.copy(alpha = 0.85f),
                        start = Offset(cx - 48 * dp1, srvY + 6 * dp1),
                        end = Offset(cx + 48 * dp1, srvY - 6 * dp1),
                        strokeWidth = 2f * dp1,
                        cap = StrokeCap.Round,
                    )
                }

                OnboardingStep.QUICK_SETUP -> Unit
            }
        }
    }
}
