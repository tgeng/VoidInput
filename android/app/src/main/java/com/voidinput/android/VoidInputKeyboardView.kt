package com.voidinput.android

import android.content.res.Configuration
import android.view.HapticFeedbackConstants
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch

private val XIAOHE_HINTS = mapOf(
    "q" to "iu", "w" to "ei", "e" to "e", "r" to "uan", "t" to "ue",
    "y" to "un", "u" to "sh", "i" to "ch", "o" to "uo", "p" to "ie",
    "a" to "a", "s" to "ong", "d" to "ai", "f" to "en", "g" to "eng",
    "h" to "ang", "j" to "an", "k" to "ing", "l" to "iang",
    "z" to "ou", "x" to "ia/ua", "c" to "ao", "v" to "zh/ui", "b" to "in",
    "n" to "iao", "m" to "ian",
)

private val ALPHA_ROW_1 = listOf("q", "w", "e", "r", "t", "y", "u", "i", "o", "p")
private val ALPHA_ROW_2 = listOf("a", "s", "d", "f", "g", "h", "j", "k", "l")
private val ALPHA_ROW_3 = listOf("z", "x", "c", "v", "b", "n", "m")

private val SYMBOL_ROW_1 = listOf("1", "2", "3", "4", "5", "6", "7", "8", "9", "0")
private val SYMBOL_ROW_2 = listOf("，", "。", "？", "！", "；", "：", "、", "(", ")")
private val SYMBOL_ROW_3 = listOf("@", "#", "-", "_", "/", "\"", "'", ".")

interface KeyboardCallbacks {
    fun onLetter(ch: String)
    fun onSymbol(ch: String)
    fun onSpace()
    fun onBackspace()
    fun onEnter()
    fun onShiftTap()
    fun onToggleMode()
    fun onToggleLayer()
    fun onOpenReselect()
    fun onSelectCandidate(index: Int)
    fun onCloseReselect()
    fun onMoveCursor(delta: Int)
    fun onOpenSettings()
}

private data class KeyboardPalette(
    val bg: Color,
    val keyBg: Color,
    val funcKeyBg: Color,
    val accentBg: Color,
    val accentText: Color,
    val keyText: Color,
    val hintText: Color,
    val barBg: Color,
    val chipBg: Color,
)

@Composable
private fun rememberKeyboardPalette(): KeyboardPalette {
    val dark = isSystemInDarkTheme()
    return remember(dark) {
        if (dark) {
            KeyboardPalette(
                bg = Color(0xFF14161A),
                keyBg = Color(0xFF282C34),
                funcKeyBg = Color(0xFF1F232A),
                accentBg = Color(0xFF2F81F7),
                accentText = Color.White,
                keyText = Color(0xFFF0F3F7),
                hintText = Color(0xFF8B949E),
                barBg = Color(0xFF181B20),
                chipBg = Color(0xFF252A33),
            )
        } else {
            KeyboardPalette(
                bg = Color(0xFFE8ECF2),
                keyBg = Color(0xFFFFFFFF),
                funcKeyBg = Color(0xFFD5DCE6),
                accentBg = Color(0xFF1A73E8),
                accentText = Color.White,
                keyText = Color(0xFF1F2328),
                hintText = Color(0xFF6B7280),
                barBg = Color(0xFFF1F4F9),
                chipBg = Color(0xFFE0E6EF),
            )
        }
    }
}

@Composable
fun VoidInputKeyboardView(
    state: KeyboardUiState,
    hapticEnabled: Boolean,
    callbacks: KeyboardCallbacks,
) {
    val palette = rememberKeyboardPalette()
    val config = LocalConfiguration.current
    val view = LocalView.current

    val isSplit = when (state.splitMode) {
        SplitKeyboardMode.ALWAYS -> true
        SplitKeyboardMode.OFF -> false
        SplitKeyboardMode.AUTO ->
            config.screenWidthDp >= 600 ||
                config.orientation == Configuration.ORIENTATION_LANDSCAPE
    }
    val keyHeight = if (isSplit) 48.dp else 50.dp
    val centerGap = if (isSplit) 56.dp else 0.dp

    fun tapHaptic() {
        if (hapticEnabled) {
            view.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_TAP)
        }
    }

    MaterialTheme {
        Surface(
            color = palette.bg,
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 4.dp, vertical = 4.dp),
                verticalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                // Zero-clutter whisper bar (expands into Slot-Machine candidate reel ONLY when opened!)
                WhisperOrReselectBar(
                    state = state,
                    palette = palette,
                    onTapHaptic = ::tapHaptic,
                    callbacks = callbacks,
                )

                if (state.layer == KeyboardLayer.ALPHA) {
                    // Row 1: Q W E R T | Y U I O P
                    SplitableKeyRow(
                        leftKeys = ALPHA_ROW_1.subList(0, 5),
                        rightKeys = ALPHA_ROW_1.subList(5, 10),
                        isSplit = isSplit,
                        centerGap = centerGap,
                        keyHeight = keyHeight,
                        palette = palette,
                        shiftActive = state.shiftOnce,
                        showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE,
                        onKeyPress = { raw ->
                            tapHaptic()
                            val out = if (state.shiftOnce) raw.uppercase() else raw
                            callbacks.onLetter(out)
                        },
                    )

                    // Row 2: A S D F G | H J K L
                    SplitableKeyRow(
                        leftKeys = ALPHA_ROW_2.subList(0, 5),
                        rightKeys = ALPHA_ROW_2.subList(5, 9),
                        isSplit = isSplit,
                        centerGap = centerGap,
                        keyHeight = keyHeight,
                        palette = palette,
                        shiftActive = state.shiftOnce,
                        showHints = state.showXiaoheHints && state.mode == ActivationMode.ACTIVE,
                        sideInset = if (isSplit) 0.dp else 12.dp,
                        onKeyPress = { raw ->
                            tapHaptic()
                            val out = if (state.shiftOnce) raw.uppercase() else raw
                            callbacks.onLetter(out)
                        },
                    )

                    // Row 3: Shift + Z X C V | B N M + Backspace
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        FuncKey(
                            label = if (state.shiftOnce) "⇧" else "↑",
                            bg = if (state.shiftOnce) palette.accentBg else palette.funcKeyBg,
                            fg = if (state.shiftOnce) palette.accentText else palette.keyText,
                            height = keyHeight,
                            modifier = Modifier.weight(1.45f),
                            onClick = {
                                tapHaptic()
                                callbacks.onShiftTap()
                            },
                        )

                        ALPHA_ROW_3.subList(0, 4).forEach { raw ->
                            LetterKey(
                                letter = if (state.shiftOnce) raw.uppercase() else raw,
                                hint = if (state.showXiaoheHints && state.mode == ActivationMode.ACTIVE) {
                                    XIAOHE_HINTS[raw]
                                } else {
                                    null
                                },
                                height = keyHeight,
                                palette = palette,
                                modifier = Modifier.weight(1f),
                                onClick = {
                                    tapHaptic()
                                    val out = if (state.shiftOnce) raw.uppercase() else raw
                                    callbacks.onLetter(out)
                                },
                            )
                        }

                        if (isSplit) {
                            Spacer(modifier = Modifier.width(centerGap))
                        }

                        ALPHA_ROW_3.subList(4, 7).forEach { raw ->
                            LetterKey(
                                letter = if (state.shiftOnce) raw.uppercase() else raw,
                                hint = if (state.showXiaoheHints && state.mode == ActivationMode.ACTIVE) {
                                    XIAOHE_HINTS[raw]
                                } else {
                                    null
                                },
                                height = keyHeight,
                                palette = palette,
                                modifier = Modifier.weight(1f),
                                onClick = {
                                    tapHaptic()
                                    val out = if (state.shiftOnce) raw.uppercase() else raw
                                    callbacks.onLetter(out)
                                },
                            )
                        }

                        RepeatingBackspaceKey(
                            height = keyHeight,
                            palette = palette,
                            modifier = Modifier.weight(1.45f),
                            onStep = {
                                tapHaptic()
                                callbacks.onBackspace()
                            },
                        )
                    }
                } else {
                    // Symbol / Number layer
                    SplitableSymbolRow(
                        leftKeys = SYMBOL_ROW_1.subList(0, 5),
                        rightKeys = SYMBOL_ROW_1.subList(5, 10),
                        isSplit = isSplit,
                        centerGap = centerGap,
                        keyHeight = keyHeight,
                        palette = palette,
                        onPress = { sym ->
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                    )
                    SplitableSymbolRow(
                        leftKeys = SYMBOL_ROW_2.subList(0, 5),
                        rightKeys = SYMBOL_ROW_2.subList(5, 9),
                        isSplit = isSplit,
                        centerGap = centerGap,
                        keyHeight = keyHeight,
                        palette = palette,
                        onPress = { sym ->
                            tapHaptic()
                            callbacks.onSymbol(sym)
                        },
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        SYMBOL_ROW_3.subList(0, 4).forEach { sym ->
                            FuncKey(
                                label = sym,
                                bg = palette.keyBg,
                                fg = palette.keyText,
                                height = keyHeight,
                                modifier = Modifier.weight(1f),
                                onClick = {
                                    tapHaptic()
                                    callbacks.onSymbol(sym)
                                },
                            )
                        }
                        if (isSplit) {
                            Spacer(modifier = Modifier.width(centerGap))
                        }
                        SYMBOL_ROW_3.subList(4, 8).forEach { sym ->
                            FuncKey(
                                label = sym,
                                bg = palette.keyBg,
                                fg = palette.keyText,
                                height = keyHeight,
                                modifier = Modifier.weight(1f),
                                onClick = {
                                    tapHaptic()
                                    callbacks.onSymbol(sym)
                                },
                            )
                        }
                        RepeatingBackspaceKey(
                            height = keyHeight,
                            palette = palette,
                            modifier = Modifier.weight(1.45f),
                            onStep = {
                                tapHaptic()
                                callbacks.onBackspace()
                            },
                        )
                    }
                }

                // Bottom row: 123/ABC · 中/EN · ， · Space (cursor swipe!) · 。 · Enter
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    FuncKey(
                        label = if (state.layer == KeyboardLayer.ALPHA) "123" else "ABC",
                        bg = palette.funcKeyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1.25f),
                        onClick = {
                            tapHaptic()
                            callbacks.onToggleLayer()
                        },
                    )

                    FuncKey(
                        label = when (state.mode) {
                            ActivationMode.ACTIVE -> "忘"
                            ActivationMode.INACTIVE -> "EN"
                            ActivationMode.BYPASSED -> "🔒"
                        },
                        bg = if (state.mode == ActivationMode.ACTIVE) palette.accentBg.copy(alpha = 0.2f) else palette.funcKeyBg,
                        fg = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(1.1f),
                        onClick = {
                            tapHaptic()
                            callbacks.onToggleMode()
                        },
                    )

                    FuncKey(
                        label = if (state.mode == ActivationMode.ACTIVE) "，" else ",",
                        bg = palette.funcKeyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(0.9f),
                        onClick = {
                            tapHaptic()
                            callbacks.onSymbol(",")
                        },
                    )

                    SpaceCursorSliderKey(
                        label = if (state.mode == ActivationMode.ACTIVE) "忘筌 · 滑动移光标" else "Space",
                        height = keyHeight,
                        palette = palette,
                        modifier = Modifier.weight(if (isSplit) 4.0f else 3.4f),
                        onTap = {
                            tapHaptic()
                            callbacks.onSpace()
                        },
                        onCursorDelta = { delta ->
                            tapHaptic()
                            callbacks.onMoveCursor(delta)
                        },
                    )

                    FuncKey(
                        label = if (state.mode == ActivationMode.ACTIVE) "。" else ".",
                        bg = palette.funcKeyBg,
                        fg = palette.keyText,
                        height = keyHeight,
                        modifier = Modifier.weight(0.9f),
                        onClick = {
                            tapHaptic()
                            callbacks.onSymbol(".")
                        },
                    )

                    FuncKey(
                        label = state.enterAction.label,
                        bg = palette.accentBg,
                        fg = palette.accentText,
                        height = keyHeight,
                        modifier = Modifier.weight(1.65f),
                        onClick = {
                            tapHaptic()
                            callbacks.onEnter()
                        },
                    )
                }

                Spacer(modifier = Modifier.height(2.dp))
            }
        }
    }
}

@Composable
private fun WhisperOrReselectBar(
    state: KeyboardUiState,
    palette: KeyboardPalette,
    onTapHaptic: () -> Unit,
    callbacks: KeyboardCallbacks,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .height(36.dp)
            .clip(RoundedCornerShape(8.dp))
            .background(palette.barBg)
            .padding(horizontal = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        if (state.reselectActive && state.reselectOptions.isNotEmpty()) {
            LazyRow(
                modifier = Modifier.weight(1f),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
                contentPadding = PaddingValues(end = 6.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                items(state.reselectOptions, key = { it.index }) { item ->
                    val bg = if (item.isCurrent) palette.accentBg else palette.chipBg
                    val fg = if (item.isCurrent) palette.accentText else palette.keyText
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .background(bg)
                            .clickable {
                                onTapHaptic()
                                callbacks.onSelectCandidate(item.index)
                            }
                            .padding(horizontal = 10.dp, vertical = 4.dp),
                        contentAlignment = Alignment.Center,
                    ) {
                        Text(
                            text = item.text,
                            color = fg,
                            fontSize = 15.sp,
                            fontWeight = if (item.isCurrent) FontWeight.SemiBold else FontWeight.Normal,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
            }

            Text(
                text = "✕",
                color = palette.hintText,
                fontSize = 14.sp,
                modifier = Modifier
                    .clip(RoundedCornerShape(6.dp))
                    .clickable {
                        onTapHaptic()
                        callbacks.onCloseReselect()
                    }
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        } else {
            // Minimal whisper status (zero candidate bar clutter on Happy Path!)
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val badge = when (state.mode) {
                    ActivationMode.ACTIVE -> if (state.engineReady) "忘 · 小鹤" else "忘 · 加载中"
                    ActivationMode.INACTIVE -> "EN 直出"
                    ActivationMode.BYPASSED -> "🔒 EN 安全旁路"
                }
                Text(
                    text = badge,
                    color = if (state.mode == ActivationMode.ACTIVE) palette.accentBg else palette.hintText,
                    fontSize = 12.sp,
                    fontWeight = FontWeight.Medium,
                )

                if (state.ghostKey.isNotEmpty()) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(4.dp))
                            .background(palette.accentBg.copy(alpha = 0.16f))
                            .padding(horizontal = 6.dp, vertical = 1.dp),
                    ) {
                        Text(
                            text = state.ghostKey,
                            color = palette.accentBg,
                            fontSize = 13.sp,
                            fontWeight = FontWeight.Bold,
                        )
                    }
                }

                if (state.openjevConnected) {
                    Text(
                        text = "AI",
                        color = Color(0xFF2EA043),
                        fontSize = 11.sp,
                        fontWeight = FontWeight.SemiBold,
                    )
                }
            }

            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                if (state.hasActiveClause && state.mode == ActivationMode.ACTIVE) {
                    Box(
                        modifier = Modifier
                            .clip(RoundedCornerShape(6.dp))
                            .background(
                                if (state.hasUncertain) palette.accentBg.copy(alpha = 0.2f)
                                else palette.chipBg
                            )
                            .clickable {
                                onTapHaptic()
                                callbacks.onOpenReselect()
                            }
                            .padding(horizontal = 10.dp, vertical = 3.dp),
                    ) {
                        Text(
                            text = if (state.hasUncertain) "选词 •" else "选词",
                            color = if (state.hasUncertain) palette.accentBg else palette.keyText,
                            fontSize = 12.sp,
                            fontWeight = FontWeight.Medium,
                        )
                    }
                }

                Text(
                    text = "⚙",
                    color = palette.hintText,
                    fontSize = 15.sp,
                    modifier = Modifier
                        .clip(RoundedCornerShape(6.dp))
                        .clickable {
                            onTapHaptic()
                            callbacks.onOpenSettings()
                        }
                        .padding(horizontal = 6.dp, vertical = 2.dp),
                )
            }
        }
    }
}

@Composable
private fun SplitableKeyRow(
    leftKeys: List<String>,
    rightKeys: List<String>,
    isSplit: Boolean,
    centerGap: Dp,
    keyHeight: Dp,
    palette: KeyboardPalette,
    shiftActive: Boolean,
    showHints: Boolean,
    sideInset: Dp = 0.dp,
    onKeyPress: (String) -> Unit,
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(horizontal = sideInset),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        leftKeys.forEach { raw ->
            LetterKey(
                letter = if (shiftActive) raw.uppercase() else raw,
                hint = if (showHints) XIAOHE_HINTS[raw] else null,
                height = keyHeight,
                palette = palette,
                modifier = Modifier.weight(1f),
                onClick = { onKeyPress(raw) },
            )
        }
        if (isSplit) {
            Spacer(modifier = Modifier.width(centerGap))
        }
        rightKeys.forEach { raw ->
            LetterKey(
                letter = if (shiftActive) raw.uppercase() else raw,
                hint = if (showHints) XIAOHE_HINTS[raw] else null,
                height = keyHeight,
                palette = palette,
                modifier = Modifier.weight(1f),
                onClick = { onKeyPress(raw) },
            )
        }
    }
}

@Composable
private fun SplitableSymbolRow(
    leftKeys: List<String>,
    rightKeys: List<String>,
    isSplit: Boolean,
    centerGap: Dp,
    keyHeight: Dp,
    palette: KeyboardPalette,
    onPress: (String) -> Unit,
) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        leftKeys.forEach { sym ->
            FuncKey(
                label = sym,
                bg = palette.keyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = { onPress(sym) },
            )
        }
        if (isSplit) {
            Spacer(modifier = Modifier.width(centerGap))
        }
        rightKeys.forEach { sym ->
            FuncKey(
                label = sym,
                bg = palette.keyBg,
                fg = palette.keyText,
                height = keyHeight,
                modifier = Modifier.weight(1f),
                onClick = { onPress(sym) },
            )
        }
    }
}

@Composable
private fun LetterKey(
    letter: String,
    hint: String?,
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(palette.keyBg)
            .clickable(onClick = onClick)
            .padding(vertical = 2.dp),
        contentAlignment = Alignment.Center,
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center,
        ) {
            Text(
                text = letter,
                color = palette.keyText,
                fontSize = 19.sp,
                fontWeight = FontWeight.Normal,
            )
            if (hint != null) {
                Text(
                    text = hint,
                    color = palette.hintText,
                    fontSize = 9.sp,
                    maxLines = 1,
                )
            }
        }
    }
}

@Composable
private fun FuncKey(
    label: String,
    bg: Color,
    fg: Color,
    height: Dp,
    modifier: Modifier = Modifier,
    onClick: () -> Unit,
) {
    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(bg)
            .clickable(onClick = onClick),
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = fg,
            fontSize = 15.sp,
            fontWeight = FontWeight.Medium,
            maxLines = 1,
        )
    }
}

@Composable
private fun RepeatingBackspaceKey(
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    onStep: () -> Unit,
) {
    val scope = rememberCoroutineScope()
    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(palette.funcKeyBg)
            .pointerInput(Unit) {
                detectTapGestures(
                    onPress = {
                        onStep()
                        val repeatJob = scope.launch {
                            delay(380)
                            while (true) {
                                onStep()
                                delay(65)
                            }
                        }
                        try {
                            tryAwaitRelease()
                        } finally {
                            repeatJob.cancel()
                        }
                    }
                )
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = "⌫",
            color = palette.keyText,
            fontSize = 18.sp,
            fontWeight = FontWeight.Medium,
        )
    }
}

@Composable
private fun SpaceCursorSliderKey(
    label: String,
    height: Dp,
    palette: KeyboardPalette,
    modifier: Modifier = Modifier,
    onTap: () -> Unit,
    onCursorDelta: (Int) -> Unit,
) {
    var accumPx by remember { mutableFloatStateOf(0f) }
    val stepThresholdPx = 28f

    Box(
        modifier = modifier
            .height(height)
            .clip(RoundedCornerShape(7.dp))
            .background(palette.keyBg)
            .pointerInput(Unit) {
                detectTapGestures(onTap = { onTap() })
            }
            .pointerInput(Unit) {
                detectHorizontalDragGestures(
                    onDragStart = { accumPx = 0f },
                    onDragEnd = { accumPx = 0f },
                    onDragCancel = { accumPx = 0f },
                    onHorizontalDrag = { _, dragAmount ->
                        accumPx += dragAmount
                        while (accumPx >= stepThresholdPx) {
                            accumPx -= stepThresholdPx
                            onCursorDelta(1)
                        }
                        while (accumPx <= -stepThresholdPx) {
                            accumPx += stepThresholdPx
                            onCursorDelta(-1)
                        }
                    },
                )
            },
        contentAlignment = Alignment.Center,
    ) {
        Text(
            text = label,
            color = palette.hintText,
            fontSize = 12.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
        )
    }
}
