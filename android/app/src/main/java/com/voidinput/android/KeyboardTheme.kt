package com.voidinput.android

import android.content.Context
import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.platform.LocalContext
import kotlin.math.pow
import kotlin.math.roundToInt

/**
 * Light/Dark appearance mode for VoidInput keyboard & settings UI.
 * Default is [SYSTEM], which automatically switches with Android's system Dark/Light mode.
 */
enum class ThemeMode(val id: String, val label: String) {
    SYSTEM("system", "跟随系统"),
    LIGHT("light", "浅色"),
    DARK("dark", "深色");

    fun resolveIsDark(systemDark: Boolean): Boolean = when (this) {
        SYSTEM -> systemDark
        LIGHT -> false
        DARK -> true
    }

    companion object {
        fun fromId(raw: String?): ThemeMode =
            entries.firstOrNull { it.id == raw?.trim()?.lowercase() } ?: SYSTEM
    }
}

/**
 * Curated keyboard color themes — every preset provides handcrafted Dark and Light palettes.
 */
enum class KeyboardThemePreset(
    val id: String,
    val label: String,
    val previewDarkBg: Int,
    val previewDarkKey: Int,
    val previewDarkAccent: Int,
    val previewLightBg: Int,
    val previewLightKey: Int,
    val previewLightAccent: Int,
) {
    DEFAULT(
        id = "default",
        label = "忘筌经典",
        previewDarkBg = 0xFF14161A.toInt(),
        previewDarkKey = 0xFF282C34.toInt(),
        previewDarkAccent = 0xFF2563EB.toInt(),
        previewLightBg = 0xFFE8ECF2.toInt(),
        previewLightKey = 0xFFFFFFFF.toInt(),
        previewLightAccent = 0xFF1A73E8.toInt(),
    ),
    DYNAMIC(
        id = "dynamic",
        label = "系统动态色",
        previewDarkBg = 0xFF1A1C22.toInt(),
        previewDarkKey = 0xFF2D313B.toInt(),
        previewDarkAccent = 0xFF7AA2F7.toInt(),
        previewLightBg = 0xFFE7ECF5.toInt(),
        previewLightKey = 0xFFFAFCFF.toInt(),
        previewLightAccent = 0xFF3B66B2.toInt(),
    ),
    AMOLED(
        id = "amoled",
        label = "极夜纯黑",
        previewDarkBg = 0xFF000000.toInt(),
        previewDarkKey = 0xFF16181D.toInt(),
        previewDarkAccent = 0xFF4F46E5.toInt(),
        previewLightBg = 0xFFF3F4F6.toInt(),
        previewLightKey = 0xFFFFFFFF.toInt(),
        previewLightAccent = 0xFF4F46E5.toInt(),
    ),
    NORD(
        id = "nord",
        label = "北欧冰川",
        previewDarkBg = 0xFF1D232E.toInt(),
        previewDarkKey = 0xFF2E3440.toInt(),
        previewDarkAccent = 0xFF88C0D0.toInt(),
        previewLightBg = 0xFFE5EBF2.toInt(),
        previewLightKey = 0xFFF8FAFC.toInt(),
        previewLightAccent = 0xFF2E6F95.toInt(),
    ),
    FOREST(
        id = "forest",
        label = "竹影森绿",
        previewDarkBg = 0xFF111A17.toInt(),
        previewDarkKey = 0xFF1E2D28.toInt(),
        previewDarkAccent = 0xFF10B981.toInt(),
        previewLightBg = 0xFFE4EFEA.toInt(),
        previewLightKey = 0xFFF8FCFA.toInt(),
        previewLightAccent = 0xFF047857.toInt(),
    ),
    SUNSET(
        id = "sunset",
        label = "落日琥珀",
        previewDarkBg = 0xFF1B1512.toInt(),
        previewDarkKey = 0xFF2D241F.toInt(),
        previewDarkAccent = 0xFFF59E0B.toInt(),
        previewLightBg = 0xFFF3EAE2.toInt(),
        previewLightKey = 0xFFFFFBF7.toInt(),
        previewLightAccent = 0xFFB45309.toInt(),
    ),
    SAKURA(
        id = "sakura",
        label = "樱花绯粉",
        previewDarkBg = 0xFF1C141A.toInt(),
        previewDarkKey = 0xFF2E222B.toInt(),
        previewDarkAccent = 0xFFF472B6.toInt(),
        previewLightBg = 0xFFF6E8EE.toInt(),
        previewLightKey = 0xFFFFFAFC.toInt(),
        previewLightAccent = 0xFFBE185D.toInt(),
    ),
    CUSTOM(
        id = "custom",
        label = "自定义配色",
        previewDarkBg = 0xFF151923.toInt(),
        previewDarkKey = 0xFF262D3D.toInt(),
        previewDarkAccent = 0xFF06B6D4.toInt(),
        previewLightBg = 0xFFE8EEF5.toInt(),
        previewLightKey = 0xFFFFFFFF.toInt(),
        previewLightAccent = 0xFF0E7490.toInt(),
    );

    companion object {
        fun fromId(raw: String?): KeyboardThemePreset =
            entries.firstOrNull { it.id == raw?.trim()?.lowercase() } ?: DEFAULT
    }
}

/**
 * Persisted keyboard theme settings:
 * - [mode]: [ThemeMode.SYSTEM] (default), [ThemeMode.LIGHT], or [ThemeMode.DARK]
 * - [preset]: built-in theme preset or [KeyboardThemePreset.CUSTOM]
 * - [accentOverrideArgb]: optional custom accent color overriding any preset's accent (0 = unset)
 * - [customBgArgb]: custom keyboard surface background (used in [KeyboardThemePreset.CUSTOM], 0 = unset)
 * - [customKeyArgb]: custom letter keycap background (used in [KeyboardThemePreset.CUSTOM], 0 = unset)
 */
data class KeyboardThemeConfig(
    val mode: ThemeMode = ThemeMode.SYSTEM,
    val preset: KeyboardThemePreset = KeyboardThemePreset.DEFAULT,
    val accentOverrideArgb: Int = 0,
    val customBgArgb: Int = 0,
    val customKeyArgb: Int = 0,
) {
    val hasAccentOverride: Boolean
        get() = accentOverrideArgb != 0

    companion object {
        val DEFAULT = KeyboardThemeConfig()

        /** Curated quick-pick accent swatches (ARGB opaque). */
        val ACCENT_SWATCHES: List<Pair<String, Int>> = listOf(
            "默认" to 0,
            "忘筌蓝" to 0xFF2F81F7.toInt(),
            "靛青" to 0xFF6366F1.toInt(),
            "青瓷" to 0xFF06B6D4.toInt(),
            "森绿" to 0xFF10B981.toInt(),
            "琥珀" to 0xFFF59E0B.toInt(),
            "珊瑚" to 0xFFF97316.toInt(),
            "绯红" to 0xFFEF4444.toInt(),
            "樱粉" to 0xFFEC4899.toInt(),
            "紫罗兰" to 0xFF8B5CF6.toInt(),
        )

        /** Curated quick-pick background swatches for custom theme mode (dark & light). */
        val CUSTOM_BG_SWATCHES: List<Pair<String, Int>> = listOf(
            "纯黑" to 0xFF000000.toInt(),
            "玄曜" to 0xFF14161A.toInt(),
            "深海" to 0xFF0F172A.toInt(),
            "墨绿" to 0xFF0D1B17.toInt(),
            "暮紫" to 0xFF1A1324.toInt(),
            "暖咖" to 0xFF1C1613.toInt(),
            "云白" to 0xFFE8ECF2.toInt(),
            "米白" to 0xFFF4EFE8.toInt(),
            "薄荷" to 0xFFE3F0EB.toInt(),
            "浅樱" to 0xFFF7E9EF.toInt(),
        )

        /** Curated quick-pick keycap swatches for custom theme mode. */
        val CUSTOM_KEY_SWATCHES: List<Pair<String, Int>> = listOf(
            "炭灰" to 0xFF1E222A.toInt(),
            "石墨" to 0xFF282C34.toInt(),
            "冷蓝" to 0xFF1E293B.toInt(),
            "深松" to 0xFF1B3029.toInt(),
            "暗梅" to 0xFF2E213B.toInt(),
            "陶棕" to 0xFF332822.toInt(),
            "纯白" to 0xFFFFFFFF.toInt(),
            "象牙" to 0xFFFFFBF5.toInt(),
            "冰蓝" to 0xFFF0F7FF.toInt(),
            "柔粉" to 0xFFFFF5F8.toInt(),
        )
    }
}

/**
 * Pure-Kotlin ARGB palette representation (100% JVM unit-testable without Compose Color runtime).
 */
data class KeyboardPaletteArgb(
    val isDark: Boolean,
    val bg: Int,
    val keyBg: Int,
    val keyPressedBg: Int,
    val funcKeyBg: Int,
    val accentBg: Int,
    val accentText: Int,
    val keyText: Int,
    val hintText: Int,
    val barBg: Int,
    val chipBg: Int,
)

/**
 * Runtime Compose palette consumed across keyboard surfaces, overlays, and Honeycomb.
 */
internal data class KeyboardPalette(
    val isDark: Boolean,
    val bg: Color,
    val keyBg: Color,
    val keyPressedBg: Color,
    val funcKeyBg: Color,
    val accentBg: Color,
    val accentText: Color,
    val keyText: Color,
    val hintText: Color,
    val barBg: Color,
    val chipBg: Color,
    val honeycomb: HoneycombPalette = KeyboardThemeResolver.deriveHoneycombArgb(
        KeyboardPaletteArgb(
            isDark = isDark,
            bg = bg.toArgb(),
            keyBg = keyBg.toArgb(),
            keyPressedBg = keyPressedBg.toArgb(),
            funcKeyBg = funcKeyBg.toArgb(),
            accentBg = accentBg.toArgb(),
            accentText = accentText.toArgb(),
            keyText = keyText.toArgb(),
            hintText = hintText.toArgb(),
            barBg = barBg.toArgb(),
            chipBg = chipBg.toArgb(),
        )
    ).toComposePalette(),
)

/**
 * Pure-Kotlin ARGB palette for the Honeycomb radial selector, derived directly from [KeyboardPaletteArgb]
 * so Honeycomb tiles, strokes, hover states, and EN conversion pills always match the active theme.
 */
data class HoneycombPaletteArgb(
    val centerFill: Int,
    val primaryFill: Int,
    val primaryOuterFill: Int,
    val altZhFill: Int,
    val altZhStroke: Int,
    val enFill: Int,
    val enStroke: Int,
    val alt2Fill: Int,
    val alt2Stroke: Int,
    val hoverFill: Int,
    val hoverText: Int,
    val hoverBorder: Int,
    val gridLine: Int,
    val accentBorder: Int,
    val centerText: Int,
    val textPrimary: Int,
    val textSecondary: Int,
    val pillSurface: Int,
    val pillAltSurface: Int,
)

/**
 * Runtime Compose palette consumed by `HoneycombRadialOverlay`.
 */
data class HoneycombPalette(
    val centerFill: Color,
    val primaryFill: Color,
    val primaryOuterFill: Color,
    val altZhFill: Color,
    val altZhStroke: Color,
    val enFill: Color,
    val enStroke: Color,
    val alt2Fill: Color,
    val alt2Stroke: Color,
    val hoverFill: Color,
    val hoverText: Color,
    val hoverBorder: Color,
    val gridLine: Color,
    val accentBorder: Color,
    val centerText: Color,
    val textPrimary: Color,
    val textSecondary: Color,
    val pillSurface: Color,
    val pillAltSurface: Color,
)

fun HoneycombPaletteArgb.toComposePalette(): HoneycombPalette = HoneycombPalette(
    centerFill = Color(centerFill),
    primaryFill = Color(primaryFill),
    primaryOuterFill = Color(primaryOuterFill),
    altZhFill = Color(altZhFill),
    altZhStroke = Color(altZhStroke),
    enFill = Color(enFill),
    enStroke = Color(enStroke),
    alt2Fill = Color(alt2Fill),
    alt2Stroke = Color(alt2Stroke),
    hoverFill = Color(hoverFill),
    hoverText = Color(hoverText),
    hoverBorder = Color(hoverBorder),
    gridLine = Color(gridLine),
    accentBorder = Color(accentBorder),
    centerText = Color(centerText),
    textPrimary = Color(textPrimary),
    textSecondary = Color(textSecondary),
    pillSurface = Color(pillSurface),
    pillAltSurface = Color(pillAltSurface),
)

internal fun KeyboardPaletteArgb.toComposePalette(): KeyboardPalette = KeyboardPalette(
    isDark = isDark,
    bg = Color(bg),
    keyBg = Color(keyBg),
    keyPressedBg = Color(keyPressedBg),
    funcKeyBg = Color(funcKeyBg),
    accentBg = Color(accentBg),
    accentText = Color(accentText),
    keyText = Color(keyText),
    hintText = Color(hintText),
    barBg = Color(barBg),
    chipBg = Color(chipBg),
    honeycomb = KeyboardThemeResolver.deriveHoneycombArgb(this).toComposePalette(),
)

/**
 * Pure-Kotlin theme resolution & WCAG contrast-safe color derivation engine.
 */
object KeyboardThemeResolver {

    /**
     * Parse `#RRGGBB` or `RRGGBB` hex strings into an opaque ARGB int (`0xFFRRGGBB`), or `null` if invalid.
     */
    fun parseHexColor(raw: String?): Int? {
        if (raw == null) return null
        val cleaned = raw.trim().removePrefix("#").uppercase()
        if (cleaned.length != 6) return null
        val rgb = cleaned.toLongOrNull(16) ?: return null
        return (0xFF000000L or rgb).toInt()
    }

    /**
     * Format an ARGB color int as uppercase `#RRGGBB`.
     */
    fun formatHexColor(argb: Int): String =
        String.format("#%06X", argb and 0x00FFFFFF)

    /**
     * WCAG 2.1 relative luminance in `[0.0, 1.0]`.
     */
    fun relativeLuminance(argb: Int): Double {
        fun linearize(channel: Int): Double {
            val s = channel / 255.0
            return if (s <= 0.03928) s / 12.92 else ((s + 0.055) / 1.055).pow(2.4)
        }
        val r = linearize((argb ushr 16) and 0xFF)
        val g = linearize((argb ushr 8) and 0xFF)
        val b = linearize(argb and 0xFF)
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    }

    /**
     * WCAG 2.1 contrast ratio between two opaque ARGB colors (`1.0` .. `21.0`).
     */
    fun contrastRatio(a: Int, b: Int): Double {
        val l1 = relativeLuminance(a)
        val l2 = relativeLuminance(b)
        val lighter = maxOf(l1, l2)
        val darker = minOf(l1, l2)
        return (lighter + 0.05) / (darker + 0.05)
    }

    /**
     * Blend two opaque ARGB colors linearly (`ratio = 0f` -> [from], `1f` -> [to]).
     */
    fun blendArgb(from: Int, to: Int, ratio: Float): Int {
        val t = ratio.coerceIn(0f, 1f)
        val inv = 1f - t
        val r = (((from ushr 16) and 0xFF) * inv + ((to ushr 16) and 0xFF) * t).roundToInt().coerceIn(0, 255)
        val g = (((from ushr 8) and 0xFF) * inv + ((to ushr 8) and 0xFF) * t).roundToInt().coerceIn(0, 255)
        val b = ((from and 0xFF) * inv + (to and 0xFF) * t).roundToInt().coerceIn(0, 255)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    fun withAlphaArgb(argb: Int, alpha: Int): Int =
        ((alpha.coerceIn(0, 255) shl 24) or (argb and 0x00FFFFFF))

    /**
     * Derive a complete, WCAG contrast-safe [HoneycombPaletteArgb] directly from the active
     * [KeyboardPaletteArgb] so Honeycomb hex cells, sector tints, hover states, and EN conversion
     * pills always stay visually unified with the keyboard's active theme preset & accent color.
     */
    fun deriveHoneycombArgb(palette: KeyboardPaletteArgb): HoneycombPaletteArgb {
        val dark = palette.isDark
        val primaryOpaque = palette.keyBg
        val outerOpaque = blendArgb(palette.keyBg, palette.bg, if (dark) 0.42f else 0.38f)
        val centerOpaque = blendArgb(palette.keyBg, palette.accentBg, if (dark) 0.24f else 0.16f)
        val enOpaque = blendArgb(palette.keyBg, palette.accentBg, if (dark) 0.28f else 0.18f)

        // Subtle secondary reading-group sector tints grounded in the active theme's key surface
        val altZhSeed = if (dark) 0xFF2DD4BF.toInt() else 0xFF0F766E.toInt()
        val alt2Seed = if (dark) 0xFFF59E0B.toInt() else 0xFFB45309.toInt()
        val altZhOpaque = blendArgb(palette.keyBg, altZhSeed, if (dark) 0.18f else 0.13f)
        val alt2Opaque = blendArgb(palette.keyBg, alt2Seed, if (dark) 0.18f else 0.13f)

        val pillOpaque = blendArgb(palette.barBg, palette.accentBg, if (dark) 0.18f else 0.12f)
        val pillAltOpaque = palette.keyBg

        // Ensure center/nav label color has readable contrast against centerFill even for deep accents
        val accentTextOnCenter = if (contrastRatio(centerOpaque, palette.accentBg) >= 3.2) {
            palette.accentBg
        } else {
            val lifted = blendArgb(palette.accentBg, palette.keyText, 0.55f)
            if (contrastRatio(centerOpaque, lifted) >= 4.0) lifted else palette.keyText
        }

        val secondaryText = blendArgb(palette.keyText, palette.hintText, 0.28f)
        val hoverBorderRgb = if (relativeLuminance(palette.accentBg) > 0.55) palette.accentText else 0xFFFFFFFF.toInt()

        return HoneycombPaletteArgb(
            centerFill = withAlphaArgb(centerOpaque, if (dark) 0xF8 else 0xFA),
            primaryFill = withAlphaArgb(primaryOpaque, if (dark) 0xF6 else 0xFA),
            primaryOuterFill = withAlphaArgb(outerOpaque, if (dark) 0xF3 else 0xF8),
            altZhFill = withAlphaArgb(altZhOpaque, if (dark) 0xF5 else 0xFA),
            altZhStroke = withAlphaArgb(altZhSeed, if (dark) 0x88 else 0x66),
            enFill = withAlphaArgb(enOpaque, if (dark) 0xF5 else 0xFA),
            enStroke = withAlphaArgb(palette.accentBg, if (dark) 0x99 else 0x70),
            alt2Fill = withAlphaArgb(alt2Opaque, if (dark) 0xF5 else 0xFA),
            alt2Stroke = withAlphaArgb(alt2Seed, if (dark) 0x88 else 0x66),
            hoverFill = palette.accentBg,
            hoverText = palette.accentText,
            hoverBorder = withAlphaArgb(hoverBorderRgb, 0xEA),
            gridLine = withAlphaArgb(palette.hintText, if (dark) 0x5A else 0x42),
            accentBorder = withAlphaArgb(palette.accentBg, 0xEB),
            centerText = accentTextOnCenter,
            textPrimary = palette.keyText,
            textSecondary = secondaryText,
            pillSurface = withAlphaArgb(pillOpaque, if (dark) 0xF5 else 0xFA),
            pillAltSurface = withAlphaArgb(pillAltOpaque, if (dark) 0xF3 else 0xFA),
        )
    }

    /**
     * Choose the highest-contrast foreground (`#F4F7FB` vs `#14181F`) for any arbitrary background.
     */
    fun bestForegroundFor(backgroundArgb: Int): Int {
        val whiteText = 0xFFF4F7FB.toInt()
        val darkText = 0xFF14181F.toInt()
        return if (contrastRatio(backgroundArgb, whiteText) >= contrastRatio(backgroundArgb, darkText)) {
            whiteText
        } else {
            darkText
        }
    }

    /**
     * Resolve a complete, contrast-safe [KeyboardPaletteArgb] for [config] and [systemDark].
     * When [dynamicSeeds] is provided (from Android 12+ Material You dynamic color scheme) and
     * `config.preset == KeyboardThemePreset.DYNAMIC`, uses the live system wallpaper tones.
     */
    fun resolveArgb(
        config: KeyboardThemeConfig,
        systemDark: Boolean,
        dynamicSeeds: DynamicSeedColors? = null,
    ): KeyboardPaletteArgb {
        val targetDark = config.mode.resolveIsDark(systemDark)
        val base = when (config.preset) {
            KeyboardThemePreset.DEFAULT -> defaultPalette(targetDark)
            KeyboardThemePreset.DYNAMIC -> if (dynamicSeeds != null) {
                buildDynamicPalette(targetDark, dynamicSeeds)
            } else {
                dynamicFallbackPalette(targetDark)
            }
            KeyboardThemePreset.AMOLED -> amoledPalette(targetDark)
            KeyboardThemePreset.NORD -> nordPalette(targetDark)
            KeyboardThemePreset.FOREST -> forestPalette(targetDark)
            KeyboardThemePreset.SUNSET -> sunsetPalette(targetDark)
            KeyboardThemePreset.SAKURA -> sakuraPalette(targetDark)
            KeyboardThemePreset.CUSTOM -> buildCustomPalette(config, targetDark)
        }

        val overrideAccent = config.accentOverrideArgb
        if (overrideAccent == 0) return base

        val opaqueAccent = (overrideAccent and 0x00FFFFFF) or 0xFF000000.toInt()
        val accentText = bestForegroundFor(opaqueAccent)
        val keyPressedBg = if (base.isDark) {
            blendArgb(base.keyBg, opaqueAccent, 0.24f)
        } else {
            blendArgb(base.keyBg, opaqueAccent, 0.16f)
        }
        return base.copy(
            accentBg = opaqueAccent,
            accentText = accentText,
            keyPressedBg = keyPressedBg,
        )
    }

    data class DynamicSeedColors(
        val surfaceContainerLow: Int,
        val surfaceContainerHigh: Int,
        val surfaceVariant: Int,
        val primary: Int,
        val onPrimary: Int,
        val onSurface: Int,
        val onSurfaceVariant: Int,
    )

    private fun buildDynamicPalette(dark: Boolean, seed: DynamicSeedColors): KeyboardPaletteArgb {
        val bg = seed.surfaceContainerLow
        val keyBg = seed.surfaceContainerHigh
        val funcKeyBg = if (dark) {
            blendArgb(bg, keyBg, 0.45f)
        } else {
            blendArgb(bg, seed.surfaceVariant, 0.55f)
        }
        val keyPressedBg = blendArgb(keyBg, seed.primary, if (dark) 0.28f else 0.18f)
        val barBg = blendArgb(bg, keyBg, 0.22f)
        val chipBg = blendArgb(bg, keyBg, 0.72f)
        val keyText = if (contrastRatio(keyBg, seed.onSurface) >= 4.5) seed.onSurface else bestForegroundFor(keyBg)
        val accentText = if (contrastRatio(seed.primary, seed.onPrimary) >= 4.5) {
            seed.onPrimary
        } else {
            bestForegroundFor(seed.primary)
        }
        val hintText = blendArgb(keyText, keyBg, 0.42f)
        return KeyboardPaletteArgb(
            isDark = dark,
            bg = bg,
            keyBg = keyBg,
            keyPressedBg = keyPressedBg,
            funcKeyBg = funcKeyBg,
            accentBg = seed.primary,
            accentText = accentText,
            keyText = keyText,
            hintText = hintText,
            barBg = barBg,
            chipBg = chipBg,
        )
    }

    private fun buildCustomPalette(config: KeyboardThemeConfig, fallbackDark: Boolean): KeyboardPaletteArgb {
        val fallback = defaultPalette(fallbackDark)
        val hasCustomBg = config.customBgArgb != 0
        val hasCustomKey = config.customKeyArgb != 0
        val bg = if (hasCustomBg) (config.customBgArgb and 0x00FFFFFF) or 0xFF000000.toInt() else fallback.bg
        val effectiveDark = if (hasCustomBg) relativeLuminance(bg) < 0.34 else fallbackDark
        val keyBg = when {
            hasCustomKey -> (config.customKeyArgb and 0x00FFFFFF) or 0xFF000000.toInt()
            hasCustomBg -> if (effectiveDark) {
                blendArgb(bg, 0xFFFFFFFF.toInt(), 0.11f)
            } else {
                blendArgb(bg, 0xFFFFFFFF.toInt(), 0.72f)
            }
            else -> fallback.keyBg
        }
        val keyIsDark = relativeLuminance(keyBg) < 0.36
        val accentBg = if (config.accentOverrideArgb != 0) {
            (config.accentOverrideArgb and 0x00FFFFFF) or 0xFF000000.toInt()
        } else if (effectiveDark) {
            0xFF06B6D4.toInt()
        } else {
            0xFF0E7490.toInt()
        }
        val funcKeyBg = if (effectiveDark) {
            blendArgb(bg, keyBg, 0.48f)
        } else {
            blendArgb(bg, 0xFF000000.toInt(), 0.08f)
        }
        val keyPressedBg = blendArgb(keyBg, accentBg, if (keyIsDark) 0.28f else 0.18f)
        val keyText = bestForegroundFor(keyBg)
        val hintText = blendArgb(keyText, keyBg, 0.42f)
        val barBg = if (effectiveDark) blendArgb(bg, 0xFFFFFFFF.toInt(), 0.04f) else blendArgb(bg, 0xFFFFFFFF.toInt(), 0.35f)
        val chipBg = blendArgb(bg, keyBg, 0.78f)
        return KeyboardPaletteArgb(
            isDark = effectiveDark,
            bg = bg,
            keyBg = keyBg,
            keyPressedBg = keyPressedBg,
            funcKeyBg = funcKeyBg,
            accentBg = accentBg,
            accentText = bestForegroundFor(accentBg),
            keyText = keyText,
            hintText = hintText,
            barBg = barBg,
            chipBg = chipBg,
        )
    }

    private fun defaultPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF14161A.toInt(),
            keyBg = 0xFF282C34.toInt(),
            keyPressedBg = 0xFF3E4654.toInt(),
            funcKeyBg = 0xFF1F232A.toInt(),
            accentBg = 0xFF2563EB.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFFF0F3F7.toInt(),
            hintText = 0xFF8B949E.toInt(),
            barBg = 0xFF181B20.toInt(),
            chipBg = 0xFF252A33.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFE8ECF2.toInt(),
            keyBg = 0xFFFFFFFF.toInt(),
            keyPressedBg = 0xFFDCE6F7.toInt(),
            funcKeyBg = 0xFFD5DCE6.toInt(),
            accentBg = 0xFF1A73E8.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF1F2328.toInt(),
            hintText = 0xFF6B7280.toInt(),
            barBg = 0xFFF1F4F9.toInt(),
            chipBg = 0xFFE0E6EF.toInt(),
        )
    }

    private fun dynamicFallbackPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF181B22.toInt(),
            keyBg = 0xFF292E39.toInt(),
            keyPressedBg = 0xFF3E485C.toInt(),
            funcKeyBg = 0xFF21252F.toInt(),
            accentBg = 0xFF6B9CF6.toInt(),
            accentText = 0xFF0D1422.toInt(),
            keyText = 0xFFF0F4FA.toInt(),
            hintText = 0xFF94A0B4.toInt(),
            barBg = 0xFF1C2028.toInt(),
            chipBg = 0xFF262B36.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFE6ECF5.toInt(),
            keyBg = 0xFFFAFCFF.toInt(),
            keyPressedBg = 0xFFD8E4FA.toInt(),
            funcKeyBg = 0xFFD2DCEB.toInt(),
            accentBg = 0xFF3367D6.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF1A202C.toInt(),
            hintText = 0xFF5F6B7C.toInt(),
            barBg = 0xFFF0F4FB.toInt(),
            chipBg = 0xFFDCE4F2.toInt(),
        )
    }

    private fun amoledPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF000000.toInt(),
            keyBg = 0xFF16181D.toInt(),
            keyPressedBg = 0xFF2A2E3B.toInt(),
            funcKeyBg = 0xFF0F1115.toInt(),
            accentBg = 0xFF4F46E5.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFFF4F6FA.toInt(),
            hintText = 0xFF7D8590.toInt(),
            barBg = 0xFF08090B.toInt(),
            chipBg = 0xFF1A1D24.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFF2F3F5.toInt(),
            keyBg = 0xFFFFFFFF.toInt(),
            keyPressedBg = 0xFFE0E2FF.toInt(),
            funcKeyBg = 0xFFE2E5EA.toInt(),
            accentBg = 0xFF4F46E5.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF111318.toInt(),
            hintText = 0xFF6B7280.toInt(),
            barBg = 0xFFF8F9FA.toInt(),
            chipBg = 0xFFE8EAEF.toInt(),
        )
    }

    private fun nordPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF1D232E.toInt(),
            keyBg = 0xFF2E3440.toInt(),
            keyPressedBg = 0xFF434C5E.toInt(),
            funcKeyBg = 0xFF252B37.toInt(),
            accentBg = 0xFF88C0D0.toInt(),
            accentText = 0xFF141B24.toInt(),
            keyText = 0xFFECEFF4.toInt(),
            hintText = 0xFF93A1B5.toInt(),
            barBg = 0xFF222834.toInt(),
            chipBg = 0xFF333B4A.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFE5EBF2.toInt(),
            keyBg = 0xFFF8FAFC.toInt(),
            keyPressedBg = 0xFFD2E5EE.toInt(),
            funcKeyBg = 0xFFD5DEE8.toInt(),
            accentBg = 0xFF2E6F95.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF242933.toInt(),
            hintText = 0xFF64748B.toInt(),
            barBg = 0xFFEEF3F8.toInt(),
            chipBg = 0xFFDBE4EE.toInt(),
        )
    }

    private fun forestPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF111A17.toInt(),
            keyBg = 0xFF1E2D28.toInt(),
            keyPressedBg = 0xFF2B433B.toInt(),
            funcKeyBg = 0xFF17231F.toInt(),
            accentBg = 0xFF10B981.toInt(),
            accentText = 0xFF071A13.toInt(),
            keyText = 0xFFECFDF5.toInt(),
            hintText = 0xFF86A79B.toInt(),
            barBg = 0xFF14201C.toInt(),
            chipBg = 0xFF21332D.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFE4EFEA.toInt(),
            keyBg = 0xFFF9FDFB.toInt(),
            keyPressedBg = 0xFFCBECE0.toInt(),
            funcKeyBg = 0xFFD0E2DA.toInt(),
            accentBg = 0xFF047857.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF132A22.toInt(),
            hintText = 0xFF527266.toInt(),
            barBg = 0xFFEDF6F2.toInt(),
            chipBg = 0xFFD7E8E1.toInt(),
        )
    }

    private fun sunsetPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF1B1512.toInt(),
            keyBg = 0xFF2D241F.toInt(),
            keyPressedBg = 0xFF45362C.toInt(),
            funcKeyBg = 0xFF231C18.toInt(),
            accentBg = 0xFFF59E0B.toInt(),
            accentText = 0xFF1C1305.toInt(),
            keyText = 0xFFFFF7ED.toInt(),
            hintText = 0xFFA89484.toInt(),
            barBg = 0xFF201915.toInt(),
            chipBg = 0xFF332923.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFF3EAE2.toInt(),
            keyBg = 0xFFFFFBF7.toInt(),
            keyPressedBg = 0xFFFCE5C2.toInt(),
            funcKeyBg = 0xFFE6D8CB.toInt(),
            accentBg = 0xFFB45309.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF2C1E14.toInt(),
            hintText = 0xFF7D6756.toInt(),
            barBg = 0xFFF8F1EB.toInt(),
            chipBg = 0xFFEBDED2.toInt(),
        )
    }

    private fun sakuraPalette(dark: Boolean): KeyboardPaletteArgb = if (dark) {
        KeyboardPaletteArgb(
            isDark = true,
            bg = 0xFF1C141A.toInt(),
            keyBg = 0xFF2E222B.toInt(),
            keyPressedBg = 0xFF473342.toInt(),
            funcKeyBg = 0xFF241A22.toInt(),
            accentBg = 0xFFF472B6.toInt(),
            accentText = 0xFF230A18.toInt(),
            keyText = 0xFFFDF2F8.toInt(),
            hintText = 0xFFA88E9F.toInt(),
            barBg = 0xFF21181F.toInt(),
            chipBg = 0xFF342731.toInt(),
        )
    } else {
        KeyboardPaletteArgb(
            isDark = false,
            bg = 0xFFF6E8EE.toInt(),
            keyBg = 0xFFFFFAFC.toInt(),
            keyPressedBg = 0xFFFBD4E5.toInt(),
            funcKeyBg = 0xFFEAD4DE.toInt(),
            accentBg = 0xFFBE185D.toInt(),
            accentText = 0xFFFFFFFF.toInt(),
            keyText = 0xFF2B1822.toInt(),
            hintText = 0xFF7D5D6E.toInt(),
            barBg = 0xFFFAF0F4.toInt(),
            chipBg = 0xFFEFDCE5.toInt(),
        )
    }
}

internal fun extractDynamicSeedColors(context: Context, dark: Boolean): KeyboardThemeResolver.DynamicSeedColors? {
    if (Build.VERSION.SDK_INT < Build.VERSION_CODES.S) return null
    return try {
        val scheme = if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        KeyboardThemeResolver.DynamicSeedColors(
            surfaceContainerLow = scheme.surfaceContainerLow.toArgb(),
            surfaceContainerHigh = scheme.surfaceContainerHigh.toArgb(),
            surfaceVariant = scheme.surfaceVariant.toArgb(),
            primary = scheme.primary.toArgb(),
            onPrimary = scheme.onPrimary.toArgb(),
            onSurface = scheme.onSurface.toArgb(),
            onSurfaceVariant = scheme.onSurfaceVariant.toArgb(),
        )
    } catch (_: Throwable) {
        null
    }
}

@Composable
internal fun rememberKeyboardPalette(
    themeConfig: KeyboardThemeConfig = KeyboardThemeConfig.DEFAULT,
    systemDarkOverride: Boolean? = null,
): KeyboardPalette {
    val systemDark = systemDarkOverride ?: isSystemInDarkTheme()
    val context = LocalContext.current
    val effectiveDark = themeConfig.mode.resolveIsDark(systemDark)
    return remember(themeConfig, systemDark, effectiveDark) {
        val dynamicSeeds = if (themeConfig.preset == KeyboardThemePreset.DYNAMIC) {
            extractDynamicSeedColors(context, effectiveDark)
        } else {
            null
        }
        KeyboardThemeResolver.resolveArgb(
            config = themeConfig,
            systemDark = systemDark,
            dynamicSeeds = dynamicSeeds,
        ).toComposePalette()
    }
}
