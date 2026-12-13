package com.voidinput.android

import android.content.Intent
import android.content.SharedPreferences
import android.content.res.Configuration
import android.graphics.Rect
import android.graphics.Region
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.text.InputType
import android.text.SpannableString
import android.text.Spanned
import android.text.style.UnderlineSpan
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.CursorAnchorInfo
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.InputConnection
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.ComposeView
import androidx.core.view.WindowCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.LifecycleRegistry
import androidx.lifecycle.ViewModelStore
import androidx.lifecycle.ViewModelStoreOwner
import androidx.lifecycle.setViewTreeLifecycleOwner
import androidx.lifecycle.setViewTreeViewModelStoreOwner
import androidx.savedstate.SavedStateRegistry
import androidx.savedstate.SavedStateRegistryController
import androidx.savedstate.SavedStateRegistryOwner
import androidx.savedstate.setViewTreeSavedStateRegistryOwner
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.io.File

private data class RecordedSpatialTap(
    val padX: Float,
    val padY: Float,
    val isSplit: Boolean,
)

class VoidInputImeService :
    InputMethodService(),
    LifecycleOwner,
    ViewModelStoreOwner,
    SavedStateRegistryOwner {

    private val lifecycleRegistry = LifecycleRegistry(this)
    private val store = ViewModelStore()
    private val savedStateController = SavedStateRegistryController.create(this)

    override val lifecycle: Lifecycle get() = lifecycleRegistry
    override val viewModelStore: ViewModelStore get() = store
    override val savedStateRegistry: SavedStateRegistry get() = savedStateController.savedStateRegistry

    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private lateinit var prefs: VoidInputPrefs
    private lateinit var engine: VoidInputEngineBridge
    private val spatialModel = SpatialTouchModel()
    private val openJevClient = OpenJevClient()

    private var settings = VoidInputAndroidSettings()
    private var currentPackageName: String? = null
    private var currentEditorInfo: EditorInfo? = null
    private var rescoreJob: Job? = null
    private var committedRescoreJob: Job? = null
    private var selectionReselectJob: Job? = null

    /** Guard timestamps & flags so onUpdateSelection only fires on deliberate user taps */
    private var inputStartedAtMs: Long = 0L
    private var lastInternalEditAtMs: Long = 0L
    private var isApplyingEngineEdit: Boolean = false
    private var honeycombFollowsCursor: Boolean = false
    private var reselectOpenedAtMs: Long = 0L

    private val prefsChangeListener =
        SharedPreferences.OnSharedPreferenceChangeListener { _, _ ->
            serviceScope.launch {
                reloadSettingsIfChanged()
            }
        }

    /** Measured height of the docked keyboard panel so `onComputeInsets` keeps top area 100% click-through */
    private var measuredKeyboardHeightPx: Int = 0

    /** Live root-window bounding rects of the floating keyboard card(s) (1 compact or 2 iPad split halves) */
    private var floatingTouchableRects: List<Rect> = emptyList()

    /** Live on-screen caret coordinates reported by host app via `CursorAnchorInfo` */
    private var cursorScreenX: Float? = null
    private var cursorScreenY: Float? = null

    /** Recent touch coordinates for online EMA spatial personalization */
    private val recentWordTaps = ArrayList<RecordedSpatialTap>(16)
    private var lastResolvedRaw: String? = null
    /** Track last applied uncertain underline spans so openReselect avoids redundant setComposingText */
    private var lastAppliedUncertainRanges: List<IntRange> = emptyList()

    private var uiState by mutableStateOf(KeyboardUiState())

    private fun isActiveFloatingMode(config: Configuration = resources.configuration): Boolean {
        val isSplit = resolveIsSplitKeyboard(uiState.splitMode, config)
        return if (isSplit) uiState.splitFloatingKeyboard else uiState.floatingKeyboard
    }

    override fun onCreate() {
        super.onCreate()
        savedStateController.performAttach()
        savedStateController.performRestore(null)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)

        prefs = VoidInputPrefs(this)
        prefs.registerChangeListener(prefsChangeListener)
        settings = prefs.loadSettings()
        spatialModel.loadPersonalOffsets(
            compactJson = prefs.loadSpatialOffsetsJson(isSplit = false),
            splitJson = prefs.loadSpatialOffsetsJson(isSplit = true),
        )
        val initialScheme = ShuangpinSchemeOption.fromId(settings.inputScheme)
        uiState = uiState.copy(
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = initialScheme.shortName,
            usesSemicolon = initialScheme.usesSemicolon,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
            floatingCompactLayout = prefs.loadFloatingLayout(isSplit = false),
            floatingSplitLayout = prefs.loadFloatingLayout(isSplit = true),
        )

        engine = VoidInputEngineBridge(this)
        serviceScope.launch {
            engine.initialize(prefs.loadUserLexiconJson(), settings)
            val meta = engine.getSchemeMeta(settings.inputScheme)
            uiState = uiState.copy(
                engineReady = true,
                schemeShortName = meta?.shortName ?: uiState.schemeShortName,
                usesSemicolon = meta?.usesSemicolon ?: uiState.usesSemicolon,
                keyHints = meta?.keyHints?.takeIf { it.isNotEmpty() } ?: uiState.keyHints,
            )
            refreshOpenJevHealth()
        }
    }

    override fun onCreateInputView(): View {
        window?.window?.let { win ->
            val decorView = win.decorView
            decorView.setViewTreeLifecycleOwner(this)
            decorView.setViewTreeViewModelStoreOwner(this)
            decorView.setViewTreeSavedStateRegistryOwner(this)
        }
        configureNavigationBarAppearance(resources.configuration, configureEdgeToEdge = true)

        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        return ComposeView(this).apply {
            setViewTreeLifecycleOwner(this@VoidInputImeService)
            setViewTreeViewModelStoreOwner(this@VoidInputImeService)
            setViewTreeSavedStateRegistryOwner(this@VoidInputImeService)
            setContent {
                VoidInputImeRootView(
                    state = uiState,
                    spatialModel = spatialModel,
                    hapticEnabled = settings.hapticEnabled,
                    callbacks = keyboardCallbacks,
                )
            }
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        configureNavigationBarAppearance(config = newConfig, configureEdgeToEdge = false)
        // Clear stale touchable rects & key geometries immediately when folding/unfolding Pixel Fold
        floatingTouchableRects = emptyList()
        spatialModel.clearGeometries()
        window?.window?.decorView?.requestLayout()
    }

    private fun configureNavigationBarAppearance(
        config: Configuration = resources.configuration,
        configureEdgeToEdge: Boolean = false,
    ) {
        val win = window?.window ?: return
        if (configureEdgeToEdge) {
            WindowCompat.setDecorFitsSystemWindows(win, false)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                win.isNavigationBarContrastEnforced = false
            }
            @Suppress("DEPRECATION")
            if (Build.VERSION.SDK_INT < 35) {
                win.navigationBarColor = android.graphics.Color.TRANSPARENT
            }
        }
        val isDark =
            (config.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        WindowCompat.getInsetsController(win, win.decorView)
            .isAppearanceLightNavigationBars = !isDark
    }

    /**
     * Critical IME insets contract:
     * - Docked mode: host apps resize for `measuredKeyboardHeightPx`, top area is 100% click-through
     *   (`TOUCHABLE_INSETS_CONTENT`) when Honeycomb is closed, `TOUCHABLE_INSETS_FRAME` when open.
     * - Floating mode (single compact card OR iPad-style two-half split floating cards): host apps
     *   remain full-screen (`contentTopInsets = decorHeight`); ONLY the floating card rect(s) are
     *   touchable via `TOUCHABLE_INSETS_REGION` (transparent center gap & outside area stay 100%
     *   click-through!), expanding to `TOUCHABLE_INSETS_FRAME` while dragging/resizing or in Honeycomb!
     */
    override fun onComputeInsets(outInsets: Insets) {
        super.onComputeInsets(outInsets)
        val decorHeight = window?.window?.decorView?.height ?: 0
        if (decorHeight <= 0) {
            return
        }

        if (isActiveFloatingMode()) {
            outInsets.contentTopInsets = decorHeight
            outInsets.visibleTopInsets = decorHeight
            if (uiState.reselectActive || uiState.isManipulatingFloatingKeyboard) {
                outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_FRAME
            } else if (floatingTouchableRects.isNotEmpty()) {
                outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_REGION
                outInsets.touchableRegion.setEmpty()
                for (r in floatingTouchableRects) {
                    if (!r.isEmpty) {
                        outInsets.touchableRegion.op(r, Region.Op.UNION)
                    }
                }
            } else {
                outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_CONTENT
            }
            return
        }

        if (measuredKeyboardHeightPx <= 0) {
            return
        }
        val keyboardTop = (decorHeight - measuredKeyboardHeightPx).coerceAtLeast(0)
        outInsets.contentTopInsets = keyboardTop
        outInsets.visibleTopInsets = keyboardTop
        outInsets.touchableInsets = if (uiState.reselectActive) {
            Insets.TOUCHABLE_INSETS_FRAME
        } else {
            Insets.TOUCHABLE_INSETS_CONTENT
        }
    }

    override fun onUpdateCursorAnchorInfo(cursorAnchorInfo: CursorAnchorInfo?) {
        super.onUpdateCursorAnchorInfo(cursorAnchorInfo)
        if (cursorAnchorInfo == null) return
        val x = cursorAnchorInfo.insertionMarkerHorizontal
        val top = cursorAnchorInfo.insertionMarkerTop
        val bottom = cursorAnchorInfo.insertionMarkerBottom
        if (!x.isNaN() && !top.isNaN() && !bottom.isNaN()) {
            val pts = floatArrayOf(x, (top + bottom) * 0.5f)
            cursorAnchorInfo.matrix?.mapPoints(pts)
            cursorScreenX = pts[0]
            cursorScreenY = pts[1]

            // If Honeycomb just opened from a tap before CursorAnchorInfo arrived, snap anchor smoothly!
            if (uiState.reselectActive &&
                honeycombFollowsCursor &&
                uiState.hoveredCandidateIndex == null &&
                !isApplyingEngineEdit
            ) {
                val now = SystemClock.uptimeMillis()
                val needsAnchor = uiState.honeycombAnchorX == null || (now - reselectOpenedAtMs) <= 260L
                if (needsAnchor && (now - lastInternalEditAtMs) >= SelectionTapGuard.INTERNAL_EDIT_ECHO_WINDOW_MS) {
                    val (cx, cy) = resolveCursorAnchorInImeWindow()
                    if (cx != null && cy != null) {
                        uiState = uiState.copy(
                            honeycombAnchorX = cx,
                            honeycombAnchorY = cy,
                        )
                    }
                }
            }
        }
    }

    override fun onUpdateSelection(
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
    ) {
        super.onUpdateSelection(
            oldSelStart,
            oldSelEnd,
            newSelStart,
            newSelEnd,
            candidatesStart,
            candidatesEnd,
        )

        val now = SystemClock.uptimeMillis()
        if (!SelectionTapGuard.shouldTriggerTapReselect(
                modeActive = uiState.mode == ActivationMode.ACTIVE,
                engineReady = engine.isInitialized,
                isApplyingEngineEdit = isApplyingEngineEdit,
                oldSelStart = oldSelStart,
                oldSelEnd = oldSelEnd,
                newSelStart = newSelStart,
                newSelEnd = newSelEnd,
                nowMs = now,
                inputStartedAtMs = inputStartedAtMs,
                lastInternalEditAtMs = lastInternalEditAtMs,
            )
        ) {
            return
        }

        // Request immediate CursorAnchorInfo so Honeycomb anchors right on the tapped character
        currentInputConnection?.requestCursorUpdates(
            InputConnection.CURSOR_UPDATE_IMMEDIATE or InputConnection.CURSOR_UPDATE_MONITOR
        )

        selectionReselectJob?.cancel()
        selectionReselectJob = serviceScope.launch {
            delay(40)
            if (!isActive || uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                return@launch
            }
            val nowAfterDelay = SystemClock.uptimeMillis()
            if (isApplyingEngineEdit ||
                (nowAfterDelay - lastInternalEditAtMs) < SelectionTapGuard.INTERNAL_EDIT_ECHO_WINDOW_MS
            ) {
                return@launch
            }

            val inActiveComposing = candidatesStart >= 0 &&
                candidatesEnd > candidatesStart &&
                newSelStart in candidatesStart..candidatesEnd &&
                uiState.composingText.isNotEmpty()

            if (inActiveComposing) {
                val caretInClause = (newSelStart - candidatesStart).coerceIn(0, uiState.composingText.length)
                // Do NOT pop up Honeycomb when cursor sits at the very end of composing text!
                val snap = engine.openReselect(
                    caretOffset = caretInClause,
                    force = true,
                    allowEndFallback = false,
                )
                honeycombFollowsCursor = snap.reselectActive
                if (snap.reselectActive) {
                    reselectOpenedAtMs = SystemClock.uptimeMillis()
                    applySnapshotToInputConnection(snap, allowRescore = false)
                } else {
                    dismissReselectUiIfNeeded()
                }
                return@launch
            }

            val ic = currentInputConnection ?: return@launch
            if (uiState.hasActiveClause) {
                isApplyingEngineEdit = true
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                try {
                    ic.finishComposingText()
                } finally {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    isApplyingEngineEdit = false
                }
                engine.clearComposingKeepHistory()
                lastAppliedUncertainRanges = emptyList()
                uiState = uiState.copy(
                    ghostKey = "",
                    composingText = "",
                    hasActiveClause = false,
                    hasUncertain = false,
                )
            }

            val before = ic.getTextBeforeCursor(40, 0)?.toString().orEmpty()
            val after = ic.getTextAfterCursor(20, 0)?.toString().orEmpty()
            val snap = engine.openReselectForCommittedText(before, after)
            honeycombFollowsCursor = snap.reselectActive
            if (snap.reselectActive) {
                reselectOpenedAtMs = SystemClock.uptimeMillis()
                applySnapshotToInputConnection(snap, allowRescore = false)
            } else {
                dismissReselectUiIfNeeded()
            }
        }
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        OpenJevLocalEngine.cancelIdleUnload()
        inputStartedAtMs = SystemClock.uptimeMillis()
        selectionReselectJob?.cancel()
        committedRescoreJob?.cancel()
        honeycombFollowsCursor = false
        currentEditorInfo = attribute
        currentPackageName = attribute?.packageName
        cursorScreenX = null
        cursorScreenY = null
        recentWordTaps.clear()
        lastResolvedRaw = null
        lastAppliedUncertainRanges = emptyList()

        currentInputConnection?.requestCursorUpdates(
            InputConnection.CURSOR_UPDATE_IMMEDIATE or InputConnection.CURSOR_UPDATE_MONITOR
        )

        settings = prefs.loadSettings()

        val bypassed = attribute != null &&
            EditorInfoClassifier.shouldAutoBypass(attribute.inputType, attribute.packageName)
        val appActive = prefs.isAppActive(attribute?.packageName)
        val mode = when {
            bypassed -> ActivationMode.BYPASSED
            appActive -> ActivationMode.ACTIVE
            else -> ActivationMode.INACTIVE
        }
        val enterAction = attribute?.let {
            EditorInfoClassifier.resolveEnterAction(it.imeOptions, it.inputType)
        } ?: EnterAction.NEWLINE

        rescoreJob?.cancel()
        val schemeOpt = ShuangpinSchemeOption.fromId(settings.inputScheme)
        uiState = uiState.copy(
            mode = mode,
            layer = KeyboardLayer.ALPHA,
            shiftOnce = false,
            ghostKey = "",
            composingText = "",
            hasActiveClause = false,
            hasUncertain = false,
            reselectActive = false,
            reselectCenterText = "",
            reselectOptions = emptyList(),
            hoveredCandidateIndex = null,
            honeycombAnchorX = null,
            honeycombAnchorY = null,
            enterAction = enterAction,
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = schemeOpt.shortName,
            usesSemicolon = schemeOpt.usesSemicolon,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
            floatingCompactLayout = prefs.loadFloatingLayout(isSplit = false),
            floatingSplitLayout = prefs.loadFloatingLayout(isSplit = true),
            isManipulatingFloatingKeyboard = false,
        )

        serviceScope.launch {
            if (engine.isInitialized) {
                engine.updateSettings(settings, currentPackageName ?: "Android")
                engine.reset()
                val meta = engine.getSchemeMeta(settings.inputScheme)
                if (meta != null) {
                    uiState = uiState.copy(
                        schemeShortName = meta.shortName,
                        usesSemicolon = meta.usesSemicolon,
                        keyHints = meta.keyHints.takeIf { it.isNotEmpty() } ?: uiState.keyHints,
                    )
                }
            }
            refreshOpenJevHealth()
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        OpenJevLocalEngine.cancelIdleUnload()
        reloadSettingsIfChanged()
        warmUpLocalModelIfReady()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        OpenJevLocalEngine.scheduleIdleUnload()
    }

    private fun warmUpLocalModelIfReady() {
        if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL && OpenJevNative.isAvailable) {
            val modelFile = LocalModelManager.resolveActiveModelFile(this, settings)
            if (modelFile != null) {
                OpenJevLocalEngine.warmUp(modelFile.absolutePath)
            }
        }
    }

    private fun reloadSettingsIfChanged() {
        val latest = prefs.loadSettings()
        if (latest == settings) {
            if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
                refreshOpenJevHealth()
            }
            return
        }

        val oldModelPath = if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            LocalModelManager.resolveActiveModelFile(this, settings)?.absolutePath
        } else {
            null
        }
        val newModelPath = if (latest.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            LocalModelManager.resolveActiveModelFile(this, latest)?.absolutePath
        } else {
            null
        }
        if (oldModelPath != null && oldModelPath != newModelPath) {
            OpenJevLocalEngine.unload()
        }

        val layoutChanged = latest.floatingKeyboard != settings.floatingKeyboard ||
            latest.splitFloatingKeyboard != settings.splitFloatingKeyboard ||
            latest.splitMode != settings.splitMode
        settings = latest
        val schemeOpt = ShuangpinSchemeOption.fromId(settings.inputScheme)
        uiState = uiState.copy(
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = schemeOpt.shortName,
            usesSemicolon = schemeOpt.usesSemicolon,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
        )
        if (layoutChanged) {
            floatingTouchableRects = emptyList()
            window?.window?.decorView?.requestLayout()
        }

        serviceScope.launch {
            if (engine.isInitialized) {
                engine.updateSettings(settings, currentPackageName ?: "Android")
                val meta = engine.getSchemeMeta(settings.inputScheme)
                if (meta != null) {
                    uiState = uiState.copy(
                        schemeShortName = meta.shortName,
                        usesSemicolon = meta.usesSemicolon,
                        keyHints = meta.keyHints.takeIf { it.isNotEmpty() } ?: uiState.keyHints,
                    )
                }
            }
            refreshOpenJevHealth()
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
        }
    }

    override fun onFinishInput() {
        super.onFinishInput()
        rescoreJob?.cancel()
        committedRescoreJob?.cancel()
        selectionReselectJob?.cancel()
        honeycombFollowsCursor = false
        lastAppliedUncertainRanges = emptyList()
        OpenJevLocalEngine.cancelInFlight()
        flushSpatialCalibration()
        serviceScope.launch {
            if (engine.isInitialized) {
                engine.reset()
            }
        }
        uiState = uiState.copy(
            ghostKey = "",
            composingText = "",
            hasActiveClause = false,
            hasUncertain = false,
            reselectActive = false,
            reselectCenterText = "",
            reselectOptions = emptyList(),
            hoveredCandidateIndex = null,
            honeycombAnchorX = null,
            honeycombAnchorY = null,
        )
    }

    override fun onDestroy() {
        prefs.unregisterChangeListener(prefsChangeListener)
        rescoreJob?.cancel()
        committedRescoreJob?.cancel()
        selectionReselectJob?.cancel()
        OpenJevLocalEngine.unload()
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
        store.clear()
        engine.close()
        serviceScope.cancel()
        super.onDestroy()
    }

    // Physical / Bluetooth keyboard support
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event == null || uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
            return super.onKeyDown(keyCode, event)
        }
        if (event.isCtrlPressed || event.isAltPressed || event.isMetaPressed) {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            dismissReselectUiIfNeeded()
            commitActiveSyncHint()
            return super.onKeyDown(keyCode, event)
        }
        val unicode = event.unicodeChar
        if (unicode in 'a'.code..'z'.code || unicode in 'A'.code..'Z'.code) {
            val ch = unicode.toChar().toString()
            keyboardCallbacks.onSpatialLetter(
                primaryKey = ch,
                distribution = listOf(TouchKeyProb(ch, 0.0)),
                padX = 0f,
                padY = 0f,
                isSplit = false,
            )
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_SPACE && uiState.hasActiveClause) {
            keyboardCallbacks.onSpace()
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_DEL && (uiState.hasActiveClause || uiState.ghostKey.isNotEmpty())) {
            keyboardCallbacks.onBackspace()
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_ENTER && uiState.hasActiveClause) {
            keyboardCallbacks.onEnter()
            return true
        }
        if (keyCode == KeyEvent.KEYCODE_DPAD_LEFT ||
            keyCode == KeyEvent.KEYCODE_DPAD_RIGHT ||
            keyCode == KeyEvent.KEYCODE_DPAD_UP ||
            keyCode == KeyEvent.KEYCODE_DPAD_DOWN ||
            keyCode == KeyEvent.KEYCODE_DEL ||
            keyCode == KeyEvent.KEYCODE_FORWARD_DEL
        ) {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            dismissReselectUiIfNeeded()
        }
        return super.onKeyDown(keyCode, event)
    }

    private fun commitActiveSyncHint() {
        serviceScope.launch {
            val snap = engine.commit(preserveSpace = false)
            applySnapshotToInputConnection(snap)
        }
    }

    private fun getLeftContext(): String {
        val ic = currentInputConnection ?: return ""
        val composing = uiState.composingText
        val raw = ic.getTextBeforeCursor(220 + composing.length, 0)?.toString().orEmpty()
        return stripTrailingComposingFromLeftContext(raw, composing, 220)
    }

    private fun isOpenJevActive(): Boolean = when (settings.openjevMode) {
        VoidInputPrefs.OPENJEV_MODE_LOCAL ->
            OpenJevNative.isAvailable && LocalModelManager.resolveActiveModelFile(this, settings) != null
        VoidInputPrefs.OPENJEV_MODE_REMOTE -> settings.openjevUrl.isNotBlank()
        else -> false
    }

    private fun activeOpenJevModelName(): String {
        return if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            if (settings.localModelId == LocalModelManager.CUSTOM_MODEL_ID) {
                File(settings.localModelPath).name.ifBlank { "local-gguf" }
            } else {
                settings.localModelId
            }
        } else {
            settings.openjevModel
        }
    }

    private fun refreshOpenJevHealth() {
        when (settings.openjevMode) {
            VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
                val modelFile = LocalModelManager.resolveActiveModelFile(this, settings)
                val localReady = OpenJevNative.isAvailable && modelFile != null
                val wasReady = uiState.openjevConnected
                uiState = uiState.copy(openjevConnected = localReady)
                if (localReady && modelFile != null) {
                    OpenJevLocalEngine.warmUp(modelFile.absolutePath)
                    if (!wasReady && engine.isInitialized) {
                        serviceScope.launch {
                            engine.updateSettings(settings, currentPackageName ?: "Android")
                        }
                    }
                }
            }
            VoidInputPrefs.OPENJEV_MODE_REMOTE -> {
                OpenJevLocalEngine.unload()
                val url = settings.openjevUrl
                if (url.isBlank()) {
                    uiState = uiState.copy(openjevConnected = false)
                    return
                }
                serviceScope.launch {
                    val res = openJevClient.checkHealth(url)
                    uiState = uiState.copy(openjevConnected = res.ok)
                }
            }
            else -> {
                OpenJevLocalEngine.unload()
                uiState = uiState.copy(openjevConnected = false)
            }
        }
    }

    private fun flushSpatialCalibration() {
        val resolved = lastResolvedRaw
        if (resolved != null && resolved.length == recentWordTaps.size && recentWordTaps.isNotEmpty()) {
            var updatedCompact = false
            var updatedSplit = false
            for (i in resolved.indices) {
                val tap = recentWordTaps[i]
                if (tap.padX == 0f && tap.padY == 0f) continue
                val changed = spatialModel.recordCalibration(
                    isSplit = tap.isSplit,
                    x = tap.padX,
                    y = tap.padY,
                    intendedKey = resolved[i].toString(),
                )
                if (changed) {
                    if (tap.isSplit) updatedSplit = true else updatedCompact = true
                }
            }
            if (updatedCompact) {
                prefs.saveSpatialOffsetsJson(false, spatialModel.exportPersonalOffsets(false))
            }
            if (updatedSplit) {
                prefs.saveSpatialOffsetsJson(true, spatialModel.exportPersonalOffsets(true))
            }
        }
        recentWordTaps.clear()
        lastResolvedRaw = null
    }

    private fun resolveCursorAnchorInImeWindow(): Pair<Float?, Float?> {
        val sx = cursorScreenX ?: return Pair(null, null)
        val sy = cursorScreenY ?: return Pair(null, null)
        val decor = window?.window?.decorView ?: return Pair(null, null)
        val loc = IntArray(2)
        decor.getLocationOnScreen(loc)
        val localX = sx - loc[0]
        val localY = sy - loc[1]
        val valid = localX >= 0f && localX <= decor.width && localY >= 0f && localY <= decor.height
        return if (valid) Pair(localX, localY) else Pair(null, null)
    }

    private fun dismissReselectUiIfNeeded() {
        selectionReselectJob?.cancel()
        honeycombFollowsCursor = false
        if (uiState.reselectActive) {
            uiState = uiState.copy(
                reselectActive = false,
                reselectCenterText = "",
                reselectOptions = emptyList(),
                hoveredCandidateIndex = null,
                honeycombAnchorX = null,
                honeycombAnchorY = null,
            )
            window?.window?.decorView?.requestLayout()
        }
    }

    private fun applySnapshotToInputConnection(
        snap: EngineSnapshot,
        overrideAnchorX: Float? = null,
        overrideAnchorY: Float? = null,
        preserveAnchor: Boolean = false,
        allowRescore: Boolean = true,
    ) {
        val ic = currentInputConnection
        val hadComposingText = uiState.composingText.isNotEmpty()
        val committedEdit = snap.committedEdit
        val commitText = snap.commitText
        val composingChanged =
            snap.composingText != uiState.composingText ||
                snap.uncertainRanges != lastAppliedUncertainRanges
        val shouldSetComposing =
            snap.composingText.isNotEmpty() &&
                (composingChanged || committedEdit != null || commitText != null)
        val shouldClearComposing =
            hadComposingText &&
                snap.composingText.isEmpty() &&
                commitText == null &&
                committedEdit == null &&
                snap.handled
        val needsIcEdit =
            committedEdit != null ||
                commitText != null ||
                shouldSetComposing ||
                shouldClearComposing

        if (ic != null && needsIcEdit) {
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            ic.beginBatchEdit()
            try {
                if (committedEdit != null) {
                    if (committedEdit.deleteBefore > 0 || committedEdit.deleteAfter > 0) {
                        ic.deleteSurroundingText(committedEdit.deleteBefore, committedEdit.deleteAfter)
                    }
                    if (committedEdit.insertText.isNotEmpty()) {
                        ic.commitText(committedEdit.insertText, 1)
                    }
                }
                if (commitText != null) {
                    ic.commitText(commitText, 1)
                }
                if (shouldSetComposing) {
                    val spannable = SpannableString(snap.composingText)
                    for (range in snap.uncertainRanges) {
                        val s = range.first.coerceIn(0, spannable.length)
                        val e = (range.last + 1).coerceIn(s, spannable.length)
                        if (e > s) {
                            spannable.setSpan(
                                UnderlineSpan(),
                                s,
                                e,
                                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                            )
                        }
                    }
                    ic.setComposingText(spannable, 1)
                    lastAppliedUncertainRanges = snap.uncertainRanges
                } else if (shouldClearComposing) {
                    ic.setComposingText("", 1)
                    lastAppliedUncertainRanges = emptyList()
                } else if (snap.composingText.isEmpty()) {
                    lastAppliedUncertainRanges = emptyList()
                }
            } finally {
                ic.endBatchEdit()
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
        }

        if (!snap.resolvedLastRaw.isNullOrEmpty()) {
            lastResolvedRaw = snap.resolvedLastRaw
        }

        val nextAnchorX: Float?
        val nextAnchorY: Float?
        if (!snap.reselectActive) {
            honeycombFollowsCursor = false
            nextAnchorX = null
            nextAnchorY = null
        } else if (preserveAnchor) {
            nextAnchorX = uiState.honeycombAnchorX
            nextAnchorY = uiState.honeycombAnchorY
        } else if (overrideAnchorX != null && overrideAnchorY != null) {
            nextAnchorX = overrideAnchorX
            nextAnchorY = overrideAnchorY
        } else {
            // Prefer exact on-screen character coordinates from CursorAnchorInfo!
            val (cx, cy) = resolveCursorAnchorInImeWindow()
            nextAnchorX = cx
            nextAnchorY = cy
        }

        val wasReselectActive = uiState.reselectActive
        uiState = uiState.copy(
            ghostKey = snap.ghostKey,
            composingText = snap.composingText,
            hasActiveClause = snap.composingText.isNotEmpty() || snap.ghostKey.isNotEmpty(),
            hasUncertain = snap.uncertainRanges.isNotEmpty(),
            reselectActive = snap.reselectActive,
            reselectCenterText = snap.reselectCenterText,
            reselectOptions = snap.reselectOptions,
            wholeSpanEnIndex = if (snap.reselectActive) snap.wholeSpanEnIndex else null,
            wholeSpanEnText = if (snap.reselectActive) snap.wholeSpanEnText else null,
            wholeSpanAltEnIndex = if (snap.reselectActive) snap.wholeSpanAltEnIndex else null,
            wholeSpanAltEnText = if (snap.reselectActive) snap.wholeSpanAltEnText else null,
            hoveredCandidateIndex = if (snap.reselectActive) uiState.hoveredCandidateIndex else null,
            honeycombAnchorX = nextAnchorX,
            honeycombAnchorY = nextAnchorY,
        )

        // Refresh window touchable insets whenever Honeycomb toggles open/closed!
        if (wasReselectActive != snap.reselectActive) {
            window?.window?.decorView?.requestLayout()
        }

        if (snap.userLexiconDirty) {
            serviceScope.launch {
                val exported = engine.exportUserLexiconJson()
                if (!exported.isNullOrBlank()) {
                    prefs.saveUserLexiconJson(exported)
                }
            }
        }

        val committedRescoreId = snap.committedRescoreId
        if (allowRescore && committedRescoreId != null && isOpenJevActive()) {
            rescoreJob?.cancel()
            scheduleCommittedOpenJevRescore(committedRescoreId)
        } else if (allowRescore && snap.needsRescore && isOpenJevActive() && snap.composingText.isNotEmpty() && !snap.reselectActive) {
            scheduleOpenJevRescore(snap.revision)
        } else if (allowRescore) {
            rescoreJob?.cancel()
            if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
                OpenJevLocalEngine.cancelInFlight()
            }
        }
    }

    private fun scheduleOpenJevRescore(targetRevision: Int) {
        rescoreJob?.cancel()
        if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            OpenJevLocalEngine.cancelInFlight()
        }
        rescoreJob = serviceScope.launch {
            val debounceMs = if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL && OpenJevLocalEngine.isModelLoaded()) {
                130L
            } else {
                180L
            }
            delay(debounceMs)
            if (!isActive || !engine.isInitialized || uiState.reselectActive) return@launch
            val leftCtx = getLeftContext()
            val appLabel = currentPackageName ?: "Android"
            val modelLabel = activeOpenJevModelName()
            val pending = engine.buildOpenJevRequest(leftCtx, appLabel, modelLabel)
            if (pending == null) {
                val fallback = engine.rescoreOffline(leftCtx, appLabel, targetRevision)
                if (fallback != null) {
                    applySnapshotToInputConnection(fallback, allowRescore = false)
                }
                return@launch
            }
            if (pending.revision != targetRevision) return@launch

            val rawResp: String? = runOpenJevScore(pending.bodyJson)

            if (!isActive) return@launch
            val patched = if (rawResp != null) {
                engine.applyOpenJevResponse(pending.revision, rawResp)
            } else {
                engine.rescoreOffline(leftCtx, appLabel, pending.revision)
            }
            if (patched != null) {
                applySnapshotToInputConnection(patched, allowRescore = false)
            }
        }
    }

    /**
     * Post-commit OpenJev rescoring: runs immediately (0ms delay) after punctuation or Space commits
     * a Chinese clause, so fast typists STILL get full local Qwen3-0.6B homophone & span healing!
     */
    private fun scheduleCommittedOpenJevRescore(historyId: Int) {
        committedRescoreJob?.cancel()
        if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            OpenJevLocalEngine.cancelInFlight()
        }
        committedRescoreJob = serviceScope.launch {
            if (!isActive || !engine.isInitialized) return@launch
            val appLabel = currentPackageName ?: "Android"
            val modelLabel = activeOpenJevModelName()
            val pending = engine.buildOpenJevRequestForCommitted(historyId, appLabel, modelLabel)
                ?: return@launch

            val rawResp = runOpenJevScore(pending.bodyJson)
            if (!isActive || uiState.reselectActive || uiState.hasActiveClause) return@launch

            val ic = currentInputConnection ?: return@launch
            val textBefore = ic.getTextBeforeCursor(160, 0)?.toString().orEmpty()
            val patched = engine.applyOpenJevResponseForCommitted(
                historyId = pending.historyId,
                rawResponseJson = rawResp,
                currentTextBeforeCursor = textBefore,
            )
            if (patched?.committedEdit != null) {
                applySnapshotToInputConnection(patched, allowRescore = false)
            }
        }
    }

    private suspend fun runOpenJevScore(bodyJson: String): String? = when (settings.openjevMode) {
        VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
            val modelFile = LocalModelManager.resolveActiveModelFile(this@VoidInputImeService, settings)
            if (modelFile != null && OpenJevNative.isAvailable) {
                OpenJevLocalEngine.score(modelFile.absolutePath, bodyJson)
            } else {
                null
            }
        }
        VoidInputPrefs.OPENJEV_MODE_REMOTE -> {
            val url = settings.openjevUrl
            if (url.isNotBlank()) openJevClient.score(url, bodyJson) else null
        }
        else -> null
    }

    private val keyboardCallbacks = object : KeyboardCallbacks {
        override fun onSpatialLetter(
            primaryKey: String,
            distribution: List<TouchKeyProb>,
            padX: Float,
            padY: Float,
            isSplit: Boolean,
        ) {
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            val wasShift = uiState.shiftOnce
            if (wasShift) {
                uiState = uiState.copy(shiftOnce = false)
            }

            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                currentInputConnection?.commitText(primaryKey, 1)
                return
            }

            recentWordTaps.add(RecordedSpatialTap(padX, padY, isSplit))

            serviceScope.launch {
                val snap = engine.onLetter(primaryKey, getLeftContext(), distribution)
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    currentInputConnection?.commitText(primaryKey, 1)
                }
            }
        }

        override fun onSymbol(ch: String) {
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                currentInputConnection?.commitText(ch, 1)
                return
            }

            serviceScope.launch {
                val snap = engine.onPunctuation(ch, getLeftContext())
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    val committed = engine.commit(preserveSpace = true)
                    if (committed.handled) {
                        applySnapshotToInputConnection(committed)
                    }
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    currentInputConnection?.commitText(ch, 1)
                }
            }
        }

        override fun onSpace() {
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                currentInputConnection?.commitText(" ", 1)
                return
            }
            serviceScope.launch {
                val snap = engine.onSpace(getLeftContext())
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    currentInputConnection?.commitText(" ", 1)
                }
            }
        }

        override fun onBackspace() {
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            if (recentWordTaps.isNotEmpty()) {
                recentWordTaps.removeAt(recentWordTaps.lastIndex)
            }
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                return
            }
            serviceScope.launch {
                val snap = engine.onBackspace()
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                }
            }
        }

        override fun onEnter() {
            val hadReselect = uiState.reselectActive
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            val ic = currentInputConnection ?: return
            serviceScope.launch {
                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    applySnapshotToInputConnection(committed)
                }

                lastInternalEditAtMs = SystemClock.uptimeMillis()
                val editorInfo = currentEditorInfo
                val actionId = (editorInfo?.imeOptions ?: 0) and EditorInfo.IME_MASK_ACTION
                val handledByEditorAction = when (uiState.enterAction) {
                    EnterAction.SEARCH,
                    EnterAction.SEND,
                    EnterAction.GO,
                    EnterAction.NEXT,
                    EnterAction.DONE -> {
                        if (actionId != EditorInfo.IME_ACTION_NONE) {
                            ic.performEditorAction(actionId)
                        } else {
                            false
                        }
                    }
                    EnterAction.NEWLINE -> false
                }

                if (!handledByEditorAction) {
                    ic.commitText("\n", 1)
                }
            }
        }

        override fun onShiftTap() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
                uiState = uiState.copy(shiftOnce = true)
                return
            }
            if (uiState.mode == ActivationMode.ACTIVE &&
                uiState.hasActiveClause &&
                !uiState.shiftOnce &&
                engine.isInitialized
            ) {
                onOpenReselect(caretOffset = null, anchorX = null, anchorY = null)
                return
            }
            uiState = uiState.copy(shiftOnce = !uiState.shiftOnce)
        }

        override fun onToggleMode() {
            if (uiState.mode == ActivationMode.BYPASSED) return
            val hadReselect = uiState.reselectActive
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            val nextActive = uiState.mode != ActivationMode.ACTIVE
            prefs.setAppActive(currentPackageName, nextActive)

            serviceScope.launch {
                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                if (!nextActive && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    applySnapshotToInputConnection(committed)
                }
                uiState = uiState.copy(
                    mode = if (nextActive) ActivationMode.ACTIVE else ActivationMode.INACTIVE,
                    shiftOnce = false,
                )
            }
        }

        override fun onToggleLayer() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
            }
            val next = if (uiState.layer == KeyboardLayer.ALPHA) {
                KeyboardLayer.SYMBOLS
            } else {
                KeyboardLayer.ALPHA
            }
            uiState = uiState.copy(layer = next, shiftOnce = false)
        }

        override fun onToggleSymbolPage() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
            }
            val next = if (uiState.layer == KeyboardLayer.SYMBOLS) {
                KeyboardLayer.SYMBOLS_EXT
            } else {
                KeyboardLayer.SYMBOLS
            }
            uiState = uiState.copy(layer = next, shiftOnce = false)
        }

        override fun onOpenReselect(caretOffset: Int?, anchorX: Float?, anchorY: Float?) {
            if (!engine.isInitialized) return
            selectionReselectJob?.cancel()
            serviceScope.launch {
                val snap = engine.openReselect(caretOffset = caretOffset, force = true)
                honeycombFollowsCursor = snap.reselectActive && (anchorX == null || anchorY == null)
                if (snap.reselectActive) {
                    reselectOpenedAtMs = SystemClock.uptimeMillis()
                }
                applySnapshotToInputConnection(
                    snap = snap,
                    overrideAnchorX = anchorX,
                    overrideAnchorY = anchorY,
                )
            }
        }

        override fun onPreviewCandidate(index: Int?) {
            uiState = uiState.copy(hoveredCandidateIndex = index)
            if (!engine.isInitialized) return
            val targetIdx = index ?: uiState.reselectOptions.firstOrNull { it.isCurrent }?.index ?: return
            serviceScope.launch {
                if (!uiState.reselectActive) return@launch
                val snap = engine.previewCandidate(targetIdx)
                if (uiState.reselectActive) {
                    applySnapshotToInputConnection(snap, preserveAnchor = true)
                }
            }
        }

        override fun onConfirmPreview() {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.confirmPreview()
                uiState = uiState.copy(hoveredCandidateIndex = null)
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onCancelPreview() {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.cancelPreview()
                uiState = uiState.copy(hoveredCandidateIndex = null)
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onSelectCandidate(index: Int) {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.selectCandidate(index)
                uiState = uiState.copy(hoveredCandidateIndex = null)
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onCloseReselect() {
            onCancelPreview()
        }

        override fun onMoveCursor(delta: Int) {
            onMoveCursor2D(delta, 0)
        }

        private fun visualWidthUnits(s: String): Int {
            var units = 0
            for (ch in s) {
                units += if (ch.code > 0x7F) 2 else 1
            }
            return units
        }

        override fun onMoveCursor2D(dx: Int, dy: Int) {
            if (dx == 0 && dy == 0) return
            val hadReselect = uiState.reselectActive
            dismissReselectUiIfNeeded()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            serviceScope.launch {
                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    applySnapshotToInputConnection(committed, allowRescore = false)
                }
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                if (dx != 0) {
                    val keyX = if (dx < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
                    repeat(kotlin.math.abs(dx).coerceAtMost(8)) {
                        sendDownUpKeyEvents(keyX)
                    }
                }
                if (dy != 0) {
                    val ic = currentInputConnection
                    val before = ic?.getTextBeforeCursor(800, 0)?.toString().orEmpty()
                    val after = ic?.getTextAfterCursor(800, 0)?.toString().orEmpty()
                    val inputType = currentEditorInfo?.inputType ?: 0
                    val isMultiLine = (inputType and InputType.TYPE_TEXT_FLAG_MULTI_LINE) != 0 ||
                        (inputType and InputType.TYPE_TEXT_FLAG_IME_MULTI_LINE) != 0 ||
                        ('\n' in before) || ('\n' in after)

                    // Single-line fields never move vertically (prevents UP from jumping to offset 0!)
                    if (!isMultiLine) return@launch

                    val steps = kotlin.math.abs(dy).coerceAtMost(6)
                    if (dy < 0) {
                        for (i in 0 until steps) {
                            val curBefore = ic?.getTextBeforeCursor(800, 0)?.toString().orEmpty()
                            if (curBefore.isEmpty()) break
                            // Short top line with no preceding newline -> already on line 1; never jump to offset 0!
                            if ('\n' !in curBefore && visualWidthUnits(curBefore) < 24) break

                            val extBefore = ic?.getExtractedText(ExtractedTextRequest(), 0)
                            val prevSelStart = extBefore?.selectionStart ?: -1
                            lastInternalEditAtMs = SystemClock.uptimeMillis()
                            sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_UP)

                            if (ic != null && prevSelStart > 0 && curBefore.lastOrNull() != '\n') {
                                delay(24)
                                val extAfter = ic.getExtractedText(ExtractedTextRequest(), 0)
                                val afterSelStart = extAfter?.selectionStart ?: -1
                                // Android EditText jumps to offset 0 when DPAD_UP hits the very top line;
                                // restore the column cleanly instead of yanking cursor to the far left!
                                if (afterSelStart == 0) {
                                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                                    ic.setSelection(prevSelStart, prevSelStart)
                                    break
                                }
                            }
                        }
                    } else {
                        for (i in 0 until steps) {
                            val curAfter = ic?.getTextAfterCursor(800, 0)?.toString().orEmpty()
                            if (curAfter.isEmpty()) break
                            if ('\n' !in curAfter && visualWidthUnits(curAfter) < 24) break

                            val extBefore = ic?.getExtractedText(ExtractedTextRequest(), 0)
                            val prevSelEnd = extBefore?.selectionEnd ?: -1
                            val totalLen = extBefore?.text?.length ?: -1
                            lastInternalEditAtMs = SystemClock.uptimeMillis()
                            sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_DOWN)

                            if (ic != null && prevSelEnd in 0 until totalLen && curAfter.firstOrNull() != '\n') {
                                delay(24)
                                val extAfter = ic.getExtractedText(ExtractedTextRequest(), 0)
                                val afterSelEnd = extAfter?.selectionEnd ?: -1
                                if (afterSelEnd == totalLen) {
                                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                                    ic.setSelection(prevSelEnd, prevSelEnd)
                                    break
                                }
                            }
                        }
                    }
                }
            }
        }

        override fun onOpenSettings() {
            val intent = Intent(this@VoidInputImeService, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
        }

        override fun onKeyboardHeightChanged(heightPx: Int) {
            if (heightPx > 0 && heightPx != measuredKeyboardHeightPx) {
                measuredKeyboardHeightPx = heightPx
                window?.window?.decorView?.requestLayout()
            }
        }

        override fun onToggleFloatingKeyboard(isSplit: Boolean) {
            if (isSplit) {
                val next = !uiState.splitFloatingKeyboard
                settings = settings.copy(splitFloatingKeyboard = next)
                prefs.setSplitFloatingKeyboard(next)
                floatingTouchableRects = emptyList()
                uiState = uiState.copy(
                    splitFloatingKeyboard = next,
                    isManipulatingFloatingKeyboard = false,
                )
            } else {
                val next = !uiState.floatingKeyboard
                settings = settings.copy(floatingKeyboard = next)
                prefs.setFloatingKeyboard(next)
                floatingTouchableRects = emptyList()
                uiState = uiState.copy(
                    floatingKeyboard = next,
                    isManipulatingFloatingKeyboard = false,
                )
            }
            window?.window?.decorView?.requestLayout()
        }

        override fun onFloatingBoundsChanged(rects: List<Rect>) {
            val cleaned = rects.filter { !it.isEmpty }.map { Rect(it) }
            if (cleaned.isNotEmpty() && cleaned != floatingTouchableRects) {
                floatingTouchableRects = cleaned
                if (isActiveFloatingMode() && !uiState.isManipulatingFloatingKeyboard) {
                    window?.window?.decorView?.requestLayout()
                }
            }
        }

        override fun onFloatingLayoutChanged(
            isSplit: Boolean,
            layout: FloatingKeyboardLayout,
            commitToPrefs: Boolean,
        ) {
            val clamped = if (isSplit) layout.clampedForSplit() else layout.clamped()
            uiState = if (isSplit) {
                uiState.copy(floatingSplitLayout = clamped)
            } else {
                uiState.copy(floatingCompactLayout = clamped)
            }
            if (commitToPrefs) {
                prefs.saveFloatingLayout(isSplit, clamped)
            }
        }

        override fun onFloatingManipulationChanged(active: Boolean) {
            if (uiState.isManipulatingFloatingKeyboard != active) {
                uiState = uiState.copy(isManipulatingFloatingKeyboard = active)
                window?.window?.decorView?.requestLayout()
            }
        }
    }
}

internal object SelectionTapGuard {
    const val START_INPUT_GRACE_MS = 220L
    const val INTERNAL_EDIT_ECHO_WINDOW_MS = 180L

    fun shouldTriggerTapReselect(
        modeActive: Boolean,
        engineReady: Boolean,
        isApplyingEngineEdit: Boolean,
        oldSelStart: Int,
        oldSelEnd: Int,
        newSelStart: Int,
        newSelEnd: Int,
        nowMs: Long,
        inputStartedAtMs: Long,
        lastInternalEditAtMs: Long,
    ): Boolean {
        if (!modeActive || !engineReady || isApplyingEngineEdit) return false
        // Ignore text-selection drags or invalid carets
        if (newSelStart < 0 || newSelStart != newSelEnd) return false
        // Ignore initial input focus (oldSelStart == -1 or right after onStartInput)
        if (oldSelStart < 0 || (nowMs - inputStartedAtMs) < START_INPUT_GRACE_MS) return false
        // Ignore collapsing an existing highlighted selection (e.g. dismissing copy/paste handles)
        if (oldSelStart != oldSelEnd) return false
        // Ignore echoes triggered by VoidInput's own InputConnection edits / Backspace / Space / Arrows
        if ((nowMs - lastInternalEditAtMs) < INTERNAL_EDIT_ECHO_WINDOW_MS) return false
        // Ignore no-op callbacks where caret did not move
        if (oldSelStart == newSelStart) return false
        return true
    }
}

internal fun stripTrailingComposingFromLeftContext(
    raw: String,
    composing: String,
    maxChars: Int = 220,
): String {
    val stripped = if (composing.isNotEmpty() && raw.endsWith(composing)) {
        raw.dropLast(composing.length)
    } else {
        raw
    }
    return if (stripped.length > maxChars) stripped.takeLast(maxChars) else stripped
}
