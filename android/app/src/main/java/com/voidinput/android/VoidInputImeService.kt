package com.voidinput.android

import android.Manifest
import android.app.NotificationManager
import android.content.BroadcastReceiver
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.RectF
import android.graphics.Region
import android.graphics.Typeface
import android.inputmethodservice.InputMethodService
import android.os.Build
import android.os.SystemClock
import android.provider.Settings
import android.text.InputType
import android.text.SpannableString
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.UnderlineSpan
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.view.inputmethod.CursorAnchorInfo
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.ExtractedTextRequest
import android.view.inputmethod.HandwritingGesture
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodInfo
import android.view.inputmethod.InputMethodManager
import android.view.inputmethod.InputMethodSubtype
import android.view.inputmethod.SelectGesture
import android.view.inputmethod.SelectRangeGesture
import android.widget.Toast
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.ComposeView
import androidx.core.content.ContextCompat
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
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Deferred
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.File
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.AtomicInteger

private data class RecordedSpatialTap(
    val padX: Float,
    val padY: Float,
    val isSplit: Boolean,
)

private data class PendingSpatialLetter(
    val primaryKey: String,
    val distribution: List<TouchKeyProb>,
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

    private val serviceExceptionHandler = CoroutineExceptionHandler { _, throwable ->
        android.util.Log.e("VoidInputIme", "Uncaught coroutine exception", throwable)
    }
    private val serviceScope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate + serviceExceptionHandler)

    private lateinit var prefs: VoidInputPrefs
    private lateinit var engine: VoidInputEngineBridge
    private val spatialModel = SpatialTouchModel()
    private val openJevClient = OpenJevClient()

    private var settings = VoidInputAndroidSettings()
    private var currentPackageName: String? = null
    private var currentEditorInfo: EditorInfo? = null
    private var rescoreJob: Job? = null
    private var committedRescoreJob: Job? = null
    private var midSentenceReconcileJob: Job? = null
    private var midSentencePreBefore: String? = null
    /** FIFO queue of committed clause IDs awaiting background OpenJev rescoring (never drops Clause 1 when typing Clause 2!) */
    private val pendingCommittedRescoreIds = ArrayDeque<Int>()
    private var selectionReselectJob: Job? = null
    private var forceCompletedSelectionRange: Pair<Int, Int>? = null
    private var cursorCatcherDisarmJob: Job? = null
    private var trackpadLayoutJob: Job? = null
    private var trackpadLandJob: Job? = null
    private var letterDrainJob: Job? = null
    private var swipeCommitJob: Job? = null
    private var fallbackStripJob: Job? = null
    private var cursorCoordsMissingProbeJob: Job? = null

    /**
     * Deferred smart auto-space after committing a swiped English word:
     * - Next swipe or letter tap automatically prepends `" "` (even if host `getTextBeforeCursor`
     *   lags behind `commitText` in Chrome/WebView/Compose or in mixed Zh+En mode!).
     * - Punctuation, Enter, Space, Backspace, or cursor moves clear it cleanly so no stray
     *   trailing space is ever left before punctuation or when hitting Send!
     */
    @Volatile
    private var pendingAutoSpaceAfterSwipe: Boolean = false
    @Volatile
    private var lastCommittedTextTail: String = ""
    @Volatile
    private var lastCommittedTailAtMs: Long = 0L

    /** Coalesced UI-thread letter queue so rapid bursts decode in 1 batch instead of trickling 1-by-1 */
    private val pendingLetters = ArrayDeque<PendingSpatialLetter>()
    /** Cached leftContext for the active composing clause (avoids synchronous Binder IPC on every keystroke) */
    private var cachedClauseLeftContext: String? = null
    /** Anchor-stabilized KV prefix window tracker (keeps 100% KV hits even past 1,600+ char documents) */
    private val kvPrefixTracker = KvPrefixWindowTracker()

    /** Guard timestamps & flags so onUpdateSelection only fires on deliberate double-taps */
    private var inputStartedAtMs: Long = 0L
    private var lastInternalEditAtMs: Long = 0L
    private var isApplyingEngineEdit: Boolean = false
    private var honeycombFollowsCursor: Boolean = false
    private var reselectOpenedAtMs: Long = 0L
    private var lastTextTapSelStart: Int = -1
    private var lastTextTapAtMs: Long = 0L
    private var lastTapCandidatesStart: Int = -1
    private var lastTapCandidatesEnd: Int = -1
    private var latestKnownSelStart: Int = -1
    private var latestKnownSelEnd: Int = -1
    private var latestKnownCandidatesStart: Int = -1
    private var latestKnownCandidatesEnd: Int = -1
    private var pendingCursorCatcherForTap: Boolean = false
    private val modifierHold = ModifierHoldStateMachine()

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

    /** Live on-screen caret coordinates, text appearance & visible line bounds reported via `CursorAnchorInfo` */
    private var cursorScreenX: Float? = null
    private var cursorScreenY: Float? = null
    private var cursorLineHeightPx: Float = 0f
    private var cursorMeasuredLinePitchPx: Float = 0f
    private var cursorEditorTextSizePx: Float = 0f
    private var cursorEditorLetterSpacing: Float = 0f
    private var cursorEditorTextScaleX: Float = 1f
    private var cursorEditorTextStyle: Int = Typeface.NORMAL
    private var cursorEditorFontWeight: Int = -1
    private var cursorEditorFontFamily: String? = null
    private var cursorCharWidthScale: Float = 0f
    private var cursorEditorBoundsScreen: LineBoundsF? = null
    private var cursorVisibleLineBounds: List<LineBoundsF> = emptyList()
    private var lastCursorAnchorSelStart: Int = -1
    private var cursorAnchorWaiter: CompletableDeferred<Unit>? = null
    private val trackpadMeasurePaint = Paint(Paint.ANTI_ALIAS_FLAG)
    /** Plan A: real-time host text geometry recorder learned directly from CursorAnchorInfo */
    private val hostTextMetrics = HostTextMetricsRecorder()
    /** Closed-loop live caret servo for 0.0px multi-line alignment during Spacebar trackpad drag */
    private val trackpadServo = TrackpadLiveServoController()
    private var lastInputFieldKey: String? = null
    private var lastInputPackageName: String? = null

    /** Active trackpad visual-line lock so horizontal sliding never wraps to adjacent lines */
    private var trackpadLockedLineY: Float? = null
    private var lastTrackpadMoveWasHorizontal: Boolean = false
    private var lastHorizontalDir: Int = 0
    private var softWrapBlockedDir: Int = 0
    private var softWrapBounceRemaining: Int = 0

    /** Live state for trackpad text selection, backspace preview-delete, and edge auto-scrolling */
    private var trackpadModeInternal: TrackpadInteractionMode = TrackpadInteractionMode.CURSOR
    private var trackpadSelectionAnchorAbs: Int? = null
    private var trackpadSelectionFocusAbs: Int? = null
    private var lastTrackpadCommittedAbsOffset: Int = -1
    private var lastTrackpadEdgeScrollDirY: Int = 0
    private var lastTrackpadLiveSelectFocusAbs: Int = -1
    private var trackpadRangeAnchorScreenX: Float? = null
    private var trackpadRangeAnchorScreenY: Float? = null
    private var trackpadHostHitTestOwnedFocus: Boolean = false
    private var hostRangeGestureUnsupportedForEditor: Boolean = false
    private var trackpadRangeGestureJob: Job? = null
    private var lastRangeGestureProbeAtMs: Long = 0L

    private data class PendingRangePointer(
        val ptrWindowX: Float,
        val ptrWindowY: Float,
        val fallbackTargetOffset: Int,
        val hasAbsoluteOffsets: Boolean,
        val mode: TrackpadInteractionMode,
    )
    private var pendingRangePointer: PendingRangePointer? = null

    /** Recent touch coordinates for online EMA spatial personalization */
    private val recentWordTaps = ArrayList<RecordedSpatialTap>(16)
    private var lastResolvedRaw: String? = null
    /** Track last applied uncertain underline spans so openReselect avoids redundant setComposingText */
    private var lastAppliedUncertainRanges: List<IntRange> = emptyList()
    /** 450ms settle timer for complete extendable Quanpin ghost tails (e.g. `ni` -> `你`). */
    private var quanpinGhostSettleJob: Job? = null

    /** Built-in rambling voice dictation (Gemini audio/text API with automatic offline local fallback) */
    private var voiceRecognizer: ContinuousVoiceRecognizer? = null
    private var pcmWavRecorder: PcmWavRecorder? = null
    private var activeVoiceRoute: VoiceExecutionRoute = VoiceExecutionRoute.ASR_THEN_LOCAL_LLM
    private val voiceChunkResults = ConcurrentHashMap<Int, Deferred<String?>>()
    private val voiceUploadSemaphore = Semaphore(permits = 2)
    private val voiceCompletedChunks = AtomicInteger(0)
    private var voiceInitialLeftContext: String = ""
    private val voicePolisher = LocalQwenVoicePolisher()
    private var voiceFinishJob: Job? = null

    /** Live listener for Android Do Not Disturb / Bedtime Sleep Mode to auto-mute key haptics */
    private var dndReceiverRegistered: Boolean = false
    private val dndFilterReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            refreshEffectiveHapticEnabled()
        }
    }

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
        val initialEffectiveHaptic = settings.hapticEnabled && !VoidKeyHaptics.isSystemDndOrSleepActive(this)
        val initialTrackpadHaptic = HapticPolicy.shouldEmitTrackpadHaptic(settings.hapticEnabled)
        val initialSystemDark =
            (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        val initialCompactFloating = if (prefs.hasSavedFloatingLayout(isSplit = false)) {
            prefs.loadFloatingLayout(isSplit = false)
        } else {
            FloatingKeyboardLayout.defaultCompactForScreen(resources.configuration.screenWidthDp)
        }
        uiState = uiState.copy(
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = initialScheme.shortName,
            usesSemicolon = initialScheme.usesSemicolon,
            keyHints = if (initialScheme.isQuanpin) emptyMap() else uiState.keyHints,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
            splitFloatingAsSingle = settings.splitFloatingAsSingle,
            compactFloatingAsSplit = settings.compactFloatingAsSplit,
            floatingCompactLayout = initialCompactFloating,
            floatingSplitLayout = prefs.loadFloatingLayout(isSplit = true),
            dockedSplitLayout = prefs.loadDockedSplitLayout(),
            effectiveHapticEnabled = initialEffectiveHaptic,
            trackpadHapticEnabled = initialTrackpadHaptic,
            forceTouchCalibration = settings.forceTouchCalibration,
            themeConfig = settings.themeConfig,
            systemDarkTheme = initialSystemDark,
        )
        registerDndHapticReceiver()
        val voiceModelPath = LocalModelManager.resolveActiveModelFile(this, settings)?.absolutePath
        voicePolisher.warmupAsync(serviceScope, voiceModelPath) { ready, label ->
            uiState = uiState.copy(voiceNanoReady = ready, voiceStatusHint = label)
        }

        engine = VoidInputEngineBridge(this)
        serviceScope.launch {
            engine.initialize(prefs.loadUserLexiconJson(), settings)
            applyCachedTrendingHotwordsAndSyncIfDue()
            val meta = engine.getSchemeMeta(settings.inputScheme)
            uiState = uiState.copy(
                engineReady = true,
                schemeShortName = meta?.shortName ?: uiState.schemeShortName,
                usesSemicolon = meta?.usesSemicolon ?: uiState.usesSemicolon,
                keyHints = when {
                    meta == null -> uiState.keyHints
                    meta.id == ShuangpinSchemeOption.QUANPIN.id -> emptyMap()
                    meta.keyHints.isNotEmpty() -> meta.keyHints
                    else -> uiState.keyHints
                },
            )
            refreshOpenJevHealth()
        }
    }

    private fun applyCachedTrendingHotwordsAndSyncIfDue() {
        serviceScope.launch {
            if (!engine.isInitialized) return@launch
            if (!settings.autoUpdateHotwords) {
                engine.setTrendingHotwordsJson(null)
                return@launch
            }
            val cached = withContext(Dispatchers.IO) {
                TrendingHotwordsManager.loadCachedJson(this@VoidInputImeService)
            }
            if (!cached.isNullOrBlank()) {
                engine.setTrendingHotwordsJson(cached)
            }
            val res = TrendingHotwordsManager.syncIfDue(this@VoidInputImeService, force = false)
            if (res.updated && settings.autoUpdateHotwords && engine.isInitialized) {
                val fresh = withContext(Dispatchers.IO) {
                    TrendingHotwordsManager.loadCachedJson(this@VoidInputImeService)
                }
                if (!fresh.isNullOrBlank()) {
                    engine.setTrendingHotwordsJson(fresh)
                }
            }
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

        val composeView = ComposeView(this).apply {
            setViewTreeLifecycleOwner(this@VoidInputImeService)
            setViewTreeViewModelStoreOwner(this@VoidInputImeService)
            setViewTreeSavedStateRegistryOwner(this@VoidInputImeService)
            setContent {
                VoidInputImeRootView(
                    state = uiState,
                    spatialModel = spatialModel,
                    hapticEnabled = uiState.effectiveHapticEnabled,
                    callbacks = keyboardCallbacks,
                )
            }
        }
        return object : android.widget.FrameLayout(this) {
            override fun dispatchTouchEvent(ev: MotionEvent): Boolean {
                TouchForceSnapshotBus.onMotionEvent(ev)
                return super.dispatchTouchEvent(ev)
            }
        }.apply {
            setViewTreeLifecycleOwner(this@VoidInputImeService)
            setViewTreeViewModelStoreOwner(this@VoidInputImeService)
            setViewTreeSavedStateRegistryOwner(this@VoidInputImeService)
            addView(
                composeView,
                android.widget.FrameLayout.LayoutParams(
                    android.widget.FrameLayout.LayoutParams.MATCH_PARENT,
                    android.widget.FrameLayout.LayoutParams.MATCH_PARENT,
                ),
            )
        }
    }

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        val systemDark =
            (newConfig.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        if (uiState.systemDarkTheme != systemDark) {
            uiState = uiState.copy(systemDarkTheme = systemDark)
        }
        configureNavigationBarAppearance(config = newConfig, configureEdgeToEdge = false)
        // Clear stale touchable rects & key geometries immediately when folding/unfolding Pixel Fold
        floatingTouchableRects = emptyList()
        spatialModel.clearGeometries()
        hostTextMetrics.reset()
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
        val systemDark =
            (config.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        val effectiveDark = KeyboardThemeResolver.resolveArgb(
            config = settings.themeConfig,
            systemDark = systemDark,
        ).isDark
        WindowCompat.getInsetsController(win, win.decorView)
            .isAppearanceLightNavigationBars = !effectiveDark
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
        val decorView = window?.window?.decorView ?: return
        val decorHeight = decorView.height
        val decorWidth = decorView.width
        if (decorHeight <= 0) {
            return
        }

        val density = resources.displayMetrics.density

        fun buildCursorCatcherRect(maxBottomPx: Int): Rect? {
            if (uiState.reselectActive) return null
            val cx = uiState.cursorCatcherX ?: return null
            val cy = uiState.cursorCatcherY ?: return null
            val label = uiState.cursorCatcherLabel
            if (label.isBlank()) return null
            val bounds = CursorReselectPillLayout.compute(
                caretX = cx,
                caretY = cy,
                lineHeightPx = uiState.cursorCatcherLineHeightPx,
                label = label,
                rootWidthPx = decorWidth.toFloat(),
                maxBottomPx = maxBottomPx.toFloat(),
                density = density,
            ) ?: return null
            return Rect(bounds.touchLeft, bounds.touchTop, bounds.touchRight, bounds.touchBottom)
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
                buildCursorCatcherRect(decorHeight)?.let { r ->
                    outInsets.touchableRegion.op(r, Region.Op.UNION)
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
        if (uiState.reselectActive) {
            outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_FRAME
        } else {
            val catcherRect = buildCursorCatcherRect(keyboardTop)
            if (catcherRect != null && decorWidth > 0) {
                outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_REGION
                outInsets.touchableRegion.set(0, keyboardTop, decorWidth, decorHeight)
                outInsets.touchableRegion.op(catcherRect, Region.Op.UNION)
            } else {
                outInsets.touchableInsets = Insets.TOUCHABLE_INSETS_CONTENT
            }
        }
    }

    private fun disarmTapCatchers(clearLastTap: Boolean = false) {
        cursorCatcherDisarmJob?.cancel()
        cursorCatcherDisarmJob = null
        pendingCursorCatcherForTap = false
        if (clearLastTap) {
            lastTextTapSelStart = -1
            lastTextTapAtMs = 0L
            lastTapCandidatesStart = -1
            lastTapCandidatesEnd = -1
        }
        val changed = uiState.cursorCatcherX != null ||
            uiState.cursorCatcherY != null ||
            uiState.cursorCatcherLabel.isNotEmpty()
        if (changed) {
            uiState = uiState.copy(
                cursorCatcherX = null,
                cursorCatcherY = null,
                cursorCatcherLabel = "",
                cursorCatcherLeftLabel = "",
                cursorCatcherRightLabel = "",
                cursorCatcherLineHeightPx = 0f,
            )
            window?.window?.decorView?.requestLayout()
        }
    }

    private fun hasValidCursorCoordinates(): Boolean {
        val (cx, cy) = resolveCursorAnchorInImeWindow()
        return cx != null && cy != null && cursorLineHeightPx > 4f
    }

    private fun clearFallbackStripUi(keepMode: Boolean = true) {
        fallbackStripJob?.cancel()
        fallbackStripJob = null
        val nextMode = if (keepMode) uiState.fallbackCandidateMode else false
        if (uiState.fallbackStripActive ||
            uiState.fallbackStripOptions.isNotEmpty() ||
            uiState.fallbackCandidateMode != nextMode
        ) {
            uiState = uiState.copy(
                fallbackCandidateMode = nextMode,
                fallbackStripActive = false,
                fallbackStripCenterText = "",
                fallbackStripOptions = emptyList(),
                fallbackWholeSpanEnIndex = null,
                fallbackWholeSpanEnText = null,
                fallbackWholeSpanAltEnIndex = null,
                fallbackWholeSpanAltEnText = null,
            )
            window?.window?.decorView?.requestLayout()
        }
    }

    private fun scheduleCursorCoordsMissingProbe(delayMs: Long = 260L) {
        cursorCoordsMissingProbeJob?.cancel()
        cursorCoordsMissingProbeJob = serviceScope.launch {
            delay(delayMs)
            if (!isActive || uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) return@launch
            if (!hasValidCursorCoordinates()) {
                if (!uiState.fallbackCandidateMode) {
                    uiState = uiState.copy(fallbackCandidateMode = true)
                }
                scheduleFallbackStripRefresh(delayMs = 0L)
            }
        }
    }

    private fun scheduleFallbackStripRefresh(delayMs: Long = 75L) {
        fallbackStripJob?.cancel()
        if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized || uiState.reselectActive) {
            return
        }
        fallbackStripJob = serviceScope.launch {
            if (delayMs > 0L) delay(delayMs)
            if (!isActive || uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized || uiState.reselectActive) {
                return@launch
            }
            if (hasValidCursorCoordinates()) {
                clearFallbackStripUi(keepMode = false)
                return@launch
            }
            if (!uiState.fallbackCandidateMode) {
                uiState = uiState.copy(fallbackCandidateMode = true)
            }
            val ic = currentInputConnection
            val before = try {
                ic?.getTextBeforeCursor(120, 0)?.toString().orEmpty()
            } catch (_: Throwable) {
                ""
            }
            val after = try {
                ic?.getTextAfterCursor(120, 0)?.toString().orEmpty()
            } catch (_: Throwable) {
                ""
            }
            val res = engine.peekFallbackCandidates(before, after, null)
            if (!isActive || hasValidCursorCoordinates() || uiState.reselectActive) return@launch
            if (res.active && res.options.size > 1) {
                val changed = !uiState.fallbackStripActive ||
                    uiState.fallbackStripCenterText != res.centerText ||
                    uiState.fallbackStripOptions != res.options
                uiState = uiState.copy(
                    fallbackCandidateMode = true,
                    fallbackStripActive = true,
                    fallbackStripCenterText = res.centerText,
                    fallbackStripOptions = res.options,
                    fallbackWholeSpanEnIndex = res.wholeSpanEnIndex,
                    fallbackWholeSpanEnText = res.wholeSpanEnText,
                    fallbackWholeSpanAltEnIndex = res.wholeSpanAltEnIndex,
                    fallbackWholeSpanAltEnText = res.wholeSpanAltEnText,
                    fallbackStripGeneration = if (changed) uiState.fallbackStripGeneration + 1 else uiState.fallbackStripGeneration,
                )
            } else if (uiState.fallbackStripActive || uiState.fallbackStripOptions.isNotEmpty()) {
                uiState = uiState.copy(
                    fallbackStripActive = false,
                    fallbackStripCenterText = "",
                    fallbackStripOptions = emptyList(),
                    fallbackWholeSpanEnIndex = null,
                    fallbackWholeSpanEnText = null,
                    fallbackWholeSpanAltEnIndex = null,
                    fallbackWholeSpanAltEnText = null,
                )
            }
        }
    }

    private fun armCursorCatcher(durationMs: Long) {
        cursorCatcherDisarmJob?.cancel()
        val ic = currentInputConnection
        val before = try {
            ic?.getTextBeforeCursor(32, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val after = try {
            ic?.getTextAfterCursor(32, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val target = CursorReselectPillLayout.resolveTarget(before, after)
        if (target == null) {
            pendingCursorCatcherForTap = false
            if (uiState.cursorCatcherX != null || uiState.cursorCatcherY != null || uiState.cursorCatcherLabel.isNotEmpty()) {
                uiState = uiState.copy(
                    cursorCatcherX = null,
                    cursorCatcherY = null,
                    cursorCatcherLabel = "",
                    cursorCatcherLeftLabel = "",
                    cursorCatcherRightLabel = "",
                    cursorCatcherLineHeightPx = 0f,
                )
                window?.window?.decorView?.requestLayout()
            }
            return
        }

        pendingCursorCatcherForTap = true
        val (cx, cy) = resolveCursorAnchorInImeWindow()
        val lineH = if (cursorLineHeightPx > 0f) cursorLineHeightPx else cursorMeasuredLinePitchPx
        if (cx != null && cy != null) {
            uiState = uiState.copy(
                cursorCatcherX = cx,
                cursorCatcherY = cy,
                cursorCatcherLabel = target.label,
                cursorCatcherLeftLabel = target.leftLabel,
                cursorCatcherRightLabel = target.rightLabel,
                cursorCatcherLineHeightPx = lineH,
            )
            window?.window?.decorView?.requestLayout()
        } else if (uiState.cursorCatcherLabel != target.label ||
            uiState.cursorCatcherLeftLabel != target.leftLabel ||
            uiState.cursorCatcherRightLabel != target.rightLabel
        ) {
            uiState = uiState.copy(
                cursorCatcherLabel = target.label,
                cursorCatcherLeftLabel = target.leftLabel,
                cursorCatcherRightLabel = target.rightLabel,
                cursorCatcherLineHeightPx = lineH,
            )
        }
        cursorCatcherDisarmJob = serviceScope.launch {
            delay(durationMs)
            pendingCursorCatcherForTap = false
            if (uiState.cursorCatcherX != null || uiState.cursorCatcherY != null || uiState.cursorCatcherLabel.isNotEmpty()) {
                uiState = uiState.copy(
                    cursorCatcherX = null,
                    cursorCatcherY = null,
                    cursorCatcherLabel = "",
                    cursorCatcherLeftLabel = "",
                    cursorCatcherRightLabel = "",
                    cursorCatcherLineHeightPx = 0f,
                )
                window?.window?.decorView?.requestLayout()
            }
        }
    }

    private fun openHoneycombAtCurrentCursor(
        allowEndFallback: Boolean,
        knownSelStart: Int = -1,
        knownCandidatesStart: Int = -1,
        knownCandidatesEnd: Int = -1,
        overrideAnchorX: Float? = null,
        overrideAnchorY: Float? = null,
    ) {
        if (uiState.mode == ActivationMode.BYPASSED || !engine.isInitialized) return
        disarmTapCatchers(clearLastTap = true)
        requestRichCursorUpdates()

        selectionReselectJob?.cancel()
        selectionReselectJob = serviceScope.launch {
            if (!isActive || uiState.mode == ActivationMode.BYPASSED || !engine.isInitialized) {
                return@launch
            }
            val inActiveComposing = knownCandidatesStart >= 0 &&
                knownCandidatesEnd > knownCandidatesStart &&
                knownSelStart in knownCandidatesStart..knownCandidatesEnd &&
                uiState.composingText.isNotEmpty()

            if (inActiveComposing) {
                val caretInClause = (knownSelStart - knownCandidatesStart).coerceIn(0, uiState.composingText.length)
                val snap = engine.openReselect(
                    caretOffset = caretInClause,
                    force = true,
                    allowEndFallback = allowEndFallback,
                )
                honeycombFollowsCursor = snap.reselectActive
                if (snap.reselectActive) {
                    reselectOpenedAtMs = SystemClock.uptimeMillis()
                    applySnapshotToInputConnection(
                        snap,
                        overrideAnchorX = overrideAnchorX,
                        overrideAnchorY = overrideAnchorY,
                        allowRescore = false,
                    )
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
                    if (uiState.ghostKey.isNotEmpty()) {
                        if (uiState.composingText.isNotEmpty()) {
                            ic.setComposingText(uiState.composingText, 1)
                            ic.finishComposingText()
                        } else {
                            ic.setComposingText("", 1)
                        }
                    } else {
                        ic.finishComposingText()
                    }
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

            var before = ic.getTextBeforeCursor(120, 0)?.toString().orEmpty()
            var after = ic.getTextAfterCursor(120, 0)?.toString().orEmpty()
            if (allowEndFallback &&
                !CursorReselectPillLayout.isEditableWordChar(after.firstOrNull()) &&
                CursorReselectPillLayout.isEditableWordChar(before.lastOrNull())
            ) {
                val movedChar = before.last()
                isApplyingEngineEdit = true
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                try {
                    val ext = try {
                        ic.getExtractedText(ExtractedTextRequest(), 0)
                    } catch (_: Throwable) {
                        null
                    }
                    val curSel = when {
                        ext != null && ext.selectionStart > 0 -> ext.selectionStart
                        knownSelStart > 0 -> knownSelStart
                        else -> -1
                    }
                    if (curSel > 0) {
                        ic.setSelection(curSel - 1, curSel - 1)
                    } else {
                        sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
                    }
                } finally {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    isApplyingEngineEdit = false
                }
                before = before.dropLast(1)
                after = "$movedChar$after"
            }
            val snap = engine.openReselectForCommittedText(
                textBefore = before,
                textAfter = after,
            )
            honeycombFollowsCursor = snap.reselectActive
            if (snap.reselectActive) {
                reselectOpenedAtMs = SystemClock.uptimeMillis()
                applySnapshotToInputConnection(
                    snap,
                    overrideAnchorX = overrideAnchorX,
                    overrideAnchorY = overrideAnchorY,
                    allowRescore = false,
                )
            } else {
                dismissReselectUiIfNeeded()
            }
        }
    }

    override fun onUpdateCursorAnchorInfo(cursorAnchorInfo: CursorAnchorInfo?) {
        super.onUpdateCursorAnchorInfo(cursorAnchorInfo)
        if (cursorAnchorInfo == null) return
        val mat = cursorAnchorInfo.matrix
        val anchorSelStart = cursorAnchorInfo.selectionStart
        val anchorSelEnd = cursorAnchorInfo.selectionEnd
        if (anchorSelStart >= 0 && anchorSelStart == anchorSelEnd) {
            lastCursorAnchorSelStart = anchorSelStart
        }

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val appearance = cursorAnchorInfo.textAppearanceInfo
            val textSize = appearance?.textSize ?: 0f
            if (textSize > 6f) {
                cursorEditorTextSizePx = textSize
            }
            if (appearance != null) {
                val ls = appearance.letterSpacing
                if (ls.isFinite() && ls in -0.2f..0.6f) {
                    cursorEditorLetterSpacing = ls
                }
                val sx = appearance.textScaleX
                if (sx.isFinite() && sx in 0.5f..2.0f) {
                    cursorEditorTextScaleX = sx
                }
                cursorEditorTextStyle = appearance.textStyle
                cursorEditorFontWeight = appearance.textFontWeight
                cursorEditorFontFamily = appearance.systemFontFamilyName
            }
            val rawEditorBounds = cursorAnchorInfo.editorBoundsInfo?.editorBounds
            if (rawEditorBounds != null && !rawEditorBounds.isEmpty) {
                val rect = RectF(rawEditorBounds)
                mat?.mapRect(rect)
                cursorEditorBoundsScreen = LineBoundsF(rect.left, rect.top, rect.right, rect.bottom)
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            val rawLines = cursorAnchorInfo.visibleLineBounds
            if (rawLines.isNotEmpty()) {
                val mapped = rawLines.map { line ->
                    val rect = RectF(line)
                    mat?.mapRect(rect)
                    LineBoundsF(rect.left, rect.top, rect.right, rect.bottom)
                }.sortedBy { it.top }
                cursorVisibleLineBounds = mapped
                if (mapped.size >= 2) {
                    val pitches = ArrayList<Float>(mapped.size - 1)
                    for (i in 0 until mapped.size - 1) {
                        val dy = mapped[i + 1].top - mapped[i].top
                        if (dy > 8f) pitches.add(dy)
                    }
                    if (pitches.isNotEmpty()) {
                        pitches.sort()
                        cursorMeasuredLinePitchPx = pitches[pitches.size / 2]
                    }
                }
            } else if (anchorSelStart == 0 && anchorSelEnd == 0) {
                cursorVisibleLineBounds = emptyList()
            }
        }

        val x = cursorAnchorInfo.insertionMarkerHorizontal
        val top = cursorAnchorInfo.insertionMarkerTop
        val bottom = cursorAnchorInfo.insertionMarkerBottom
        if (!x.isNaN() && !top.isNaN() && !bottom.isNaN()) {
            val prevY = cursorScreenY
            val pts = floatArrayOf(x, (top + bottom) * 0.5f)
            val boundsPts = floatArrayOf(x, top, x, bottom)
            mat?.mapPoints(pts)
            mat?.mapPoints(boundsPts)
            val mappedLineH = kotlin.math.abs(boundsPts[3] - boundsPts[1])
            // Reject degenerate zero-height markers (e.g. (0, 0, 0) from WebView/Chrome when
            // caret geometry is unavailable) so coordinate-less fallback stays active reliably!
            if (mappedLineH > 4f) {
                cursorScreenX = pts[0]
                cursorScreenY = pts[1]
                cursorLineHeightPx = mappedLineH
                if (hasValidCursorCoordinates() && (uiState.fallbackCandidateMode || uiState.fallbackStripActive)) {
                    cursorCoordsMissingProbeJob?.cancel()
                    clearFallbackStripUi(keepMode = false)
                }
            } else {
                return
            }
            if (prevY != null && cursorVisibleLineBounds.size < 2 && cursorLineHeightPx > 8f) {
                val dy = kotlin.math.abs(pts[1] - prevY)
                if (dy in (cursorLineHeightPx * 0.90f)..(cursorLineHeightPx * 1.90f)) {
                    cursorMeasuredLinePitchPx = if (cursorMeasuredLinePitchPx > 0f) {
                        cursorMeasuredLinePitchPx * 0.6f + dy * 0.4f
                    } else {
                        dy
                    }
                }
            }
            // Plan A: Record exact ground-truth character widths & live caret geometry directly from
            // official `CursorAnchorInfo` (100% isolated across CJK Hanzi, fullwidth punctuation,
            // and ASCII/space so narrow Latin glyphs never skew CJK alignment!).
            val baseTextSize = when {
                cursorEditorTextSizePx > 6f -> cursorEditorTextSizePx
                cursorLineHeightPx > 8f -> cursorLineHeightPx * 0.67f
                else -> 16f * resources.displayMetrics.density
            }
            val effectiveLineH = if (cursorLineHeightPx > 4f) cursorLineHeightPx else baseTextSize * 1.45f
            configureTrackpadMeasurePaint(baseTextSize)

            val compText = cursorAnchorInfo.composingText?.toString()
            val compStart = cursorAnchorInfo.composingTextStart
            if (!compText.isNullOrEmpty() && compStart >= 0) {
                var actualSum = 0f
                var paintSum = 0f
                var count = 0
                for (i in compText.indices) {
                    val ch = compText[i]
                    if (ch == '\n' || ch == '\r') continue
                    val rawBounds = cursorAnchorInfo.getCharacterBounds(compStart + i) ?: continue
                    val mappedRect = RectF(rawBounds)
                    mat?.mapRect(mappedRect)
                    val w = mappedRect.width()
                    val pw = trackpadMeasurePaint.measureText(ch.toString())
                    if (w > 1.5f) {
                        hostTextMetrics.recordCharacterBounds(
                            ch = ch,
                            actualWidthPx = w,
                            paintWidthPx = pw,
                            lineHeightPx = effectiveLineH,
                        )
                    }
                    if (ch.code > 0x7F && w > 2f && pw > 2f) {
                        actualSum += w
                        paintSum += pw
                        count++
                    }
                }
                if (count >= 1 && paintSum > 2f) {
                    val ratio = actualSum / paintSum
                    if (ratio in 0.62f..1.45f) {
                        cursorCharWidthScale = if (cursorCharWidthScale in 0.62f..1.45f) {
                            cursorCharWidthScale * 0.65f + ratio * 0.35f
                        } else {
                            ratio
                        }
                    }
                }
            }

            if (!uiState.trackpadActive) {
                val selStart = cursorAnchorInfo.selectionStart
                val selEnd = cursorAnchorInfo.selectionEnd
                if (selStart >= 0 && selStart == selEnd) {
                    val textBefore = when {
                        selStart == 0 -> ""
                        selStart != hostTextMetrics.lastObservedSelStart -> try {
                            currentInputConnection?.getTextBeforeCursor(24, 0)?.toString()
                        } catch (_: Throwable) {
                            null
                        }
                        else -> null
                    }
                    if (selStart == 0 || textBefore != null) {
                        hostTextMetrics.recordCaretSample(
                            screenX = pts[0],
                            screenY = pts[1],
                            lineHeightPx = effectiveLineH,
                            selStart = selStart,
                            textBeforeCaret = textBefore,
                            paintMeasure = { s -> trackpadMeasurePaint.measureText(s) },
                        )
                    }
                }
            }

            cursorAnchorWaiter?.complete(Unit)
            cursorAnchorWaiter = null

            val (liveCx, liveCy) = resolveCursorAnchorInImeWindow()
            if (uiState.trackpadActive) {
                val selStart = cursorAnchorInfo.selectionStart
                val selEnd = cursorAnchorInfo.selectionEnd
                val isCursorMode = trackpadModeInternal == TrackpadInteractionMode.CURSOR
                val baseOff = uiState.trackpadTextLayout?.baseOffset ?: 0
                val localSel = selStart - baseOff
                if (isCursorMode && liveCx != null && liveCy != null && selStart >= 0 && selStart == selEnd && localSel >= 0) {
                    val adjacentAdvance = trackpadServo.recordHostAnchor(localSel, liveCx, liveCy)
                    if (adjacentAdvance != null) {
                        val (charOffset, advancePx) = adjacentAdvance
                        val hitChar = uiState.trackpadTextLayout?.lines
                            ?.asSequence()
                            ?.flatMap { it.chars.asSequence() }
                            ?.firstOrNull { it.offset == charOffset }
                            ?.char
                        if (hitChar != null) {
                            hostTextMetrics.recordCharacterBounds(
                                ch = hitChar,
                                actualWidthPx = advancePx,
                                paintWidthPx = trackpadMeasurePaint.measureText(hitChar.toString()),
                                lineHeightPx = effectiveLineH,
                            )
                        }
                    }
                }
                val shouldRefreshLayout = isCursorMode ||
                    uiState.trackpadTextLayout == null ||
                    lastTrackpadEdgeScrollDirY != 0
                val refreshedLayout = if (shouldRefreshLayout) {
                    buildLiveTrackpadTextLayout(
                        overrideFocusAbs = if (!isCursorMode) trackpadSelectionFocusAbs else null,
                        edgeScrollDirY = lastTrackpadEdgeScrollDirY,
                    )
                } else {
                    null
                }
                if (liveCx != null && liveCy != null) {
                    // CRITICAL: preserve initial trackpadCursorX/Y once anchored so live caret servo
                    // probes re-anchor the layout to 0.0px WITHOUT ever moving the user's pointer!
                    uiState = uiState.copy(
                        liveCursorX = liveCx,
                        liveCursorY = liveCy,
                        trackpadCursorX = uiState.trackpadCursorX ?: liveCx,
                        trackpadCursorY = uiState.trackpadCursorY ?: liveCy,
                        trackpadTextLayout = refreshedLayout ?: uiState.trackpadTextLayout,
                    )
                } else if (refreshedLayout != null) {
                    uiState = uiState.copy(trackpadTextLayout = refreshedLayout)
                }
            } else if (liveCx != null && liveCy != null &&
                (uiState.liveCursorX != liveCx || uiState.liveCursorY != liveCy)
            ) {
                uiState = uiState.copy(liveCursorX = liveCx, liveCursorY = liveCy)
            }

            // Refresh armed cursor-anchored `⬡` Honeycomb pill with fresh post-Tap-1 coordinates
            if (pendingCursorCatcherForTap && !uiState.reselectActive) {
                val (cx, cy) = resolveCursorAnchorInImeWindow()
                val lineH = if (cursorLineHeightPx > 0f) cursorLineHeightPx else cursorMeasuredLinePitchPx
                if (cx != null && cy != null &&
                    (uiState.cursorCatcherX != cx || uiState.cursorCatcherY != cy || uiState.cursorCatcherLineHeightPx != lineH)
                ) {
                    val existingLabel = uiState.cursorCatcherLabel
                    val freshTarget = if (existingLabel.isBlank()) {
                        val ic = currentInputConnection
                        val b = try { ic?.getTextBeforeCursor(32, 0)?.toString().orEmpty() } catch (_: Throwable) { "" }
                        val a = try { ic?.getTextAfterCursor(32, 0)?.toString().orEmpty() } catch (_: Throwable) { "" }
                        CursorReselectPillLayout.resolveTarget(b, a)
                    } else {
                        null
                    }
                    val resolvedLabel = existingLabel.ifBlank { freshTarget?.label.orEmpty() }
                    val resolvedLeft = if (existingLabel.isNotBlank()) uiState.cursorCatcherLeftLabel else freshTarget?.leftLabel.orEmpty()
                    val resolvedRight = if (existingLabel.isNotBlank()) uiState.cursorCatcherRightLabel else freshTarget?.rightLabel.orEmpty()
                    if (resolvedLabel.isNotEmpty()) {
                        uiState = uiState.copy(
                            cursorCatcherX = cx,
                            cursorCatcherY = cy,
                            cursorCatcherLabel = resolvedLabel,
                            cursorCatcherLeftLabel = resolvedLeft,
                            cursorCatcherRightLabel = resolvedRight,
                            cursorCatcherLineHeightPx = lineH,
                        )
                        window?.window?.decorView?.requestLayout()
                    }
                }
            }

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
        } else if (uiState.trackpadActive &&
            trackpadModeInternal != TrackpadInteractionMode.CURSOR &&
            lastTrackpadEdgeScrollDirY != 0 &&
            cursorVisibleLineBounds.isNotEmpty()
        ) {
            // During active range selection (`selStart != selEnd`), Android EditText reports
            // `insertionMarkerHorizontal = NaN` while STILL updating `visibleLineBounds` on scroll.
            // Rebuild the trackpad text layout anchored to the moving focus line so edge-scrolling
            // highlights and aiming stay in lockstep with the scrolled viewport!
            val refreshed = buildLiveTrackpadTextLayout(
                overrideFocusAbs = trackpadSelectionFocusAbs,
                edgeScrollDirY = lastTrackpadEdgeScrollDirY,
            )
            if (refreshed != null) {
                uiState = uiState.copy(trackpadTextLayout = refreshed)
            }
        }
    }

    /**
     * Finish the active composing span in place WITHOUT moving the user's cursor or bumping
     * `lastInternalEditAtMs` (so fast Tap-2 double-tap detection still works instantaneously),
     * while preserving the clause's Xiaohe/spatial history inside `committedHistory`!
     */
    private fun detachActiveComposingInPlace() {
        rescoreJob?.cancel()
        cancelActiveLocalOpenJev(liveOnly = true)
        val ic = currentInputConnection
        if (ic != null) {
            isApplyingEngineEdit = true
            try {
                // finishComposingText() clears the composing underline WITHOUT moving the cursor!
                ic.finishComposingText()
            } finally {
                isApplyingEngineEdit = false
            }
        }
        if (engine.isInitialized) {
            serviceScope.launch {
                val snap = engine.clearComposingKeepHistory()
                if (isOpenJevActive()) {
                    enqueueCommittedRescore(
                        snap.committedRescoreId,
                        snap.extraCommittedRescoreIds,
                        prioritize = false,
                    )
                }
            }
        }
        lastAppliedUncertainRanges = emptyList()
        uiState = uiState.copy(
            ghostKey = "",
            composingText = "",
            hasActiveClause = false,
            hasUncertain = false,
        )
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
        if (newSelStart >= 0) {
            latestKnownSelStart = newSelStart
            latestKnownSelEnd = newSelEnd
        }
        latestKnownCandidatesStart = candidatesStart
        latestKnownCandidatesEnd = candidatesEnd

        // While Spacebar trackpad is active, live caret servo probing intentionally moves the host
        // caret via ic.setSelection(); never let async selection callbacks arm tap catchers or open Honeycomb!
        if (uiState.trackpadActive) {
            if (newSelStart >= 0 && newSelStart == newSelEnd) {
                lastTextTapSelStart = newSelStart
            }
            return
        }

        val liveSelCount = if (newSelStart >= 0 && newSelEnd >= 0) {
            kotlin.math.abs(newSelEnd - newSelStart)
        } else {
            0
        }
        val nextHasSel = liveSelCount > 0
        if (uiState.hasTextSelection != nextHasSel || uiState.selectedCharCount != liveSelCount) {
            uiState = uiState.copy(
                hasTextSelection = nextHasSel,
                selectedCharCount = liveSelCount,
                shiftOnce = if (nextHasSel) false else uiState.shiftOnce,
            )
            if (nextHasSel) {
                modifierHold.reset()
            }
        }

        // Non-internal cursor move / selection change clears deferred swipe auto-space
        if (!isApplyingEngineEdit && (now - lastInternalEditAtMs) > 120L) {
            clearSwipeSpacingState()
            if (uiState.mode == ActivationMode.INACTIVE && !nextHasSel) {
                refreshAutoCapShiftIfNeeded()
            }
        }

        // If user moved cursor or selected text away from the end of active composing (e.g. tapped
        // earlier in text while an uncertain word still had an underline), finish composing in place
        // immediately so typing inserts right at the new cursor instead of jumping back to the end!
        if (SelectionTapGuard.shouldDetachActiveComposing(
                hasActiveClause = uiState.hasActiveClause,
                isApplyingEngineEdit = isApplyingEngineEdit,
                oldSelStart = oldSelStart,
                newSelStart = newSelStart,
                newSelEnd = newSelEnd,
                candidatesStart = candidatesStart,
                candidatesEnd = candidatesEnd,
                nowMs = now,
                inputStartedAtMs = inputStartedAtMs,
                lastInternalEditAtMs = lastInternalEditAtMs,
            )
        ) {
            detachActiveComposingInPlace()
        }

        val action = SelectionTapGuard.classifySelectionChange(
            modeActive = uiState.mode != ActivationMode.BYPASSED,
            engineReady = engine.isInitialized,
            isApplyingEngineEdit = isApplyingEngineEdit,
            oldSelStart = oldSelStart,
            oldSelEnd = oldSelEnd,
            newSelStart = newSelStart,
            newSelEnd = newSelEnd,
            nowMs = now,
            inputStartedAtMs = inputStartedAtMs,
            lastInternalEditAtMs = lastInternalEditAtMs,
            lastTapSelStart = lastTextTapSelStart,
            lastTapAtMs = lastTextTapAtMs,
        )

        if (OpenJevRescoreGuards.shouldCancelMidSentenceReconcileOnSelection(
                action = action,
                isApplyingEngineEdit = isApplyingEngineEdit,
                newSelStart = newSelStart,
                newSelEnd = newSelEnd,
                nowMs = now,
                lastInternalEditAtMs = lastInternalEditAtMs,
            )
        ) {
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
        }

        when (action) {
            SelectionTapAction.IGNORE -> {
                if (!hasValidCursorCoordinates() &&
                    uiState.mode == ActivationMode.ACTIVE &&
                    !uiState.reselectActive &&
                    newSelStart >= 0 &&
                    newSelStart == newSelEnd
                ) {
                    scheduleFallbackStripRefresh(delayMs = if (uiState.fallbackCandidateMode) 55L else 150L)
                }
                return
            }
            SelectionTapAction.SINGLE_TAP -> {
                // Single tap ONLY moves the cursor natively — NEVER pops up Honeycomb or system word selection!
                // Float a compact non-obstructing `⬡` micro-pill cleanly above the caret for 3.5s so tapping
                // (or press-and-dragging) it opens Honeycomb inside our IME window with 0% host UI conflict!
                // When the host editor does not supply CursorAnchorInfo coordinates (e.g. Antigravity),
                // automatically populate the non-modal horizontal fallback candidate bar instead.
                lastTextTapSelStart = newSelStart
                lastTextTapAtMs = now
                lastTapCandidatesStart = candidatesStart
                lastTapCandidatesEnd = candidatesEnd
                if (uiState.reselectActive) {
                    dismissReselectUiIfNeeded()
                }
                requestRichCursorUpdates()
                armCursorCatcher(durationMs = 3500L)
                if (!hasValidCursorCoordinates() && uiState.mode == ActivationMode.ACTIVE) {
                    scheduleFallbackStripRefresh(delayMs = if (uiState.fallbackCandidateMode) 55L else 150L)
                }
            }
            SelectionTapAction.DOUBLE_TAP_COLLAPSED -> {
                // Fallback when Tap 2 landed outside the catcher (or no CursorAnchorInfo):
                // 1) If caret sits right before whitespace/punctuation/end -> fall back to char on left.
                // 2) If active composing has an `uncertain` char immediately on the LEFT of caret
                //    while the RIGHT char is NOT uncertain (classic "tapped right half of wrong char"),
                //    shift left by 1 so double-tap edits the uncertain char instead of the next char!
                val afterCh = currentInputConnection?.getTextAfterCursor(1, 0)?.toString()?.firstOrNull()
                val boundaryFallback = afterCh == null ||
                    afterCh.isWhitespace() ||
                    !afterCh.isLetterOrDigit()
                var doubleTapSelStart = newSelStart
                if (!boundaryFallback &&
                    candidatesStart >= 0 &&
                    candidatesEnd > candidatesStart &&
                    newSelStart in (candidatesStart + 1)..candidatesEnd &&
                    lastAppliedUncertainRanges.isNotEmpty()
                ) {
                    val localPos = newSelStart - candidatesStart
                    val leftIsUncertain = lastAppliedUncertainRanges.any { range -> (localPos - 1) in range }
                    val rightIsUncertain = lastAppliedUncertainRanges.any { range -> localPos in range }
                    if (leftIsUncertain && !rightIsUncertain) {
                        val ic = currentInputConnection
                        if (ic != null) {
                            isApplyingEngineEdit = true
                            lastInternalEditAtMs = SystemClock.uptimeMillis()
                            try {
                                ic.setSelection(newSelStart - 1, newSelStart - 1)
                                doubleTapSelStart = newSelStart - 1
                            } finally {
                                lastInternalEditAtMs = SystemClock.uptimeMillis()
                                isApplyingEngineEdit = false
                            }
                        }
                    }
                }
                openHoneycombAtCurrentCursor(
                    allowEndFallback = boundaryFallback,
                    knownSelStart = doubleTapSelStart,
                    knownCandidatesStart = candidatesStart,
                    knownCandidatesEnd = candidatesEnd,
                )
            }
            SelectionTapAction.DOUBLE_TAP_WORD_SELECTED -> {
                // Fallback when host EditText converted a fast double-tap into word selection:
                // collapse selection back to the tapped char so copy/paste bar hides, then open Honeycomb!
                // If Tap 1 hit the right half of the word's final character, lastTextTapSelStart == newSelEnd -> pick newSelEnd - 1!
                val targetPos = when {
                    lastTextTapSelStart in newSelStart until newSelEnd -> lastTextTapSelStart
                    lastTextTapSelStart == newSelEnd && newSelEnd > newSelStart -> newSelEnd - 1
                    else -> newSelStart
                }
                val ic = currentInputConnection
                if (ic != null) {
                    isApplyingEngineEdit = true
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    try {
                        ic.setSelection(targetPos, targetPos)
                    } finally {
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        isApplyingEngineEdit = false
                    }
                }
                openHoneycombAtCurrentCursor(
                    allowEndFallback = true,
                    knownSelStart = targetPos,
                    knownCandidatesStart = candidatesStart,
                    knownCandidatesEnd = candidatesEnd,
                )
            }
        }
    }

    @Suppress("DEPRECATION", "OVERRIDE_DEPRECATION")
    override fun onViewClicked(focusChanged: Boolean) {
        super.onViewClicked(focusChanged)
        armCatcherForSamePositionTap(focusChanged = focusChanged)
    }

    override fun onShowInputRequested(flags: Int, configChange: Boolean): Boolean {
        val shouldShow = super.onShowInputRequested(flags, configChange)
        // WebViews / Chrome / Compose custom editors often skip the deprecated onViewClicked()
        // callback on same-position taps, but still invoke IMM.showSoftInput() when the user taps
        // an already-focused input while the IME is visible. Use focusChanged = true so field
        // switches within START_INPUT_GRACE_MS never spuriously arm the pill.
        if (!configChange && isInputViewShown) {
            armCatcherForSamePositionTap(focusChanged = true)
        }
        return shouldShow
    }

    private fun armCatcherForSamePositionTap(focusChanged: Boolean) {
        val now = SystemClock.uptimeMillis()
        val hasSelectedText = try {
            !currentInputConnection?.getSelectedText(0).isNullOrEmpty()
        } catch (_: Throwable) {
            false
        }
        if (!SelectionTapGuard.shouldArmCatcherOnViewClick(
                modeActive = uiState.mode != ActivationMode.BYPASSED,
                engineReady = engine.isInitialized,
                isApplyingEngineEdit = isApplyingEngineEdit,
                trackpadActive = uiState.trackpadActive,
                reselectActive = uiState.reselectActive,
                hasSelectedText = hasSelectedText,
                focusChanged = focusChanged,
                nowMs = now,
                inputStartedAtMs = inputStartedAtMs,
            )
        ) {
            return
        }
        // NOTE: Do NOT mutate lastTextTapSelStart / lastTextTapAtMs here!
        // When a single tap moves the cursor, Android fires both onViewClicked/onShowInputRequested
        // and onUpdateSelection() within a few ms; touching lastTextTap* here would cause
        // onUpdateSelection() to misclassify that single tap as DOUBLE_TAP_COLLAPSED.
        requestRichCursorUpdates()
        armCursorCatcher(durationMs = 3500L)
        if (!hasValidCursorCoordinates() && uiState.mode == ActivationMode.ACTIVE) {
            scheduleFallbackStripRefresh(delayMs = if (uiState.fallbackCandidateMode) 55L else 150L)
        }
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        OpenJevLocalEngine.cancelIdleUnload()
        inputStartedAtMs = SystemClock.uptimeMillis()
        latestKnownSelStart = attribute?.initialSelStart ?: -1
        latestKnownSelEnd = attribute?.initialSelEnd ?: -1
        latestKnownCandidatesStart = -1
        latestKnownCandidatesEnd = -1
        val fieldKey = "${attribute?.packageName}:${attribute?.fieldId}:${attribute?.inputType}"
        val sameFieldRestart = restarting && fieldKey == lastInputFieldKey
        val preserveActiveModifierHold = sameFieldRestart &&
            (modifierHold.isLayerHeld || modifierHold.isShiftHeld)
        if (!preserveActiveModifierHold) {
            modifierHold.reset()
        }
        selectionReselectJob?.cancel()
        midSentenceReconcileJob?.cancel()
        midSentencePreBefore = null
        committedRescoreJob?.cancel()
        pendingCommittedRescoreIds.clear()
        letterDrainJob?.cancel()
        swipeCommitJob?.cancel()
        pendingLetters.clear()
        clearSwipeSpacingState()
        fallbackStripJob?.cancel()
        cursorCoordsMissingProbeJob?.cancel()
        cachedClauseLeftContext = null
        disarmTapCatchers(clearLastTap = true)
        honeycombFollowsCursor = false
        val pkgName = attribute?.packageName
        val sameAppAsLast = lastInputPackageName != null && pkgName == lastInputPackageName
        lastInputPackageName = pkgName
        currentEditorInfo = attribute
        currentPackageName = pkgName
        if (!sameFieldRestart) {
            hostTextMetrics.reset()
            kvPrefixTracker.reset()
            lastInputFieldKey = fieldKey
        }
        cursorScreenX = null
        cursorScreenY = null
        cursorLineHeightPx = 0f
        cursorVisibleLineBounds = emptyList()
        cursorEditorBoundsScreen = null
        cursorEditorTextSizePx = 0f
        cursorEditorLetterSpacing = 0f
        cursorEditorTextScaleX = 1f
        cursorEditorTextStyle = Typeface.NORMAL
        cursorEditorFontWeight = -1
        cursorEditorFontFamily = null
        cursorMeasuredLinePitchPx = 0f
        cursorCharWidthScale = 0f
        lastCursorAnchorSelStart = -1
        hostRangeGestureUnsupportedForEditor = false
        trackpadLockedLineY = null
        lastTrackpadMoveWasHorizontal = false
        lastHorizontalDir = 0
        softWrapBlockedDir = 0
        softWrapBounceRemaining = 0
        recentWordTaps.clear()
        lastResolvedRaw = null
        lastAppliedUncertainRanges = emptyList()

        requestRichCursorUpdates()
        scheduleCursorCoordsMissingProbe(delayMs = 260L)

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
        val curSystemDark =
            (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        configureNavigationBarAppearance(resources.configuration, configureEdgeToEdge = false)
        uiState = uiState.copy(
            mode = mode,
            layer = if (preserveActiveModifierHold && modifierHold.isLayerHeld) uiState.layer else KeyboardLayer.ALPHA,
            shiftOnce = if (preserveActiveModifierHold && modifierHold.isShiftHeld) uiState.shiftOnce else false,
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
            trackpadActive = false,
            trackpadMode = TrackpadInteractionMode.CURSOR,
            trackpadSelectionAnchorAbs = null,
            trackpadSelectionFocusAbs = null,
            hasTextSelection = latestKnownSelStart >= 0 && latestKnownSelEnd >= 0 && latestKnownSelStart != latestKnownSelEnd,
            selectedCharCount = if (latestKnownSelStart >= 0 && latestKnownSelEnd >= 0) {
                kotlin.math.abs(latestKnownSelEnd - latestKnownSelStart)
            } else {
                0
            },
            liveCursorX = null,
            liveCursorY = null,
            trackpadCursorX = null,
            trackpadCursorY = null,
            trackpadTextLayout = null,
            enterAction = enterAction,
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = schemeOpt.shortName,
            usesSemicolon = schemeOpt.usesSemicolon,
            keyHints = if (schemeOpt.isQuanpin) emptyMap() else uiState.keyHints,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
            splitFloatingAsSingle = settings.splitFloatingAsSingle,
            compactFloatingAsSplit = settings.compactFloatingAsSplit,
            floatingCompactLayout = if (prefs.hasSavedFloatingLayout(isSplit = false)) {
                prefs.loadFloatingLayout(isSplit = false)
            } else {
                FloatingKeyboardLayout.defaultCompactForScreen(resources.configuration.screenWidthDp)
            },
            floatingSplitLayout = prefs.loadFloatingLayout(isSplit = true),
            dockedSplitLayout = prefs.loadDockedSplitLayout(),
            isManipulatingFloatingKeyboard = false,
            themeConfig = settings.themeConfig,
            systemDarkTheme = curSystemDark,
        )

        val editorAutoCapAllowed = EnglishAutoCap.isAutoCapAllowedForEditor(attribute?.inputType ?: 0)
        serviceScope.launch {
            if (engine.isInitialized) {
                engine.updateSettings(
                    settings = settings,
                    pageSummary = currentPackageName ?: "Android",
                    autoCapAllowed = editorAutoCapAllowed,
                )
                if (sameAppAsLast) {
                    // Preserve committedHistory within the same app so exact typed raw syllables
                    // (e.g. `xk` = xing, never falling back to `hang`), userLocked pins, and
                    // swiped word alternatives survive Google Search / Chrome input restarts!
                    engine.clearComposingKeepHistory()
                } else {
                    engine.reset()
                }
                val meta = engine.getSchemeMeta(settings.inputScheme)
                if (meta != null) {
                    uiState = uiState.copy(
                        schemeShortName = meta.shortName,
                        usesSemicolon = meta.usesSemicolon,
                        keyHints = if (meta.id == ShuangpinSchemeOption.QUANPIN.id) {
                            emptyMap()
                        } else {
                            meta.keyHints.takeIf { it.isNotEmpty() } ?: uiState.keyHints
                        },
                    )
                }
            }
            refreshOpenJevHealth()
        }
    }

    override fun onStartInputView(info: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(info, restarting)
        OpenJevLocalEngine.cancelIdleUnload()
        if (lifecycleRegistry.currentState != Lifecycle.State.RESUMED) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
        }
        clearTransientOverlaysForWindowChange()
        reloadSettingsIfChanged()
        refreshEffectiveHapticEnabled()
        refreshAutoCapShiftIfNeeded()
        warmUpLocalModelIfReady()
        requestRichCursorUpdates()
        scheduleCursorCoordsMissingProbe(delayMs = 260L)
        window?.window?.decorView?.requestLayout()
    }

    override fun onWindowShown() {
        super.onWindowShown()
        OpenJevLocalEngine.cancelIdleUnload()
        if (lifecycleRegistry.currentState != Lifecycle.State.RESUMED) {
            lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)
        }
        requestRichCursorUpdates()
        window?.window?.decorView?.requestLayout()
    }

    override fun onWindowHidden() {
        super.onWindowHidden()
        clearTransientOverlaysForWindowChange()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        super.onFinishInputView(finishingInput)
        clearTransientOverlaysForWindowChange()
        OpenJevLocalEngine.scheduleIdleUnload()
    }

    /**
     * Reset transient overlays, catchers, trackpad state, and touchable insets whenever the IME
     * window hides or re-opens (e.g. after Android's system spell-checker popup temporarily takes
     * focus), ensuring keyboard touches are 100% responsive immediately on return!
     */
    private fun clearTransientOverlaysForWindowChange() {
        rescoreJob?.cancel()
        quanpinGhostSettleJob?.cancel()
        selectionReselectJob?.cancel()
        trackpadLayoutJob?.cancel()
        trackpadLandJob?.cancel()
        letterDrainJob?.cancel()
        swipeCommitJob?.cancel()
        pendingLetters.clear()
        clearSwipeSpacingState()
        fallbackStripJob?.cancel()
        cursorCoordsMissingProbeJob?.cancel()
        cachedClauseLeftContext = null
        disarmTapCatchers(clearLastTap = true)
        honeycombFollowsCursor = false
        trackpadLockedLineY = null
        lastTrackpadMoveWasHorizontal = false
        lastHorizontalDir = 0
        softWrapBlockedDir = 0
        softWrapBounceRemaining = 0
        val needsUiReset = uiState.reselectActive ||
            uiState.trackpadActive ||
            uiState.isManipulatingFloatingKeyboard ||
            uiState.trackpadTextLayout != null ||
            uiState.trackpadCursorX != null ||
            uiState.trackpadCursorY != null ||
            uiState.voiceStage != VoiceDictationStage.IDLE
        if (uiState.voiceStage != VoiceDictationStage.IDLE) {
            voiceFinishJob?.cancel()
            cancelInFlightVoiceChunks()
            voiceRecognizer?.cancel()
            pcmWavRecorder?.cancel()
            setVoiceKeepScreenOn(false)
        }
        if (needsUiReset) {
            uiState = uiState.copy(
                reselectActive = false,
                reselectCenterText = "",
                reselectOptions = emptyList(),
                hoveredCandidateIndex = null,
                honeycombAnchorX = null,
                honeycombAnchorY = null,
                trackpadActive = false,
                trackpadCursorX = null,
                trackpadCursorY = null,
                trackpadTextLayout = null,
                isManipulatingFloatingKeyboard = false,
                voiceStage = VoiceDictationStage.IDLE,
                voiceCancelHovered = false,
                voiceTranscript = "",
                voiceAudioLevel = 0f,
            )
            window?.window?.decorView?.requestLayout()
        }
    }

    private fun cancelActiveLocalOpenJev(liveOnly: Boolean) {
        if (settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL) {
            if (liveOnly) OpenJevLocalEngine.cancelLiveInFlight()
            else OpenJevLocalEngine.cancelInFlight()
        }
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
            if (settings.autoUpdateHotwords && engine.isInitialized) {
                applyCachedTrendingHotwordsAndSyncIfDue()
            }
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
            latest.splitFloatingAsSingle != settings.splitFloatingAsSingle ||
            latest.compactFloatingAsSplit != settings.compactFloatingAsSplit ||
            latest.splitMode != settings.splitMode
        val themeChanged = latest.themeConfig != settings.themeConfig
        settings = latest
        val schemeOpt = ShuangpinSchemeOption.fromId(settings.inputScheme)
        val curSystemDark =
            (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES
        uiState = uiState.copy(
            showXiaoheHints = settings.showXiaoheHints,
            schemeShortName = schemeOpt.shortName,
            usesSemicolon = schemeOpt.usesSemicolon,
            keyHints = if (schemeOpt.isQuanpin) emptyMap() else uiState.keyHints,
            splitMode = settings.splitMode,
            floatingKeyboard = settings.floatingKeyboard,
            splitFloatingKeyboard = settings.splitFloatingKeyboard,
            splitFloatingAsSingle = settings.splitFloatingAsSingle,
            compactFloatingAsSplit = settings.compactFloatingAsSplit,
            effectiveHapticEnabled = settings.hapticEnabled && !VoidKeyHaptics.isSystemDndOrSleepActive(this),
            trackpadHapticEnabled = HapticPolicy.shouldEmitTrackpadHaptic(settings.hapticEnabled),
            forceTouchCalibration = settings.forceTouchCalibration,
            themeConfig = settings.themeConfig,
            systemDarkTheme = curSystemDark,
        )
        if (themeChanged) {
            configureNavigationBarAppearance(resources.configuration, configureEdgeToEdge = false)
        }
        if (layoutChanged) {
            floatingTouchableRects = emptyList()
            window?.window?.decorView?.requestLayout()
        }

        val editorAutoCapAllowed = EnglishAutoCap.isAutoCapAllowedForEditor(currentEditorInfo?.inputType ?: 0)
        serviceScope.launch {
            if (engine.isInitialized) {
                engine.updateSettings(
                    settings = settings,
                    pageSummary = currentPackageName ?: "Android",
                    autoCapAllowed = editorAutoCapAllowed,
                )
                val meta = engine.getSchemeMeta(settings.inputScheme)
                if (meta != null) {
                    uiState = uiState.copy(
                        schemeShortName = meta.shortName,
                        usesSemicolon = meta.usesSemicolon,
                        keyHints = if (meta.id == ShuangpinSchemeOption.QUANPIN.id) {
                            emptyMap()
                        } else {
                            meta.keyHints.takeIf { it.isNotEmpty() } ?: uiState.keyHints
                        },
                    )
                }
            }
            refreshOpenJevHealth()
            applyCachedTrendingHotwordsAndSyncIfDue()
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
        modifierHold.reset()
        rescoreJob?.cancel()
        quanpinGhostSettleJob?.cancel()
        midSentenceReconcileJob?.cancel()
        midSentencePreBefore = null
        committedRescoreJob?.cancel()
        pendingCommittedRescoreIds.clear()
        selectionReselectJob?.cancel()
        letterDrainJob?.cancel()
        pendingLetters.clear()
        fallbackStripJob?.cancel()
        cursorCoordsMissingProbeJob?.cancel()
        cachedClauseLeftContext = null
        disarmTapCatchers(clearLastTap = true)
        honeycombFollowsCursor = false
        trackpadLayoutJob?.cancel()
        trackpadLandJob?.cancel()
        cursorVisibleLineBounds = emptyList()
        cursorEditorBoundsScreen = null
        cursorEditorTextSizePx = 0f
        cursorEditorLetterSpacing = 0f
        cursorEditorTextScaleX = 1f
        cursorEditorTextStyle = Typeface.NORMAL
        cursorEditorFontWeight = -1
        cursorEditorFontFamily = null
        cursorMeasuredLinePitchPx = 0f
        cursorCharWidthScale = 0f
        lastCursorAnchorSelStart = -1
        hostTextMetrics.reset()
        kvPrefixTracker.reset()
        lastInputFieldKey = null
        trackpadLockedLineY = null
        lastTrackpadMoveWasHorizontal = false
        lastHorizontalDir = 0
        softWrapBlockedDir = 0
        softWrapBounceRemaining = 0
        lastAppliedUncertainRanges = emptyList()
        OpenJevLocalEngine.cancelInFlight()
        flushSpatialCalibration()
        serviceScope.launch {
            if (engine.isInitialized) {
                // Keep committedHistory across transient IME disconnects; onStartInput() calls
                // engine.reset() whenever the user switches to a different app.
                engine.clearComposingKeepHistory()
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
            trackpadActive = false,
            trackpadMode = TrackpadInteractionMode.CURSOR,
            trackpadSelectionAnchorAbs = null,
            trackpadSelectionFocusAbs = null,
            hasTextSelection = false,
            selectedCharCount = 0,
            liveCursorX = null,
            liveCursorY = null,
            trackpadCursorX = null,
            trackpadCursorY = null,
            trackpadTextLayout = null,
            cursorCatcherX = null,
            cursorCatcherY = null,
            cursorCatcherLabel = "",
            cursorCatcherLeftLabel = "",
            cursorCatcherRightLabel = "",
            cursorCatcherLineHeightPx = 0f,
            fallbackCandidateMode = false,
            fallbackStripActive = false,
            fallbackStripCenterText = "",
            fallbackStripOptions = emptyList(),
            fallbackWholeSpanEnIndex = null,
            fallbackWholeSpanEnText = null,
            fallbackWholeSpanAltEnIndex = null,
            fallbackWholeSpanAltEnText = null,
        )
    }

    override fun onDestroy() {
        unregisterDndHapticReceiver()
        prefs.unregisterChangeListener(prefsChangeListener)
        voiceFinishJob?.cancel()
        voiceRecognizer?.cancel()
        voiceRecognizer = null
        cancelInFlightVoiceChunks()
        pcmWavRecorder?.cancel()
        pcmWavRecorder = null
        rescoreJob?.cancel()
        quanpinGhostSettleJob?.cancel()
        midSentenceReconcileJob?.cancel()
        midSentencePreBefore = null
        committedRescoreJob?.cancel()
        selectionReselectJob?.cancel()
        cursorCatcherDisarmJob?.cancel()
        trackpadLayoutJob?.cancel()
        trackpadLandJob?.cancel()
        letterDrainJob?.cancel()
        swipeCommitJob?.cancel()
        pendingLetters.clear()
        clearSwipeSpacingState()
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
            keyboardCallbacks.onBackspace(isRepeat = event.repeatCount > 0)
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
        val displayed = uiState.composingText + uiState.ghostKey
        val raw = ic.getTextBeforeCursor(720 + displayed.length, 0)?.toString().orEmpty()
        return kvPrefixTracker.stabilize(raw, displayed, maxChars = 240, strideChars = 120)
    }

    private fun getCachedOrLiveLeftContext(): String {
        if (uiState.hasActiveClause) {
            val cached = cachedClauseLeftContext
            if (cached != null) return cached
        }
        val fresh = getLeftContext()
        cachedClauseLeftContext = fresh
        return fresh
    }

    private fun getSameLineAfterContext(ic: InputConnection?): String {
        val raw = ic?.getTextAfterCursor(160, 0)?.toString().orEmpty()
        if (raw.isEmpty()) return ""
        val norm = raw.replace('\u00A0', ' ')
        val nl = norm.indexOf('\n')
        val line = if (nl >= 0) norm.substring(0, nl) else norm
        return if (line.isBlank()) "" else line
    }

    private fun hasSameSentenceAfterCjk(ic: InputConnection?): Boolean {
        val line = getSameLineAfterContext(ic)
        if (line.isEmpty()) return false
        val stopIdx = line.indexOfAny(charArrayOf('.', '。', '!', '！', '?', '？'))
        val sentencePart = if (stopIdx >= 0) line.substring(0, stopIdx) else line
        return sentencePart.any { ch -> ch in '\u4e00'..'\u9fff' }
    }

    private fun enqueueCommittedRescore(
        historyId: Int?,
        extraIds: List<Int> = emptyList(),
        prioritize: Boolean = false,
    ) {
        if (!isOpenJevActive()) return
        if (historyId != null) {
            scheduleCommittedOpenJevRescore(historyId, prioritize = prioritize)
        }
        for (extraId in extraIds) {
            if (extraId > 0 && extraId != historyId) {
                scheduleCommittedOpenJevRescore(extraId, prioritize = false)
            }
        }
    }

    /** Commit the active composing clause in place and queue any pending OpenJev re-score. */
    private fun clearSwipeSpacingState() {
        pendingAutoSpaceAfterSwipe = false
        lastCommittedTextTail = ""
        lastCommittedTailAtMs = 0L
    }

    private fun isEffectiveAutoCapEnabled(): Boolean =
        settings.autoCapitalize && EnglishAutoCap.isAutoCapAllowedForEditor(currentEditorInfo?.inputType ?: 0)

    /**
     * Automatically arm Shift-once at sentence starts in pure English (`EN`) mode (never in
     * `ACTIVE` Chinese/mixed mode, where explicit Shift forces English and would hijack Xiaohe).
     */
    private fun refreshAutoCapShiftIfNeeded(explicitBefore: String? = null) {
        if (uiState.mode != ActivationMode.INACTIVE) return
        if (uiState.hasTextSelection || uiState.layer != KeyboardLayer.ALPHA) return
        if (!isEffectiveAutoCapEnabled()) return
        val before = explicitBefore ?: try {
            currentInputConnection?.getTextBeforeCursor(24, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val shouldShift = EnglishAutoCap.isAtSentenceStart(before)
        if (shouldShift && !uiState.shiftOnce) {
            uiState = uiState.copy(shiftOnce = true)
        }
    }

    /**
     * In pure English (`EN`) mode, atomically capitalize standalone lowercase `'i'` to `'I'`
     * when the user finishes it with space, newline, or English punctuation.
     */
    private fun commitStandaloneIWithBoundaryIfNeeded(ic: InputConnection, boundary: String): Boolean {
        if (!isEffectiveAutoCapEnabled()) return false
        val before = try {
            ic.getTextBeforeCursor(6, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        if (!EnglishAutoCap.shouldAutoCapStandaloneI(before, boundary)) return false
        isApplyingEngineEdit = true
        lastInternalEditAtMs = SystemClock.uptimeMillis()
        try {
            ic.beginBatchEdit()
            ic.deleteSurroundingText(1, 0)
            ic.commitText("I$boundary", 1)
            ic.endBatchEdit()
        } finally {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            isApplyingEngineEdit = false
        }
        return true
    }

    private suspend fun commitActiveClauseAndEnqueueRescore(): Boolean {
        if (!uiState.hasActiveClause || !engine.isInitialized) return false
        val trailingCtx = getSameLineAfterContext(currentInputConnection)
        val committed = engine.commit(preserveSpace = false, trailingContext = trailingCtx)
        val committedText = committed.commitText.orEmpty()
        if (committedText.isNotEmpty()) {
            lastCommittedTextTail = committedText.takeLast(16)
            lastCommittedTailAtMs = SystemClock.uptimeMillis()
        }
        applySnapshotToInputConnection(committed, allowRescore = false)
        enqueueCommittedRescore(
            committed.committedRescoreId,
            committed.extraCommittedRescoreIds,
            prioritize = false,
        )
        return true
    }

    private fun buildComposingSpannable(
        composingText: String,
        ghostKey: String,
        uncertainRanges: List<IntRange>,
    ): SpannableString {
        val fullText = composingText + ghostKey
        val spannable = SpannableString(fullText)
        for (range in uncertainRanges) {
            val s = range.first.coerceIn(0, composingText.length)
            val e = (range.last + 1).coerceIn(s, composingText.length)
            if (e > s) {
                spannable.setSpan(
                    UnderlineSpan(),
                    s,
                    e,
                    Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                )
            }
        }
        if (ghostKey.isNotEmpty()) {
            val gStart = composingText.length
            val gEnd = fullText.length
            if (gEnd > gStart) {
                // Muted neutral gray reads cleanly on both light & dark editors (and still renders
                // as a crisp visible letter even in host apps that strip color spans).
                spannable.setSpan(
                    ForegroundColorSpan(0xA6808080.toInt()),
                    gStart,
                    gEnd,
                    Spanned.SPAN_EXCLUSIVE_EXCLUSIVE,
                )
            }
        }
        return spannable
    }

    private fun isOpenJevActive(): Boolean = when (settings.openjevMode) {
        VoidInputPrefs.OPENJEV_MODE_LOCAL ->
            OpenJevNative.isAvailable && LocalModelManager.resolveActiveModelFile(this, settings) != null
        VoidInputPrefs.OPENJEV_MODE_REMOTE -> settings.openjevUrl.isNotBlank()
        else -> false
    }

    private fun activeOpenJevModelName(): String {
        return when (settings.openjevMode) {
            VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
                if (settings.localModelId == LocalModelManager.CUSTOM_MODEL_ID) {
                    File(settings.localModelPath).name.ifBlank { "local-gguf" }
                } else {
                    settings.localModelId
                }
            }
            else -> settings.openjevModel
        }
    }

    private fun refreshOpenJevHealth() {
        when (settings.openjevMode) {
            VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
                val modelFile = LocalModelManager.resolveActiveModelFile(this, settings)
                val localReady = OpenJevNative.isAvailable && modelFile != null
                val wasReady = uiState.openjevConnected
                uiState = uiState.copy(openjevConnected = localReady)
                if (OpenJevNative.isAvailable && modelFile != null) {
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

    private fun maybeRecordCorrectionLog(rawJson: String?) {
        if (rawJson.isNullOrBlank()) return
        if (!settings.logCorrections) return
        if (uiState.mode == ActivationMode.BYPASSED) return
        val editorType = currentEditorInfo?.inputType ?: 0
        val variation = editorType and InputType.TYPE_MASK_VARIATION
        if (variation == InputType.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
            variation == InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD ||
            (editorType and InputType.TYPE_MASK_CLASS) == InputType.TYPE_CLASS_NUMBER
        ) {
            return
        }
        val mode = settings.openjevMode
        val logFile = CorrectionLogStorage.resolveFile(applicationContext)
        serviceScope.launch(Dispatchers.IO) {
            CorrectionLogStorage.appendEntry(
                file = logFile,
                rawJson = rawJson,
                openjevMode = mode,
            )
        }
    }

    private fun applySnapshotToInputConnection(
        snap: EngineSnapshot,
        overrideAnchorX: Float? = null,
        overrideAnchorY: Float? = null,
        preserveAnchor: Boolean = false,
        allowRescore: Boolean = true,
        immediateRescore: Boolean = false,
    ) {
        maybeRecordCorrectionLog(snap.correctionLogEntry)
        val ic = currentInputConnection
        val prevDisplayed = uiState.composingText + uiState.ghostKey
        val nextDisplayed = snap.composingText + snap.ghostKey
        val hadDisplayedComposing = prevDisplayed.isNotEmpty()
        val committedEdit = snap.committedEdit
        val commitText = snap.commitText
        val composingChanged =
            nextDisplayed != prevDisplayed ||
                snap.uncertainRanges != lastAppliedUncertainRanges
        val shouldSetComposing =
            nextDisplayed.isNotEmpty() &&
                (composingChanged || committedEdit != null || commitText != null)
        val shouldClearComposing =
            hadDisplayedComposing &&
                nextDisplayed.isEmpty() &&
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
                    if (committedEdit.insertAfterText.isNotEmpty()) {
                        ic.commitText(committedEdit.insertAfterText, 0)
                    }
                }
                if (commitText != null) {
                    ic.commitText(commitText, 1)
                }
                if (shouldSetComposing) {
                    val spannable = buildComposingSpannable(
                        composingText = snap.composingText,
                        ghostKey = snap.ghostKey,
                        uncertainRanges = snap.uncertainRanges,
                    )
                    ic.setComposingText(spannable, 1)
                    lastAppliedUncertainRanges = snap.uncertainRanges
                } else if (shouldClearComposing) {
                    ic.setComposingText("", 1)
                    lastAppliedUncertainRanges = emptyList()
                } else if (nextDisplayed.isEmpty()) {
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

        // In coordinate-less fallback mode (e.g. Antigravity), keep the passive top candidate bar
        // live-synced with the current cursor/composing word without blocking typing!
        if (snap.reselectActive) {
            clearFallbackStripUi(keepMode = true)
        } else if (uiState.fallbackCandidateMode && !hasValidCursorCoordinates() && uiState.mode == ActivationMode.ACTIVE) {
            scheduleFallbackStripRefresh(delayMs = 90L)
        }

        // Quanpin auto-settle: when an extendable complete syllable (e.g. `ni`, `gu`) sits in
        // `ghostKey` and the user pauses for 450ms, settle it into composing Chinese automatically.
        quanpinGhostSettleJob?.cancel()
        if (settings.inputScheme == ShuangpinSchemeOption.QUANPIN.id &&
            snap.ghostKey.isNotEmpty() &&
            !snap.reselectActive &&
            uiState.mode == ActivationMode.ACTIVE
        ) {
            quanpinGhostSettleJob = serviceScope.launch {
                delay(450L)
                if (!isActive ||
                    settings.inputScheme != ShuangpinSchemeOption.QUANPIN.id ||
                    uiState.ghostKey.isEmpty() ||
                    uiState.reselectActive ||
                    pendingLetters.isNotEmpty() ||
                    !engine.isInitialized
                ) {
                    return@launch
                }
                val settled = engine.settleQuanpinGhostKey(
                    leftContext = getCachedOrLiveLeftContext(),
                    trailingContext = getSameLineAfterContext(currentInputConnection),
                )
                if (settled.handled) {
                    applySnapshotToInputConnection(settled)
                }
            }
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
        val extraCommittedIds = snap.extraCommittedRescoreIds
        val hadMidSentenceCommit =
            allowRescore &&
                !snap.commitText.isNullOrEmpty() &&
                snap.committedEdit == null &&
                isOpenJevActive() &&
                hasSameSentenceAfterCjk(ic)
        if (hadMidSentenceCommit && ic != null && engine.isInitialized) {
            rescoreJob?.cancel()
            val postBefore = ic.getTextBeforeCursor(240, 0)?.toString().orEmpty()
            val postAfter = ic.getTextAfterCursor(240, 0)?.toString().orEmpty()
            serviceScope.launch {
                val reconciled = engine.reconcileMidSentenceWindow(postBefore, postAfter)
                val (targetId, mergedExtras) = OpenJevRescoreGuards.resolveMidSentenceCommitRescoreQueue(
                    snapCommittedId = committedRescoreId,
                    snapExtraIds = extraCommittedIds,
                    reconciled = reconciled,
                )
                enqueueCommittedRescore(targetId, mergedExtras, prioritize = immediateRescore)
            }
        } else if (allowRescore && (committedRescoreId != null || extraCommittedIds.isNotEmpty()) && isOpenJevActive()) {
            rescoreJob?.cancel()
            enqueueCommittedRescore(committedRescoreId, extraCommittedIds, prioritize = immediateRescore)
        } else if (allowRescore && snap.needsRescore && isOpenJevActive() && snap.composingText.isNotEmpty() && !snap.reselectActive) {
            scheduleOpenJevRescore(snap.revision, immediate = immediateRescore)
        } else if (allowRescore) {
            rescoreJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
        }
    }

    private fun scheduleOpenJevRescore(targetRevision: Int, immediate: Boolean = false) {
        rescoreJob?.cancel()
        cancelActiveLocalOpenJev(liveOnly = true)
        rescoreJob = serviceScope.launch {
            val debounceMs = when {
                immediate -> 30L
                settings.openjevMode == VoidInputPrefs.OPENJEV_MODE_LOCAL && OpenJevLocalEngine.isModelLoaded() -> 190L
                else -> 320L
            }
            delay(debounceMs)
            if (!isActive || !engine.isInitialized || uiState.reselectActive || pendingLetters.isNotEmpty()) return@launch
            val leftCtx = getCachedOrLiveLeftContext()
            val trailingCtx = getSameLineAfterContext(currentInputConnection)
            val appLabel = currentPackageName ?: "Android"
            val modelLabel = activeOpenJevModelName()
            var pending = engine.buildOpenJevRequest(leftCtx, appLabel, modelLabel, trailingCtx)
            if (pending == null) {
                val fallback = engine.rescoreOffline(leftCtx, appLabel, targetRevision)
                if (fallback != null) {
                    applySnapshotToInputConnection(fallback, allowRescore = false)
                }
                return@launch
            }
            if (pending.revision != targetRevision || pendingLetters.isNotEmpty()) return@launch

            var pass = 0
            while (pending != null && pass < 8 && OpenJevRescoreGuards.shouldContinueLiveRescore(isActive, uiState.reselectActive, pendingLetters.isNotEmpty())) {
                if (pending.revision != targetRevision) return@launch
                val rawResp: String? = runOpenJevScore(pending.bodyJson, isCommitted = false)
                if (!OpenJevRescoreGuards.shouldContinueLiveRescore(isActive, uiState.reselectActive, pendingLetters.isNotEmpty())) return@launch

                val patched = if (rawResp != null) {
                    engine.applyOpenJevResponse(pending.revision, rawResp)
                } else if (pass == 0) {
                    engine.rescoreOffline(leftCtx, appLabel, pending.revision)
                } else {
                    null
                }
                if (patched == null) break
                applySnapshotToInputConnection(patched, allowRescore = false)
                if (!patched.hasMorePasses) break
                pass++
                val nextTrailing = getSameLineAfterContext(currentInputConnection)
                pending = engine.buildNextOpenJevRequest(targetRevision, leftCtx, appLabel, modelLabel, nextTrailing)
            }
        }
    }

    /**
     * Post-commit & post-selection OpenJev fixpoint rescoring (FIFO queue):
     * Never cancels Clause 1 when the user immediately types Space + English ("jev ") or Clause 2!
     * Queues up to 4 recent committed clauses, runs multi-batch + neighbor + Pillar 3 joint convergence,
     * and atomically back-patches each clause even behind newly committed trailing text.
     */
    private fun scheduleCommittedOpenJevRescore(historyId: Int, prioritize: Boolean = false) {
        pendingCommittedRescoreIds.removeAll { it == historyId }
        if (prioritize) {
            pendingCommittedRescoreIds.addFirst(historyId)
            committedRescoreJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = false)
        } else {
            pendingCommittedRescoreIds.addLast(historyId)
            while (pendingCommittedRescoreIds.size > 4) {
                pendingCommittedRescoreIds.removeFirst()
            }
            if (committedRescoreJob?.isActive == true) {
                return
            }
        }

        committedRescoreJob = serviceScope.launch {
            while (pendingCommittedRescoreIds.isNotEmpty() && isActive && engine.isInitialized) {
                if (uiState.reselectActive) return@launch
                val nextHistoryId = pendingCommittedRescoreIds.removeFirst()
                val appLabel = currentPackageName ?: "Android"
                val modelLabel = activeOpenJevModelName()
                val reqIc = currentInputConnection
                val reqDisplayed = uiState.composingText + uiState.ghostKey
                val reqRawBefore = reqIc?.getTextBeforeCursor(520 + reqDisplayed.length, 0)?.toString().orEmpty()
                val reqCommittedBefore =
                    if (reqDisplayed.isNotEmpty() && reqRawBefore.endsWith(reqDisplayed)) {
                        reqRawBefore.dropLast(reqDisplayed.length)
                    } else {
                        reqRawBefore
                    }
                val reqRawAfter = reqIc?.getTextAfterCursor(360, 0)?.toString().orEmpty()
                var pending = engine.buildOpenJevRequestForCommitted(
                    historyId = nextHistoryId,
                    appLabel = appLabel,
                    model = modelLabel,
                    currentTextBeforeCursor = reqCommittedBefore,
                    currentTextAfterCursor = reqRawAfter,
                )
                var pass = 0

                while (pending != null && pass < 8 && isActive && !uiState.reselectActive) {
                    // Allow up to 4 passes even while user is typing the next clause (covers 2 batches +
                    // neighbor convergence + Pillar 3 coupled 2-slot joint rescoring without dropping fixes!)
                    if (pass >= 4 && (pendingLetters.isNotEmpty() || uiState.hasActiveClause || pendingCommittedRescoreIds.isNotEmpty())) {
                        break
                    }
                    val rawResp = runOpenJevScore(pending.bodyJson, isCommitted = true)
                    if (!isActive || uiState.reselectActive) return@launch

                    val ic = currentInputConnection ?: return@launch
                    val curComposing = uiState.composingText
                    val curGhost = uiState.ghostKey
                    val curDisplayed = curComposing + curGhost
                    val textBefore = ic.getTextBeforeCursor(520 + curDisplayed.length, 0)?.toString().orEmpty()
                    val textAfter = ic.getTextAfterCursor(360, 0)?.toString().orEmpty()

                    var abortLoopAfterApply = false
                    val patched: EngineSnapshot? = if (curDisplayed.isEmpty()) {
                        val snap = engine.applyOpenJevResponseForCommitted(
                            historyId = pending.historyId,
                            rawResponseJson = rawResp,
                            currentTextBeforeCursor = textBefore,
                            currentTextAfterCursor = textAfter,
                        )
                        if (snap?.committedEdit != null) {
                            val liveDisplayed = uiState.composingText + uiState.ghostKey
                            val canApply = OpenJevRescoreGuards.shouldApplyCommittedRescoreToIc(
                                isActive = isActive,
                                modeActive = uiState.mode != ActivationMode.BYPASSED,
                                reselectActive = uiState.reselectActive,
                                sameIc = (currentInputConnection === ic),
                                expectedDisplayed = curDisplayed,
                                liveDisplayed = liveDisplayed,
                            ) && ic.getTextBeforeCursor(520, 0)?.toString().orEmpty() == textBefore
                            if (canApply) {
                                applySnapshotToInputConnection(snap, allowRescore = false)
                                cachedClauseLeftContext = null
                            } else {
                                abortLoopAfterApply = true
                            }
                        }
                        snap
                    } else if (textBefore.endsWith(curDisplayed)) {
                        val committedBefore = textBefore.dropLast(curDisplayed.length)
                        val snap = engine.applyOpenJevResponseForCommitted(
                            historyId = pending.historyId,
                            rawResponseJson = rawResp,
                            currentTextBeforeCursor = committedBefore,
                            currentTextAfterCursor = textAfter,
                        )
                        val edit = snap?.committedEdit
                        if (edit != null) {
                            val liveDisplayed = uiState.composingText + uiState.ghostKey
                            val canApply = OpenJevRescoreGuards.shouldApplyCommittedRescoreToIc(
                                isActive = isActive,
                                modeActive = uiState.mode != ActivationMode.BYPASSED,
                                reselectActive = uiState.reselectActive,
                                sameIc = (currentInputConnection === ic),
                                expectedDisplayed = curDisplayed,
                                liveDisplayed = liveDisplayed,
                            ) && ic.getTextBeforeCursor(520 + curDisplayed.length, 0)?.toString().orEmpty() == textBefore
                            if (canApply) {
                                // Atomically patch the committed clause around the active composing text!
                                isApplyingEngineEdit = true
                                lastInternalEditAtMs = SystemClock.uptimeMillis()
                                ic.beginBatchEdit()
                                try {
                                    ic.finishComposingText()
                                    ic.deleteSurroundingText(edit.deleteBefore + curDisplayed.length, edit.deleteAfter)
                                    if (edit.insertText.isNotEmpty()) {
                                        ic.commitText(edit.insertText, 1)
                                    }
                                    if (edit.insertAfterText.isNotEmpty()) {
                                        ic.commitText(edit.insertAfterText, 0)
                                    }
                                    ic.setComposingText(
                                        buildComposingSpannable(curComposing, curGhost, lastAppliedUncertainRanges),
                                        1,
                                    )
                                } finally {
                                    ic.endBatchEdit()
                                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                                    isApplyingEngineEdit = false
                                }
                                // Invalidate cached leftContext so the active clause immediately sees the healed
                                // prior clause and stays aligned with the warm KV prefix!
                                cachedClauseLeftContext = null
                            } else {
                                abortLoopAfterApply = true
                            }
                        }
                        snap
                    } else {
                        null
                    }
                    if (abortLoopAfterApply) break

                    for (extraId in patched?.extraCommittedRescoreIds.orEmpty()) {
                        if (extraId > 0 && extraId != pending.historyId && !pendingCommittedRescoreIds.contains(extraId)) {
                            pendingCommittedRescoreIds.addLast(extraId)
                            while (pendingCommittedRescoreIds.size > 4) {
                                pendingCommittedRescoreIds.removeFirst()
                            }
                        }
                    }

                    if (patched == null || !patched.hasMorePasses) break
                    pass++
                    val nextIc = currentInputConnection
                    val nextDisplayed = uiState.composingText + uiState.ghostKey
                    val nextRawBefore = nextIc?.getTextBeforeCursor(520 + nextDisplayed.length, 0)?.toString()
                    val nextCommittedBefore = if (nextRawBefore != null) {
                        if (nextDisplayed.isNotEmpty() && nextRawBefore.endsWith(nextDisplayed)) {
                            nextRawBefore.dropLast(nextDisplayed.length)
                        } else {
                            nextRawBefore
                        }
                    } else {
                        null
                    }
                    val nextRawAfter = nextIc?.getTextAfterCursor(360, 0)?.toString()
                    pending = engine.buildNextOpenJevRequestForCommitted(
                        pending.historyId,
                        appLabel,
                        modelLabel,
                        trailingContext = if (nextIc != null) "" else null,
                        currentTextBeforeCursor = nextCommittedBefore,
                        currentTextAfterCursor = nextRawAfter,
                    )
                }
            }
        }
    }

    private suspend fun runOpenJevScore(
        bodyJson: String,
        isCommitted: Boolean = false,
    ): String? = when (settings.openjevMode) {
        VoidInputPrefs.OPENJEV_MODE_LOCAL -> {
            val modelFile = LocalModelManager.resolveActiveModelFile(this@VoidInputImeService, settings)
            if (modelFile != null && OpenJevNative.isAvailable) {
                OpenJevLocalEngine.score(modelFile.absolutePath, bodyJson, isCommitted = isCommitted)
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

    private fun startPendingLettersDrain() {
        if (letterDrainJob?.isActive == true) return
        letterDrainJob = serviceScope.launch {
            try {
                swipeCommitJob?.join()
                if (pendingAutoSpaceAfterSwipe && !uiState.hasActiveClause && pendingLetters.isNotEmpty()) {
                    val shouldSpace = settings.autoSpaceCjkLatin
                    clearSwipeSpacingState()
                    if (shouldSpace) {
                        val ic = currentInputConnection
                        val before = try {
                            EnglishAutoCap.stripZeroWidth(ic?.getTextBeforeCursor(6, 0)?.toString().orEmpty())
                        } catch (_: Throwable) {
                            ""
                        }
                        if (before.isEmpty() || !before.last().isWhitespace()) {
                            isApplyingEngineEdit = true
                            lastInternalEditAtMs = SystemClock.uptimeMillis()
                            try {
                                ic?.commitText(" ", 1)
                            } finally {
                                lastInternalEditAtMs = SystemClock.uptimeMillis()
                                isApplyingEngineEdit = false
                            }
                            cachedClauseLeftContext = null
                        }
                    }
                }
                while (pendingLetters.isNotEmpty() && isActive) {
                    val batch = ArrayList<PendingSpatialLetter>(pendingLetters.size)
                    while (pendingLetters.isNotEmpty()) {
                        batch.add(pendingLetters.removeFirst())
                    }
                    if (!engine.isInitialized) {
                        for (item in batch) {
                            currentInputConnection?.commitText(item.primaryKey, 1)
                        }
                        continue
                    }
                    val leftCtx = getCachedOrLiveLeftContext()
                    val trailingCtx = getSameLineAfterContext(currentInputConnection)
                    val snap = if (batch.size == 1) {
                        val single = batch[0]
                        engine.onLetter(single.primaryKey, leftCtx, single.distribution, trailingCtx)
                    } else {
                        engine.onLettersBatch(
                            items = batch.map { it.primaryKey to it.distribution },
                            leftContext = leftCtx,
                            trailingContext = trailingCtx,
                        )
                    }
                    if (snap.handled) {
                        applySnapshotToInputConnection(snap, allowRescore = pendingLetters.isEmpty())
                    } else {
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        val rawFallback = batch.joinToString("") { it.primaryKey }
                        currentInputConnection?.commitText(rawFallback, 1)
                    }
                }
            } finally {
                if (pendingLetters.isEmpty()) {
                    letterDrainJob = null
                }
            }
        }
    }

    /** Ensure any queued rapid letters finish decoding BEFORE a control key (Space/Symbol/Backspace/Enter) runs. */
    private suspend fun flushPendingLettersBeforeControl() {
        letterDrainJob?.join()
        if (pendingLetters.isNotEmpty() && engine.isInitialized) {
            val batch = ArrayList<PendingSpatialLetter>(pendingLetters.size)
            while (pendingLetters.isNotEmpty()) {
                batch.add(pendingLetters.removeFirst())
            }
            val leftCtx = getCachedOrLiveLeftContext()
            val trailingCtx = getSameLineAfterContext(currentInputConnection)
            val snap = if (batch.size == 1) {
                engine.onLetter(batch[0].primaryKey, leftCtx, batch[0].distribution, trailingCtx)
            } else {
                engine.onLettersBatch(
                    items = batch.map { it.primaryKey to it.distribution },
                    leftContext = leftCtx,
                    trailingContext = trailingCtx,
                )
            }
            if (snap.handled) {
                applySnapshotToInputConnection(snap, allowRescore = false)
            } else {
                currentInputConnection?.commitText(batch.joinToString("") { it.primaryKey }, 1)
            }
        }
    }

    private val keyboardCallbacks = object : KeyboardCallbacks {
        override fun onSpatialLetter(
            primaryKey: String,
            distribution: List<TouchKeyProb>,
            padX: Float,
            padY: Float,
            isSplit: Boolean,
        ) {
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            // Cancel live OpenJev IMMEDIATELY on UI thread (0ms) so llama.cpp stops competing with typing!
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            val wasShift = uiState.shiftOnce
            val keepShiftForHold = modifierHold.onLetterCommitted()
            if (wasShift && !keepShiftForHold) {
                uiState = uiState.copy(shiftOnce = false)
            }

            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                val activeSwipe = swipeCommitJob
                if (activeSwipe?.isActive == true) {
                    serviceScope.launch {
                        activeSwipe.join()
                        val ic = currentInputConnection ?: return@launch
                        val needSpace = pendingAutoSpaceAfterSwipe
                        clearSwipeSpacingState()
                        val before = try {
                            EnglishAutoCap.stripZeroWidth(ic.getTextBeforeCursor(6, 0)?.toString().orEmpty())
                        } catch (_: Throwable) {
                            ""
                        }
                        val prefix = if (needSpace && (before.isEmpty() || !before.last().isWhitespace())) " " else ""
                        ic.commitText(prefix + primaryKey, 1)
                    }
                } else {
                    val ic = currentInputConnection
                    val needSpace = pendingAutoSpaceAfterSwipe
                    clearSwipeSpacingState()
                    val before = try {
                        EnglishAutoCap.stripZeroWidth(ic?.getTextBeforeCursor(6, 0)?.toString().orEmpty())
                    } catch (_: Throwable) {
                        ""
                    }
                    val prefix = if (needSpace && (before.isEmpty() || !before.last().isWhitespace())) " " else ""
                    ic?.commitText(prefix + primaryKey, 1)
                }
                return
            }

            recentWordTaps.add(RecordedSpatialTap(padX, padY, isSplit))
            pendingLetters.addLast(PendingSpatialLetter(primaryKey, distribution))
            startPendingLettersDrain()
        }

        override fun onSwipeWord(
            points: List<SwipePoint>,
            isSplit: Boolean,
            uppercase: Boolean,
        ) {
            if (uiState.mode == ActivationMode.BYPASSED) return
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            val keepShiftForHold = modifierHold.onLetterCommitted()
            if (uiState.shiftOnce && !keepShiftForHold) {
                uiState = uiState.copy(shiftOnce = false)
            }
            flushSpatialCalibration()

            val keyGeoms = spatialModel.getKeyGeometriesSnapshot()
            if (keyGeoms.isEmpty() || !engine.swipeDecoder.isLoaded) return

            // Pure-Kotlin SHARK² decode (< 5ms): forced English regardless of 忘/EN mode
            val candidates = engine.swipeDecoder.decode(
                rawPoints = points,
                keyGeometries = keyGeoms,
                isSplit = isSplit,
                uppercase = uppercase,
                maxCandidates = 12,
            )
            if (candidates.isEmpty()) return
            val rawTopWord = candidates[0].word
            val rawAltWords = candidates.map { it.word }
            val rawRescoreWords = SwipeDecoder.selectRescoreCandidates(candidates).map { it.word }

            // Serialize consecutive swipes so rapid word-by-word gliding NEVER races on
            // `getTextBeforeCursor` or loses automatic inter-word spaces!
            val prevSwipe = swipeCommitJob
            swipeCommitJob = serviceScope.launch {
                prevSwipe?.join()
                flushPendingLettersBeforeControl()
                val hadClauseCommitted = commitActiveClauseAndEnqueueRescore()
                val ic = currentInputConnection ?: return@launch

                val rawTextBefore = try {
                    ic.getTextBeforeCursor(28, 0)?.toString().orEmpty()
                } catch (_: Throwable) {
                    ""
                }
                val cleanBefore = EnglishAutoCap.stripZeroWidth(rawTextBefore)
                val recentTailValid = lastCommittedTextTail.isNotEmpty() &&
                    (SystemClock.uptimeMillis() - lastCommittedTailAtMs) <= 2_500L
                val effectiveBefore = when {
                    cleanBefore.isNotEmpty() -> cleanBefore
                    hadClauseCommitted && recentTailValid -> lastCommittedTextTail
                    pendingAutoSpaceAfterSwipe && recentTailValid -> lastCommittedTextTail
                    else -> ""
                }
                val alreadyEndsWithSpace = cleanBefore.isNotEmpty() &&
                    (cleanBefore.last().isWhitespace() || cleanBefore.last() == '\u00A0')
                val prependSpace = !alreadyEndsWithSpace && (
                    pendingAutoSpaceAfterSwipe || SwipeSpacingHelper.shouldPrependSpace(
                        textBefore = effectiveBefore,
                        autoSpaceCjkLatin = settings.autoSpaceCjkLatin,
                    )
                )
                val virtualBeforeForCap = if (prependSpace) "$effectiveBefore " else effectiveBefore
                val autoCapOn = isEffectiveAutoCapEnabled()
                val atSentenceStart = autoCapOn && EnglishAutoCap.isAtSentenceStart(virtualBeforeForCap)

                val topWord = EnglishAutoCap.formatEnglishWord(
                    word = rawTopWord,
                    atSentenceStart = atSentenceStart,
                    explicitShift = uppercase,
                    autoCapEnabled = autoCapOn,
                )
                val altWords = rawAltWords.map { w ->
                    EnglishAutoCap.formatEnglishWord(
                        word = w,
                        atSentenceStart = atSentenceStart,
                        explicitShift = uppercase,
                        autoCapEnabled = autoCapOn,
                    )
                }.distinct()
                val rescoreWords = rawRescoreWords.map { w ->
                    EnglishAutoCap.formatEnglishWord(
                        word = w,
                        atSentenceStart = atSentenceStart,
                        explicitShift = uppercase,
                        autoCapEnabled = autoCapOn,
                    )
                }.distinct()

                val commitStr = if (prependSpace) " $topWord" else topWord

                isApplyingEngineEdit = true
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                try {
                    ic.commitText(commitStr, 1)
                } finally {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    isApplyingEngineEdit = false
                }
                cachedClauseLeftContext = null
                pendingAutoSpaceAfterSwipe = true
                lastCommittedTextTail = topWord
                lastCommittedTailAtMs = SystemClock.uptimeMillis()

                if (engine.isInitialized) {
                    val rawBeforeFull = try {
                        ic.getTextBeforeCursor(720, 0)?.toString().orEmpty()
                    } catch (_: Throwable) {
                        ""
                    }
                    val leftBeforeWord = if (rawBeforeFull.endsWith(topWord)) {
                        rawBeforeFull.dropLast(topWord.length)
                    } else {
                        rawBeforeFull
                    }
                    val stableLeft = kvPrefixTracker.stabilize(
                        raw = leftBeforeWord,
                        composing = "",
                        maxChars = 240,
                        strideChars = 120,
                    )
                    val trailingCtx = getSameLineAfterContext(ic)
                    val snap = engine.commitSwipedEnglishWord(
                        word = topWord,
                        alternatives = altWords,
                        leftContext = stableLeft,
                        trailingContext = trailingCtx,
                        rescoreAlternatives = rescoreWords,
                    )
                    if (isOpenJevActive()) {
                        enqueueCommittedRescore(
                            snap.committedRescoreId,
                            snap.extraCommittedRescoreIds,
                            prioritize = true,
                        )
                    }
                }
            }
        }

        override fun onSymbol(ch: String, touchDist: List<TouchKeyProb>?) {
            val shouldAutoReturn = SymbolInputPolicy.shouldAutoReturnToAlpha(
                currentLayer = uiState.layer,
                symbol = ch,
                isLayerHeld = modifierHold.isLayerHeld,
            )
            modifierHold.onSymbolCommitted()
            if (shouldAutoReturn) {
                uiState = uiState.copy(layer = KeyboardLayer.ALPHA, shiftOnce = false)
            }
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            clearSwipeSpacingState()
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                val ic = currentInputConnection
                if (ic != null) {
                    val charBefore = try {
                        ic.getTextBeforeCursor(1, 0)?.firstOrNull()
                    } catch (_: Throwable) {
                        null
                    }
                    val charAfter = try {
                        ic.getTextAfterCursor(1, 0)?.firstOrNull()
                    } catch (_: Throwable) {
                        null
                    }
                    val pair = SymbolInputPolicy.resolvePair(
                        symbol = ch,
                        useChinesePunct = false,
                        charBefore = charBefore,
                        charAfter = charAfter,
                    )
                    if (pair != null) {
                        ic.beginBatchEdit()
                        try {
                            if (!commitStandaloneIWithBoundaryIfNeeded(ic, pair.open)) {
                                ic.commitText(pair.open, 1)
                            }
                            // newCursorPosition = 0 keeps the caret immediately before `pair.close` -> `(|)`
                            ic.commitText(pair.close, 0)
                        } finally {
                            ic.endBatchEdit()
                        }
                    } else if (!commitStandaloneIWithBoundaryIfNeeded(ic, ch)) {
                        ic.commitText(ch, 1)
                    }
                }
                if (ch == "。" || ch == "！" || ch == "？") {
                    refreshAutoCapShiftIfNeeded(explicitBefore = ch)
                }
                return
            }

            serviceScope.launch {
                swipeCommitJob?.join()
                flushPendingLettersBeforeControl()
                cachedClauseLeftContext = null
                val leftCtx = getLeftContext()
                val trailingCtx = getSameLineAfterContext(currentInputConnection)
                val charAfter = try {
                    currentInputConnection?.getTextAfterCursor(1, 0)?.firstOrNull()
                } catch (_: Throwable) {
                    trailingCtx.firstOrNull()
                }
                val contextForPairing = uiState.composingText.ifEmpty { leftCtx }
                val charBefore = contextForPairing.lastOrNull()
                val useZhPunct = settings.autoPunctuation &&
                    SymbolInputPolicy.isLikelyChineseContext(contextForPairing)

                // Preserve Quanpin syllable separator `'` inside an active clause (e.g. `xi'an`)
                val isQuanpinClauseApostrophe = ch == "'" &&
                    uiState.hasActiveClause &&
                    settings.inputScheme == ShuangpinSchemeOption.QUANPIN.id

                val pair = if (isQuanpinClauseApostrophe) {
                    null
                } else {
                    SymbolInputPolicy.resolvePair(
                        symbol = ch,
                        useChinesePunct = useZhPunct,
                        charBefore = charBefore,
                        charAfter = charAfter,
                    )
                }

                // For `(` / `<`, pass raw ASCII to `engine.onPunctuation` so its exact Chinese
                // context detector decides `（`/`(` and `《`/`<`; for `"`/`'`, pass localized open.
                val punctArg = when {
                    pair != null && (ch == "(" || ch == "<") -> ch
                    pair != null -> pair.open
                    isQuanpinClauseApostrophe -> ch
                    else -> SymbolInputPolicy.resolveSingleOpening(ch, useZhPunct, charBefore)
                }

                val snap = engine.onPunctuation(punctArg, leftCtx, trailingCtx, touchDist)
                val ic = currentInputConnection
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                    if (pair != null && ic != null && !snap.commitText.isNullOrEmpty()) {
                        val emittedOpen = snap.commitText.last()
                        val closing = SymbolInputPolicy.closingForEmittedOpen(emittedOpen) ?: pair.close
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        ic.commitText(closing, 0)
                    }
                } else {
                    val committed = engine.commit(preserveSpace = true, trailingContext = trailingCtx)
                    if (committed.handled) {
                        applySnapshotToInputConnection(committed)
                    }
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    if (pair != null && ic != null) {
                        ic.beginBatchEdit()
                        try {
                            ic.commitText(pair.open, 1)
                            ic.commitText(pair.close, 0)
                        } finally {
                            ic.endBatchEdit()
                        }
                    } else {
                        ic?.commitText(punctArg, 1)
                    }
                }
            }
        }

        override fun onSpace(touchDist: List<TouchKeyProb>?) {
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            clearSwipeSpacingState()
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                val ic = currentInputConnection
                if (ic != null) {
                    val beforeSpace = try {
                        ic.getTextBeforeCursor(24, 0)?.toString().orEmpty()
                    } catch (_: Throwable) {
                        ""
                    }
                    if (!commitStandaloneIWithBoundaryIfNeeded(ic, " ")) {
                        ic.commitText(" ", 1)
                    }
                    refreshAutoCapShiftIfNeeded(explicitBefore = "$beforeSpace ")
                }
                return
            }
            serviceScope.launch {
                swipeCommitJob?.join()
                flushPendingLettersBeforeControl()
                cachedClauseLeftContext = null
                val trailingCtx = getSameLineAfterContext(currentInputConnection)
                val snap = engine.onSpace(getLeftContext(), trailingCtx, touchDist)
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    currentInputConnection?.commitText(" ", 1)
                }
            }
        }

        override fun onBackspace(isRepeat: Boolean) {
            if (!isRepeat && uiState.reselectActive && engine.isInitialized) {
                onDeleteReselectTarget()
                return
            }
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            clearSwipeSpacingState()
            if (recentWordTaps.isNotEmpty()) {
                recentWordTaps.removeAt(recentWordTaps.lastIndex)
            }
            // Fast path: if an undrained letter is sitting at the tail of pendingLetters, drop it in 0ms!
            if (pendingLetters.isNotEmpty()) {
                pendingLetters.removeLast()
                return
            }
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                if (uiState.mode == ActivationMode.INACTIVE) {
                    serviceScope.launch {
                        delay(25L)
                        refreshAutoCapShiftIfNeeded()
                    }
                }
                return
            }
            serviceScope.launch {
                swipeCommitJob?.join()
                flushPendingLettersBeforeControl()
                val trailingCtx = getSameLineAfterContext(currentInputConnection)
                val snap = engine.onBackspace(isRepeat = isRepeat, trailingContext = trailingCtx)
                if (snap.handled) {
                    midSentenceReconcileJob?.cancel()
                    midSentencePreBefore = null
                    applySnapshotToInputConnection(snap)
                } else {
                    cachedClauseLeftContext = null
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    val ic = currentInputConnection
                    if (midSentenceReconcileJob?.isActive != true || midSentencePreBefore == null) {
                        midSentencePreBefore = ic?.getTextBeforeCursor(240, 0)?.toString().orEmpty()
                    }
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                    if (isOpenJevActive()) {
                        midSentenceReconcileJob?.cancel()
                        midSentenceReconcileJob = serviceScope.launch {
                            delay(320L)
                            val preBefore = midSentencePreBefore
                            midSentencePreBefore = null
                            if (!OpenJevRescoreGuards.shouldRunMidSentenceReconcile(
                                    isActive = isActive,
                                    modeActive = uiState.mode == ActivationMode.ACTIVE,
                                    engineReady = engine.isInitialized,
                                    hasActiveClause = uiState.hasActiveClause,
                                    reselectActive = uiState.reselectActive,
                                    hasPendingLetters = pendingLetters.isNotEmpty(),
                                    openJevActive = isOpenJevActive(),
                                )
                            ) {
                                return@launch
                            }
                            val liveIc = currentInputConnection ?: return@launch
                            val postBefore = liveIc.getTextBeforeCursor(240, 0)?.toString().orEmpty()
                            val postAfter = liveIc.getTextAfterCursor(240, 0)?.toString().orEmpty()
                            if (preBefore != null && postBefore == preBefore) return@launch
                            val reconciled = engine.reconcileMidSentenceWindow(
                                textBefore = postBefore,
                                textAfter = postAfter,
                                preDeleteTextBefore = preBefore,
                            )
                            enqueueCommittedRescore(
                                reconciled.committedRescoreId,
                                reconciled.extraCommittedRescoreIds,
                                prioritize = false,
                            )
                        }
                    }
                }
            }
        }

        override fun onEnter() {
            disarmTapCatchers(clearLastTap = true)
            val hadReselect = uiState.reselectActive
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            clearSwipeSpacingState()
            val ic = currentInputConnection ?: return
            serviceScope.launch {
                swipeCommitJob?.join()
                flushPendingLettersBeforeControl()
                cachedClauseLeftContext = null
                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val trailingCtx = getSameLineAfterContext(ic)
                    val committed = engine.commit(preserveSpace = false, trailingContext = trailingCtx)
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
                    if (uiState.mode == ActivationMode.INACTIVE) {
                        if (!commitStandaloneIWithBoundaryIfNeeded(ic, "\n")) {
                            ic.commitText("\n", 1)
                        }
                        refreshAutoCapShiftIfNeeded(explicitBefore = "\n")
                    } else {
                        ic.commitText("\n", 1)
                    }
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
            uiState = uiState.copy(shiftOnce = !uiState.shiftOnce)
        }

        override fun onShiftHoldStart() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
            }
            val nextShift = modifierHold.onShiftHoldStart(uiState.shiftOnce)
            if (uiState.shiftOnce != nextShift) {
                uiState = uiState.copy(shiftOnce = nextShift)
            }
        }

        override fun onShiftHoldEnd(committedByGlide: Boolean, slidOutside: Boolean) {
            val nextShift = modifierHold.onShiftHoldEnd(
                currentShift = uiState.shiftOnce,
                committedByGlide = committedByGlide,
                slidOutside = slidOutside,
            )
            if (uiState.shiftOnce != nextShift) {
                uiState = uiState.copy(shiftOnce = nextShift)
            }
        }

        override fun onToggleMode() {
            if (uiState.mode == ActivationMode.BYPASSED) return
            modifierHold.reset()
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
                if (!nextActive) {
                    refreshAutoCapShiftIfNeeded()
                }
            }
        }

        override fun onToggleLayer() {
            modifierHold.reset()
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

        override fun onSymbolLayerHoldStart() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
            }
            val target = if (uiState.layer == KeyboardLayer.ALPHA) {
                KeyboardLayer.SYMBOLS
            } else {
                KeyboardLayer.ALPHA
            }
            val next = modifierHold.onLayerHoldStart(
                currentLayer = uiState.layer,
                targetLayer = target,
            )
            uiState = uiState.copy(layer = next, shiftOnce = false)
        }

        override fun onSymbolLayerHoldEnd(
            committedByGlide: Boolean,
            slidOutside: Boolean,
            stayedOnPageToggle: Boolean,
        ) {
            val next = modifierHold.onLayerHoldEnd(
                currentLayer = uiState.layer,
                committedByGlide = committedByGlide,
                slidOutside = slidOutside,
                stayedOnPageToggle = stayedOnPageToggle,
            )
            if (uiState.layer != next) {
                uiState = uiState.copy(layer = next, shiftOnce = false)
            }
        }

        override fun onToggleSymbolPage() {
            val preserveLayerHold = modifierHold.isLayerHeld
            if (!preserveLayerHold) {
                modifierHold.reset()
            }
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

        override fun onSymbolPageHoldStart() {
            if (uiState.reselectActive) {
                dismissReselectUiIfNeeded()
                serviceScope.launch {
                    if (engine.isInitialized) {
                        engine.closeReselect()
                    }
                }
            }
            val target = if (uiState.layer == KeyboardLayer.SYMBOLS) {
                KeyboardLayer.SYMBOLS_EXT
            } else {
                KeyboardLayer.SYMBOLS
            }
            val next = modifierHold.onPageHoldStart(
                currentLayer = uiState.layer,
                targetLayer = target,
            )
            uiState = uiState.copy(layer = next, shiftOnce = false)
        }

        override fun onSymbolPageHoldEnd(committedByGlide: Boolean, slidOutside: Boolean) {
            val next = modifierHold.onPageHoldEnd(
                currentLayer = uiState.layer,
                committedByGlide = committedByGlide,
                slidOutside = slidOutside,
            )
            if (uiState.layer != next) {
                uiState = uiState.copy(layer = next, shiftOnce = false)
            }
        }

        override fun onPaste() {
            disarmTapCatchers(clearLastTap = true)
            dismissReselectUiIfNeeded()
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            cancelActiveLocalOpenJev(liveOnly = true)
            val ic = currentInputConnection ?: return
            serviceScope.launch {
                flushPendingLettersBeforeControl()
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    if (committed.handled) {
                        applySnapshotToInputConnection(committed, allowRescore = false)
                    } else {
                        engine.clearComposingKeepHistory()
                    }
                }
                isApplyingEngineEdit = true
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                try {
                    val handled = try {
                        ic.performContextMenuAction(android.R.id.paste)
                    } catch (_: Throwable) {
                        false
                    }
                    if (!handled) {
                        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                        val clipText = cm?.primaryClip?.takeIf { it.itemCount > 0 }
                            ?.getItemAt(0)?.coerceToText(this@VoidInputImeService)?.toString()
                        if (!clipText.isNullOrEmpty()) {
                            ic.commitText(clipText, 1)
                        }
                    }
                } finally {
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    isApplyingEngineEdit = false
                }
                uiState = uiState.copy(
                    hasTextSelection = false,
                    selectedCharCount = 0,
                    ghostKey = "",
                    composingText = "",
                    hasActiveClause = false,
                )
            }
        }

        override fun onLaunchVoiceInput() {
            startBuiltInVoiceDictation(lockedImmediately = true)
        }

        override fun onVoiceGestureStart() {
            startBuiltInVoiceDictation(lockedImmediately = false)
        }

        override fun onVoiceCancelHoverChanged(hovered: Boolean) {
            if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT && uiState.voiceCancelHovered != hovered) {
                uiState = uiState.copy(voiceCancelHovered = hovered)
            }
        }

        override fun onVoiceGestureRelease(heldDurationMs: Long, inCancelZone: Boolean) {
            if (uiState.voiceStage != VoiceDictationStage.LISTENING_PTT) return
            when (VoiceGestureStateMachine.resolveReleaseAction(heldDurationMs, inCancelZone)) {
                VoiceReleaseAction.CANCEL -> cancelBuiltInVoiceDictation()
                VoiceReleaseAction.LOCK_HANDS_FREE -> {
                    uiState = uiState.copy(
                        voiceStage = VoiceDictationStage.LISTENING_LOCKED,
                        voiceCancelHovered = false,
                    )
                }
                VoiceReleaseAction.FINISH_AND_SAVE -> finishBuiltInVoiceDictation()
            }
        }

        override fun onVoiceFinishAndSave() {
            if (uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED ||
                uiState.voiceStage == VoiceDictationStage.LISTENING_PTT
            ) {
                finishBuiltInVoiceDictation()
            }
        }

        override fun onVoiceCancel() {
            cancelBuiltInVoiceDictation()
        }

        override fun onCopySelection() {
            val ic = currentInputConnection ?: return
            val selected = try {
                ic.getSelectedText(0)?.toString()
            } catch (_: Throwable) {
                null
            }
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            try {
                val handled = try {
                    ic.performContextMenuAction(android.R.id.copy)
                } catch (_: Throwable) {
                    false
                }
                if (!handled && !selected.isNullOrEmpty()) {
                    val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                    cm?.setPrimaryClip(ClipData.newPlainText("VoidInput", selected))
                }
                val endPos = maxOf(latestKnownSelStart, latestKnownSelEnd)
                if (endPos >= 0) {
                    ic.setSelection(endPos, endPos)
                    latestKnownSelStart = endPos
                    latestKnownSelEnd = endPos
                }
            } finally {
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
            uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
        }

        override fun onCutSelection() {
            val ic = currentInputConnection ?: return
            val selected = try {
                ic.getSelectedText(0)?.toString()
            } catch (_: Throwable) {
                null
            }
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            try {
                val handled = try {
                    ic.performContextMenuAction(android.R.id.cut)
                } catch (_: Throwable) {
                    false
                }
                if (!handled) {
                    if (!selected.isNullOrEmpty()) {
                        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
                        cm?.setPrimaryClip(ClipData.newPlainText("VoidInput", selected))
                    }
                    ic.commitText("", 1)
                }
                val startPos = minOf(latestKnownSelStart, latestKnownSelEnd).coerceAtLeast(0)
                latestKnownSelStart = startPos
                latestKnownSelEnd = startPos
            } finally {
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
            cachedClauseLeftContext = null
            uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
        }

        override fun onDeleteSelection() {
            val ic = currentInputConnection ?: return
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            try {
                ic.commitText("", 1)
                val startPos = minOf(latestKnownSelStart, latestKnownSelEnd).coerceAtLeast(0)
                latestKnownSelStart = startPos
                latestKnownSelEnd = startPos
            } finally {
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
            cachedClauseLeftContext = null
            uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
        }

        override fun onCancelSelection() {
            val ic = currentInputConnection ?: return
            val endPos = maxOf(latestKnownSelStart, latestKnownSelEnd)
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            try {
                if (endPos >= 0) {
                    ic.setSelection(endPos, endPos)
                    latestKnownSelStart = endPos
                    latestKnownSelEnd = endPos
                } else {
                    val ext = try {
                        ic.getExtractedText(ExtractedTextRequest(), 0)
                    } catch (_: Throwable) {
                        null
                    }
                    if (ext != null && ext.selectionEnd >= 0) {
                        ic.setSelection(ext.selectionEnd, ext.selectionEnd)
                        latestKnownSelStart = ext.selectionEnd
                        latestKnownSelEnd = ext.selectionEnd
                    }
                }
            } finally {
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
            uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
        }

        override fun onWrapSelection(left: String, right: String) {
            val ic = currentInputConnection ?: return
            val selected = try {
                ic.getSelectedText(0)?.toString()
            } catch (_: Throwable) {
                null
            }
            if (selected.isNullOrEmpty()) {
                uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
                return
            }
            val wrapped = "$left$selected$right"
            isApplyingEngineEdit = true
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            try {
                ic.commitText(wrapped, 1)
                val startPos = minOf(latestKnownSelStart, latestKnownSelEnd)
                if (startPos >= 0) {
                    val afterPos = startPos + wrapped.length
                    latestKnownSelStart = afterPos
                    latestKnownSelEnd = afterPos
                }
            } finally {
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                isApplyingEngineEdit = false
            }
            cachedClauseLeftContext = null
            uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
        }

        override fun onAdjustSelectionEdge(isLeftEdge: Boolean, dxChars: Int, dyLines: Int) {
            val ic = currentInputConnection ?: return
            val ext = try {
                ic.getExtractedText(ExtractedTextRequest(), 0)
            } catch (_: Throwable) {
                null
            }
            val curStart = when {
                ext != null && ext.selectionStart >= 0 && ext.selectionEnd >= 0 && ext.selectionStart != ext.selectionEnd ->
                    minOf(ext.selectionStart, ext.selectionEnd)
                latestKnownSelStart >= 0 && latestKnownSelEnd >= 0 ->
                    minOf(latestKnownSelStart, latestKnownSelEnd)
                else -> return
            }
            val curEnd = when {
                ext != null && ext.selectionStart >= 0 && ext.selectionEnd >= 0 && ext.selectionStart != ext.selectionEnd ->
                    maxOf(ext.selectionStart, ext.selectionEnd)
                latestKnownSelStart >= 0 && latestKnownSelEnd >= 0 ->
                    maxOf(latestKnownSelStart, latestKnownSelEnd)
                else -> return
            }
            val liveWin = readLiveTextWindow(ic)
            val fullText = ext?.text?.toString() ?: liveWin?.fullText.orEmpty()
            val baseOffset = when {
                ext != null -> 0
                liveWin != null && liveWin.hasAbsoluteOffsets -> liveWin.baseOffset
                else -> 0
            }
            val (nextStart, nextEnd) = SelectionEdgeAdjuster.stepEdge(
                selStart = curStart,
                selEnd = curEnd,
                fullText = fullText,
                baseOffset = baseOffset,
                isLeftEdge = isLeftEdge,
                dxChars = dxChars,
                dyLines = dyLines,
            )
            if (nextStart == curStart && nextEnd == curEnd) return
            applyFocusSafeRangeSelection(ic, nextStart, nextEnd)
            latestKnownSelStart = nextStart
            latestKnownSelEnd = nextEnd
            uiState = uiState.copy(
                hasTextSelection = nextEnd > nextStart,
                selectedCharCount = (nextEnd - nextStart).coerceAtLeast(0),
            )
        }

        override fun onForceReinterpretSelection(mode: String) {
            val ic = currentInputConnection ?: return
            val selected = try {
                ic.getSelectedText(0)?.toString()
            } catch (_: Throwable) {
                null
            }
            if (selected.isNullOrEmpty() || !engine.isInitialized) {
                uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
                return
            }
            val leftCtx = try {
                ic.getTextBeforeCursor(60, 0)?.toString().orEmpty()
            } catch (_: Throwable) {
                ""
            }
            serviceScope.launch {
                val res = engine.forceReinterpretSelection(selected, mode, leftCtx)
                if (res.changed && res.text.isNotEmpty()) {
                    isApplyingEngineEdit = true
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    try {
                        ic.commitText(res.text, 1)
                        val startPos = minOf(latestKnownSelStart, latestKnownSelEnd)
                        if (startPos >= 0) {
                            val afterPos = startPos + res.text.length
                            latestKnownSelStart = afterPos
                            latestKnownSelEnd = afterPos
                        }
                    } finally {
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        isApplyingEngineEdit = false
                    }
                    cachedClauseLeftContext = null
                    maybeRecordCorrectionLog(res.correctionLogEntry)
                    if (res.userLexiconDirty) {
                        val exported = engine.exportUserLexiconJson()
                        if (!exported.isNullOrBlank()) {
                            prefs.saveUserLexiconJson(exported)
                        }
                    }
                }
                uiState = uiState.copy(hasTextSelection = false, selectedCharCount = 0)
            }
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
                applySnapshotToInputConnection(snap, immediateRescore = true)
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
                applySnapshotToInputConnection(snap, immediateRescore = true)
            }
        }

        override fun onSelectFallbackCandidate(index: Int) {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.selectFallbackCandidate(index)
                if (snap.handled) {
                    applySnapshotToInputConnection(snap, immediateRescore = true)
                    if (uiState.fallbackCandidateMode && !hasValidCursorCoordinates()) {
                        scheduleFallbackStripRefresh(delayMs = 45L)
                    }
                }
            }
        }

        override fun onCloseReselect() {
            onCancelPreview()
        }

        override fun onDeleteReselectTarget() {
            disarmTapCatchers(clearLastTap = true)
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            rescoreJob?.cancel()
            quanpinGhostSettleJob?.cancel()
            cancelActiveLocalOpenJev(liveOnly = true)
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            clearSwipeSpacingState()
            cachedClauseLeftContext = null
            if (!engine.isInitialized) {
                dismissReselectUiIfNeeded()
                return
            }
            serviceScope.launch {
                val snap = engine.deleteReselectTarget()
                uiState = uiState.copy(hoveredCandidateIndex = null)
                if (snap.handled) {
                    applySnapshotToInputConnection(snap, allowRescore = false)
                } else {
                    dismissReselectUiIfNeeded()
                }
            }
        }

        override fun onMoveCursor(delta: Int) {
            onMoveCursor2D(delta, 0)
        }

        override fun onMoveCursor2D(dx: Int, dy: Int) {
            if (dx == 0 && dy == 0) return
            val hadReselect = uiState.reselectActive
            dismissReselectUiIfNeeded()
            midSentenceReconcileJob?.cancel()
            midSentencePreBefore = null
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            flushSpatialCalibration()
            serviceScope.launch {
                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                commitActiveClauseAndEnqueueRescore()
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                if (dx != 0) {
                    val ic = currentInputConnection
                    val clampedRequested = dx.coerceIn(-8, 8)
                    if (!CursorMoveGuard.shouldBlockSoftWrap(clampedRequested, softWrapBlockedDir)) {
                        if (softWrapBlockedDir != 0 &&
                            ((clampedRequested < 0 && softWrapBlockedDir > 0) ||
                                (clampedRequested > 0 && softWrapBlockedDir < 0))
                        ) {
                            softWrapBlockedDir = 0
                        }
                        var safeDx = if (ic != null) {
                            val beforeText = if (clampedRequested < 0) {
                                ic.getTextBeforeCursor(64, 0) ?: ""
                            } else {
                                ""
                            }
                            val afterText = if (clampedRequested > 0) {
                                ic.getTextAfterCursor(64, 0) ?: ""
                            } else {
                                ""
                            }
                            if (uiState.fallbackCandidateMode) {
                                // Gboard-style direct cursor sliding: allow gliding smoothly across '\n'
                                // while still strictly clamping within actual available text (0% focus escape).
                                CursorMoveGuard.clampHorizontalSteps(
                                    dx = clampedRequested,
                                    charsBefore = beforeText.length,
                                    charsAfter = afterText.length,
                                )
                            } else {
                                // Strictly stay on the current paragraph line (never wrap across '\n'!)
                                CursorMoveGuard.clampHorizontalSteps(
                                    dx = clampedRequested,
                                    charsBefore = CursorMoveGuard.charsBeforeOnCurrentLine(beforeText),
                                    charsAfter = CursorMoveGuard.charsAfterOnCurrentLine(afterText),
                                )
                            }
                        } else {
                            clampedRequested
                        }
                        // Near left/right visual edges of the window, cap horizontal bursts to 1 step
                        // so soft-wrapped paragraphs never overshoot by >1 char before visual-line guard catches it!
                        val curX = cursorScreenX
                        val decorW = window?.window?.decorView?.width ?: 0
                        val edgePx = 80f * resources.displayMetrics.density
                        if (curX != null && decorW > 0 && kotlin.math.abs(safeDx) > 1) {
                            if ((safeDx < 0 && curX < edgePx) || (safeDx > 0 && curX > decorW - edgePx)) {
                                safeDx = if (safeDx < 0) -1 else 1
                            }
                        }
                        if (safeDx != 0) {
                            if (trackpadLockedLineY == null) {
                                trackpadLockedLineY = cursorScreenY
                            }
                            lastTrackpadMoveWasHorizontal = true
                            lastHorizontalDir = if (safeDx < 0) -1 else 1
                            softWrapBounceRemaining = kotlin.math.abs(safeDx).coerceAtMost(6)
                            val win = ic?.let { readLiveTextWindow(it) }
                            if (ic != null && win != null && win.hasAbsoluteOffsets) {
                                val absTarget = (win.baseOffset + win.caretOffset + safeDx)
                                    .coerceIn(win.baseOffset, win.baseOffset + win.fullText.length)
                                isApplyingEngineEdit = true
                                lastInternalEditAtMs = SystemClock.uptimeMillis()
                                try {
                                    ic.setSelection(absTarget, absTarget)
                                } finally {
                                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                                    isApplyingEngineEdit = false
                                }
                            } else {
                                val keyX = if (safeDx < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
                                repeat(kotlin.math.abs(safeDx)) {
                                    sendDownUpKeyEvents(keyX)
                                }
                            }
                            requestRichCursorUpdates()
                            if (uiState.fallbackCandidateMode && !hasValidCursorCoordinates()) {
                                scheduleFallbackStripRefresh(delayMs = 45L)
                            }
                        }
                    }
                }
                if (dy != 0) {
                    softWrapBlockedDir = 0
                    lastTrackpadMoveWasHorizontal = false
                    softWrapBounceRemaining = 0
                    val ic = currentInputConnection
                    val win = ic?.let { readLiveTextWindow(it) }
                    if (ic != null && win != null && win.hasAbsoluteOffsets && win.fullText.isNotEmpty()) {
                        // 100% Focus-Safe vertical line jump via ic.setSelection (ZERO DPAD_UP/DPAD_DOWN ->
                        // never triggers ViewRootImpl.focusSearch focus escape even in Chrome WebAPKs!).
                        val targetLocal = RelativeTrackpadStepResolver.resolveVerticalOffset(
                            fullText = win.fullText,
                            caretOffset = win.caretOffset,
                            dyLines = dy,
                        )
                        val absTarget = (win.baseOffset + targetLocal)
                            .coerceIn(win.baseOffset, win.baseOffset + win.fullText.length)
                        if (absTarget != win.baseOffset + win.caretOffset) {
                            applyFocusSafeSelection(ic, absTarget)
                        }
                        requestRichCursorUpdates()
                        if (uiState.fallbackCandidateMode && !hasValidCursorCoordinates()) {
                            scheduleFallbackStripRefresh(delayMs = 45L)
                        }
                        return@launch
                    }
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
                            if (!CursorMoveGuard.canSafelyStepVerticalDpad(
                                    movingUp = true,
                                    textBefore = curBefore,
                                    textAfter = "",
                                    curY = cursorScreenY,
                                    visibleLineBounds = cursorVisibleLineBounds,
                                )
                            ) break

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
                            if (!CursorMoveGuard.canSafelyStepVerticalDpad(
                                    movingUp = false,
                                    textBefore = "",
                                    textAfter = curAfter,
                                    curY = cursorScreenY,
                                    visibleLineBounds = cursorVisibleLineBounds,
                                )
                            ) break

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
                    requestRichCursorUpdates()
                    if (uiState.fallbackCandidateMode && !hasValidCursorCoordinates()) {
                        scheduleFallbackStripRefresh(delayMs = 45L)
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

        override fun onToggleFloatingSplitStyle(postureIsSplit: Boolean) {
            floatingTouchableRects = emptyList()
            if (postureIsSplit) {
                val nextSingle = !uiState.splitFloatingAsSingle
                settings = settings.copy(splitFloatingAsSingle = nextSingle)
                prefs.setSplitFloatingAsSingle(nextSingle)
                val nextCompactLayout = if (nextSingle && !prefs.hasSavedFloatingLayout(isSplit = false)) {
                    FloatingKeyboardLayout.defaultCompactForScreen(resources.configuration.screenWidthDp)
                } else {
                    uiState.floatingCompactLayout
                }
                uiState = uiState.copy(
                    splitFloatingAsSingle = nextSingle,
                    floatingCompactLayout = nextCompactLayout,
                    isManipulatingFloatingKeyboard = false,
                )
            } else {
                val nextSplit = !uiState.compactFloatingAsSplit
                settings = settings.copy(compactFloatingAsSplit = nextSplit)
                prefs.setCompactFloatingAsSplit(nextSplit)
                uiState = uiState.copy(
                    compactFloatingAsSplit = nextSplit,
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

        override fun onDockedSplitLayoutChanged(
            layout: DockedSplitLayout,
            commitToPrefs: Boolean,
        ) {
            val clamped = layout.clamped()
            if (uiState.dockedSplitLayout != clamped) {
                uiState = uiState.copy(dockedSplitLayout = clamped)
            }
            if (commitToPrefs) {
                prefs.saveDockedSplitLayout(clamped)
            }
        }

        override fun onFloatingManipulationChanged(active: Boolean) {
            if (uiState.isManipulatingFloatingKeyboard != active) {
                uiState = uiState.copy(isManipulatingFloatingKeyboard = active)
                window?.window?.decorView?.requestLayout()
            }
        }

        override fun onTrackpadStateChanged(
            active: Boolean,
            releaseRootX: Float?,
            releaseRootY: Float?,
            mode: TrackpadInteractionMode,
        ) {
            if (active) {
                trackpadLandJob?.cancel()
                trackpadLayoutJob?.cancel()
                trackpadRangeGestureJob?.cancel()
                pendingRangePointer = null
                trackpadHostHitTestOwnedFocus = false
                trackpadServo.reset()
                disarmTapCatchers(clearLastTap = false)
                softWrapBlockedDir = 0
                lastTrackpadMoveWasHorizontal = false
                softWrapBounceRemaining = 0
                lastTrackpadEdgeScrollDirY = 0
                lastTrackpadLiveSelectFocusAbs = -1
                trackpadModeInternal = mode
                trackpadLockedLineY = cursorScreenY
                if (mode == TrackpadInteractionMode.DELETE_SELECT) {
                    rescoreJob?.cancel()
                    midSentenceReconcileJob?.cancel()
                    quanpinGhostSettleJob?.cancel()
                    cancelActiveLocalOpenJev(liveOnly = true)
                }
                requestRichCursorUpdates()
                val (cx, cy) = resolveCursorAnchorInImeWindow()
                val icNow = currentInputConnection
                val liveWinNow = if (!uiState.hasActiveClause && icNow != null) readLiveTextWindow(icNow) else null
                val initialLayout = if (!uiState.hasActiveClause) buildLiveTrackpadTextLayout() else null
                if (mode == TrackpadInteractionMode.CURSOR &&
                    initialLayout != null &&
                    initialLayout.hasAbsoluteOffsets &&
                    cx != null &&
                    cy != null
                ) {
                    trackpadServo.recordHostAnchor(initialLayout.caretOffset, cx, cy)
                }
                val extForSel = if (mode.isSelectionEdgeAdjust) {
                    try {
                        icNow?.getExtractedText(ExtractedTextRequest(), 0)
                    } catch (_: Throwable) {
                        null
                    }
                } else {
                    null
                }
                val selLo = when {
                    extForSel != null && extForSel.selectionStart >= 0 && extForSel.selectionEnd >= 0 && extForSel.selectionStart != extForSel.selectionEnd ->
                        minOf(extForSel.selectionStart, extForSel.selectionEnd)
                    latestKnownSelStart >= 0 && latestKnownSelEnd >= 0 ->
                        minOf(latestKnownSelStart, latestKnownSelEnd)
                    else -> -1
                }
                val selHi = when {
                    extForSel != null && extForSel.selectionStart >= 0 && extForSel.selectionEnd >= 0 && extForSel.selectionStart != extForSel.selectionEnd ->
                        maxOf(extForSel.selectionStart, extForSel.selectionEnd)
                    latestKnownSelStart >= 0 && latestKnownSelEnd >= 0 ->
                        maxOf(latestKnownSelStart, latestKnownSelEnd)
                    else -> -1
                }
                val resolvedAnchorAbs: Int? = if (mode != TrackpadInteractionMode.CURSOR) {
                    when {
                        mode == TrackpadInteractionMode.SELECT_LEFT_EDGE && selHi >= 0 -> selHi
                        mode == TrackpadInteractionMode.SELECT_RIGHT_EDGE && selLo >= 0 -> selLo
                        mode == TrackpadInteractionMode.SELECT && lastTrackpadCommittedAbsOffset >= 0 ->
                            lastTrackpadCommittedAbsOffset
                        liveWinNow != null && liveWinNow.hasAbsoluteOffsets ->
                            (liveWinNow.baseOffset + liveWinNow.caretOffset).coerceAtLeast(0)
                        initialLayout != null && initialLayout.hasAbsoluteOffsets ->
                            (initialLayout.baseOffset + initialLayout.caretOffset).coerceAtLeast(0)
                        latestKnownSelStart >= 0 -> latestKnownSelStart
                        lastTextTapSelStart >= 0 -> lastTextTapSelStart
                        else -> null
                    }
                } else {
                    null
                }
                val resolvedFocusAbs: Int? = when {
                    mode == TrackpadInteractionMode.SELECT_LEFT_EDGE && selLo >= 0 -> selLo
                    mode == TrackpadInteractionMode.SELECT_RIGHT_EDGE && selHi >= 0 -> selHi
                    else -> resolvedAnchorAbs
                }
                val edgeStartPt = if (mode.isSelectionEdgeAdjust && resolvedFocusAbs != null) {
                    initialLayout?.resolveCaretPointForAbsoluteOffset(resolvedFocusAbs)
                } else {
                    null
                }
                val initCx = edgeStartPt?.first ?: cx
                val initCy = edgeStartPt?.second ?: cy
                trackpadSelectionAnchorAbs = resolvedAnchorAbs
                trackpadSelectionFocusAbs = resolvedFocusAbs
                if (mode != TrackpadInteractionMode.CURSOR) {
                    val decorViewNow = window?.window?.decorView
                    val winLocNow = IntArray(2)
                    decorViewNow?.getLocationOnScreen(winLocNow)
                    val anchorWinPt = if (mode.isSelectionEdgeAdjust && resolvedAnchorAbs != null) {
                        initialLayout?.resolveCaretPointForAbsoluteOffset(resolvedAnchorAbs)
                    } else {
                        null
                    }
                    trackpadRangeAnchorScreenX = if (anchorWinPt != null) anchorWinPt.first + winLocNow[0] else cursorScreenX
                    trackpadRangeAnchorScreenY = if (anchorWinPt != null) anchorWinPt.second + winLocNow[1] else cursorScreenY
                } else {
                    trackpadRangeAnchorScreenX = null
                    trackpadRangeAnchorScreenY = null
                }
                uiState = uiState.copy(
                    trackpadActive = true,
                    trackpadMode = mode,
                    trackpadSelectionAnchorAbs = resolvedAnchorAbs,
                    trackpadSelectionFocusAbs = resolvedFocusAbs,
                    trackpadRangeAnchorWindowX = if (mode != TrackpadInteractionMode.CURSOR) {
                        trackpadRangeAnchorScreenX?.let { sx ->
                            val loc = IntArray(2)
                            window?.window?.decorView?.getLocationOnScreen(loc)
                            sx - loc[0]
                        } ?: initCx
                    } else {
                        null
                    },
                    trackpadRangeAnchorWindowY = if (mode != TrackpadInteractionMode.CURSOR) {
                        trackpadRangeAnchorScreenY?.let { sy ->
                            val loc = IntArray(2)
                            window?.window?.decorView?.getLocationOnScreen(loc)
                            sy - loc[1]
                        } ?: initCy
                    } else {
                        null
                    },
                    trackpadCursorX = initCx,
                    trackpadCursorY = initCy,
                    trackpadTextLayout = initialLayout,
                )

                // Commit any active composing clause immediately on entering trackpad mode so
                // ExtractedText offsets & committedHistory stay 100% locked while aiming!
                trackpadLayoutJob = serviceScope.launch {
                    if (!mode.isSelectionEdgeAdjust) {
                        flushPendingLettersBeforeControl()
                        cachedClauseLeftContext = null
                        commitActiveClauseAndEnqueueRescore()
                    }
                    if (mode == TrackpadInteractionMode.DELETE_SELECT) {
                        rescoreJob?.cancel()
                    }
                    requestRichCursorUpdates()
                    val (cx1, cy1) = resolveCursorAnchorInImeWindow()
                    if (mode != TrackpadInteractionMode.CURSOR && trackpadSelectionAnchorAbs == null) {
                        val icFresh = currentInputConnection
                        val winFresh = if (icFresh != null) readLiveTextWindow(icFresh) else null
                        val lateAnchor = when {
                            winFresh != null && winFresh.hasAbsoluteOffsets ->
                                (winFresh.baseOffset + winFresh.caretOffset).coerceAtLeast(0)
                            latestKnownSelStart >= 0 -> latestKnownSelStart
                            else -> null
                        }
                        if (lateAnchor != null) {
                            trackpadSelectionAnchorAbs = lateAnchor
                            trackpadSelectionFocusAbs = lateAnchor
                        }
                    }
                    val rangeDragAlreadyActive1 = mode != TrackpadInteractionMode.CURSOR && (
                        lastTrackpadLiveSelectFocusAbs != -1 ||
                            (trackpadSelectionAnchorAbs != null &&
                                trackpadSelectionFocusAbs != null &&
                                trackpadSelectionFocusAbs != trackpadSelectionAnchorAbs)
                        )
                    val freshLayout = if (uiState.trackpadTextLayout == null || !rangeDragAlreadyActive1) {
                        buildLiveTrackpadTextLayout(
                            overrideCaretAbs = if (mode != TrackpadInteractionMode.CURSOR) trackpadSelectionAnchorAbs else null,
                        )
                    } else {
                        null
                    }
                    if (mode == TrackpadInteractionMode.CURSOR &&
                        freshLayout != null &&
                        freshLayout.hasAbsoluteOffsets &&
                        cx1 != null &&
                        cy1 != null &&
                        trackpadServo.anchorCount() == 0
                    ) {
                        trackpadServo.recordHostAnchor(freshLayout.caretOffset, cx1, cy1)
                    }
                    val freshEdgePt = if (mode.isSelectionEdgeAdjust && trackpadSelectionFocusAbs != null) {
                        (freshLayout ?: uiState.trackpadTextLayout)?.resolveCaretPointForAbsoluteOffset(trackpadSelectionFocusAbs!!)
                    } else {
                        null
                    }
                    if (uiState.trackpadActive) {
                        uiState = uiState.copy(
                            liveCursorX = cx1 ?: uiState.liveCursorX,
                            liveCursorY = cy1 ?: uiState.liveCursorY,
                            trackpadCursorX = freshEdgePt?.first ?: uiState.trackpadCursorX ?: cx1,
                            trackpadCursorY = freshEdgePt?.second ?: uiState.trackpadCursorY ?: cy1,
                            trackpadTextLayout = freshLayout ?: uiState.trackpadTextLayout,
                            trackpadSelectionAnchorAbs = trackpadSelectionAnchorAbs,
                            trackpadSelectionFocusAbs = trackpadSelectionFocusAbs,
                        )
                    }
                    if (awaitNextCursorAnchor(48L) && uiState.trackpadActive) {
                        val (cx2, cy2) = resolveCursorAnchorInImeWindow()
                        // CRITICAL: In DELETE_SELECT / SELECT, once the user has started dragging
                        // and triggered `ic.setSelection(anchor, focus)`, NEVER rebuild the layout
                        // against a moved `selectionStart` + stale anchor `(cx2, cy2)`!
                        val rangeDragAlreadyActive2 = mode != TrackpadInteractionMode.CURSOR && (
                            lastTrackpadLiveSelectFocusAbs != -1 ||
                                (trackpadSelectionAnchorAbs != null &&
                                    trackpadSelectionFocusAbs != null &&
                                    trackpadSelectionFocusAbs != trackpadSelectionAnchorAbs)
                            )
                        val updated = if (uiState.trackpadTextLayout == null || !rangeDragAlreadyActive2) {
                            buildLiveTrackpadTextLayout(
                                overrideCaretAbs = if (mode != TrackpadInteractionMode.CURSOR) trackpadSelectionAnchorAbs else null,
                            )
                        } else {
                            null
                        }
                        if (mode == TrackpadInteractionMode.CURSOR &&
                            updated != null &&
                            updated.hasAbsoluteOffsets &&
                            cx2 != null &&
                            cy2 != null &&
                            trackpadServo.anchorCount() == 0
                        ) {
                            trackpadServo.recordHostAnchor(updated.caretOffset, cx2, cy2)
                        }
                        uiState = uiState.copy(
                            liveCursorX = cx2 ?: uiState.liveCursorX,
                            liveCursorY = cy2 ?: uiState.liveCursorY,
                            trackpadCursorX = uiState.trackpadCursorX ?: cx2,
                            trackpadCursorY = uiState.trackpadCursorY ?: cy2,
                            trackpadTextLayout = updated ?: uiState.trackpadTextLayout,
                        )
                    }
                }
            } else {
                trackpadLayoutJob?.cancel()
                trackpadRangeGestureJob?.cancel()
                pendingRangePointer = null
                trackpadHostHitTestOwnedFocus = false
                trackpadRangeAnchorScreenX = null
                trackpadRangeAnchorScreenY = null
                val prevMode = trackpadModeInternal
                val prevAnchor = trackpadSelectionAnchorAbs
                trackpadServo.reset()
                trackpadLockedLineY = null
                lastTrackpadMoveWasHorizontal = false
                lastHorizontalDir = 0
                softWrapBlockedDir = 0
                softWrapBounceRemaining = 0
                lastTrackpadEdgeScrollDirY = 0
                lastTrackpadLiveSelectFocusAbs = -1
                trackpadModeInternal = TrackpadInteractionMode.CURSOR
                trackpadSelectionAnchorAbs = null
                trackpadSelectionFocusAbs = null
                // If DELETE_SELECT was cancelled without a clean release, delete NOTHING and restore caret!
                if (prevMode == TrackpadInteractionMode.DELETE_SELECT && prevAnchor != null) {
                    currentInputConnection?.let { applyFocusSafeSelection(it, prevAnchor) }
                }
                if (uiState.trackpadActive ||
                    uiState.trackpadCursorX != null ||
                    uiState.trackpadCursorY != null ||
                    uiState.trackpadTextLayout != null ||
                    uiState.trackpadSelectionAnchorAbs != null
                ) {
                    uiState = uiState.copy(
                        trackpadActive = false,
                        trackpadMode = TrackpadInteractionMode.CURSOR,
                        trackpadSelectionAnchorAbs = null,
                        trackpadSelectionFocusAbs = null,
                        trackpadRangeAnchorWindowX = null,
                        trackpadRangeAnchorWindowY = null,
                        trackpadCursorX = null,
                        trackpadCursorY = null,
                        trackpadTextLayout = null,
                    )
                }
                forceCompletedSelectionRange = null
            }
        }

        override fun onTrackpadForceSelectionChanged(
            pressed: Boolean,
            hoverTarget: TrackpadHoverTarget?,
            edgeScrollOwnedOffset: Boolean,
        ) {
            if (!uiState.trackpadActive) return
            val ic = currentInputConnection ?: return
            val layout = uiState.trackpadTextLayout
            val liveWin = readLiveTextWindow(ic)
            val liveBase = when {
                liveWin != null && liveWin.hasAbsoluteOffsets -> liveWin.baseOffset
                layout != null && layout.hasAbsoluteOffsets -> layout.baseOffset
                else -> 0
            }
            val liveEndAbs = when {
                liveWin != null && liveWin.hasAbsoluteOffsets -> liveWin.baseOffset + liveWin.fullText.length
                layout != null && layout.hasAbsoluteOffsets -> layout.baseOffset + layout.totalTextLength
                else -> Int.MAX_VALUE
            }

            if (pressed) {
                // Mac Force Touch PRESS_DOWN: anchor selection at current cursor/hover spot and switch to SELECT!
                forceCompletedSelectionRange = null
                val anchorAbs = when {
                    edgeScrollOwnedOffset && trackpadSelectionFocusAbs != null ->
                        trackpadSelectionFocusAbs!!.coerceIn(liveBase, liveEndAbs)
                    hoverTarget != null &&
                        hoverTarget.mode != TrackpadHoverMode.FREE_RETICLE &&
                        layout?.hasAbsoluteOffsets == true -> {
                        if (hoverTarget.isAtSentenceEnd) liveEndAbs
                        else (layout.baseOffset + hoverTarget.targetOffset).coerceIn(liveBase, liveEndAbs)
                    }
                    trackpadSelectionFocusAbs != null -> trackpadSelectionFocusAbs!!.coerceIn(liveBase, liveEndAbs)
                    liveWin != null && liveWin.hasAbsoluteOffsets ->
                        (liveWin.baseOffset + liveWin.caretOffset).coerceIn(liveBase, liveEndAbs)
                    latestKnownSelStart >= 0 -> latestKnownSelStart.coerceIn(liveBase, liveEndAbs)
                    else -> 0
                }
                trackpadModeInternal = TrackpadInteractionMode.SELECT
                trackpadSelectionAnchorAbs = anchorAbs
                trackpadSelectionFocusAbs = anchorAbs
                lastTrackpadLiveSelectFocusAbs = anchorAbs
                trackpadHostHitTestOwnedFocus = false
                pendingRangePointer = null
                trackpadRangeGestureJob?.cancel()
                val decorForForce = window?.window?.decorView
                val winLocForce = IntArray(2)
                decorForForce?.getLocationOnScreen(winLocForce)
                val forceAnchorPt = layout?.resolveCaretPointForAbsoluteOffset(anchorAbs)
                trackpadRangeAnchorScreenX = when {
                    forceAnchorPt != null -> forceAnchorPt.first + winLocForce[0]
                    hoverTarget != null && hoverTarget.mode == TrackpadHoverMode.BETWEEN_CHARS ->
                        hoverTarget.beamX + winLocForce[0]
                    else -> cursorScreenX
                }
                trackpadRangeAnchorScreenY = when {
                    forceAnchorPt != null -> forceAnchorPt.second + winLocForce[1]
                    hoverTarget != null && hoverTarget.mode == TrackpadHoverMode.BETWEEN_CHARS ->
                        (hoverTarget.beamTop + hoverTarget.beamBottom) * 0.5f + winLocForce[1]
                    else -> cursorScreenY
                }
                uiState = uiState.copy(
                    trackpadMode = TrackpadInteractionMode.SELECT,
                    trackpadSelectionAnchorAbs = anchorAbs,
                    trackpadSelectionFocusAbs = anchorAbs,
                    trackpadRangeAnchorWindowX = trackpadRangeAnchorScreenX?.minus(winLocForce[0]),
                    trackpadRangeAnchorWindowY = trackpadRangeAnchorScreenY?.minus(winLocForce[1]),
                )
                applyFocusSafeSelection(ic, anchorAbs)
            } else {
                // Mac Force Touch RELEASE_UP: finalize highlighted range (preserving it if user lifts off!)
                trackpadRangeGestureJob?.cancel()
                pendingRangePointer = null
                val hostOwned = trackpadHostHitTestOwnedFocus
                trackpadHostHitTestOwnedFocus = false
                trackpadRangeAnchorScreenX = null
                trackpadRangeAnchorScreenY = null
                val anchorAbs = (trackpadSelectionAnchorAbs ?: liveBase).coerceIn(liveBase, liveEndAbs)
                val focusAbs = when {
                    (edgeScrollOwnedOffset || hostOwned) && trackpadSelectionFocusAbs != null ->
                        trackpadSelectionFocusAbs!!.coerceIn(liveBase, liveEndAbs)
                    hoverTarget != null &&
                        hoverTarget.mode != TrackpadHoverMode.FREE_RETICLE &&
                        layout?.hasAbsoluteOffsets == true -> {
                        if (hoverTarget.isAtSentenceEnd) liveEndAbs
                        else (layout.baseOffset + hoverTarget.targetOffset).coerceIn(liveBase, liveEndAbs)
                    }
                    trackpadSelectionFocusAbs != null -> trackpadSelectionFocusAbs!!.coerceIn(liveBase, liveEndAbs)
                    else -> anchorAbs
                }
                val lo = minOf(anchorAbs, focusAbs)
                val hi = maxOf(anchorAbs, focusAbs)
                if (hi > lo) {
                    applyFocusSafeRangeSelection(ic, lo, hi)
                    forceCompletedSelectionRange = Pair(lo, hi)
                    latestKnownSelStart = lo
                    latestKnownSelEnd = hi
                    lastTextTapSelStart = lo
                } else {
                    forceCompletedSelectionRange = null
                    applyFocusSafeSelection(ic, anchorAbs)
                }
                trackpadModeInternal = TrackpadInteractionMode.CURSOR
                trackpadSelectionAnchorAbs = null
                trackpadSelectionFocusAbs = focusAbs
                lastTrackpadLiveSelectFocusAbs = -1
                uiState = uiState.copy(
                    trackpadMode = TrackpadInteractionMode.CURSOR,
                    trackpadSelectionAnchorAbs = null,
                    trackpadSelectionFocusAbs = null,
                    trackpadRangeAnchorWindowX = null,
                    trackpadRangeAnchorWindowY = null,
                )
            }
        }

        override fun onTrackpadClearLockedForceSelection() {
            forceCompletedSelectionRange = null
        }

        override fun onTrackpadRangePointerMoved(
            ptrWindowX: Float,
            ptrWindowY: Float,
            fallbackTargetOffset: Int,
            hasAbsoluteOffsets: Boolean,
            mode: TrackpadInteractionMode,
        ) {
            if (!uiState.trackpadActive || uiState.hasActiveClause || mode == TrackpadInteractionMode.CURSOR) return
            val canUseHostGesture = Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE &&
                !hostRangeGestureUnsupportedForEditor &&
                trackpadRangeAnchorScreenX != null &&
                trackpadRangeAnchorScreenY != null &&
                lastTrackpadEdgeScrollDirY == 0
            if (!canUseHostGesture) {
                onTrackpadHoverTargetChanged(fallbackTargetOffset, hasAbsoluteOffsets, mode)
                return
            }
            pendingRangePointer = PendingRangePointer(
                ptrWindowX = ptrWindowX,
                ptrWindowY = ptrWindowY,
                fallbackTargetOffset = fallbackTargetOffset,
                hasAbsoluteOffsets = hasAbsoluteOffsets,
                mode = mode,
            )
            if (trackpadRangeGestureJob?.isActive == true) return
            trackpadRangeGestureJob = serviceScope.launch {
                while (uiState.trackpadActive && trackpadModeInternal != TrackpadInteractionMode.CURSOR) {
                    val req = pendingRangePointer ?: break
                    pendingRangePointer = null
                    val now = SystemClock.uptimeMillis()
                    val waitMs = 28L - (now - lastRangeGestureProbeAtMs)
                    if (waitMs > 0L) {
                        delay(waitMs)
                        // Re-check for a newer coalesced pointer coordinate after pacing delay
                        val newer = pendingRangePointer
                        if (newer != null) {
                            pendingRangePointer = null
                            runHostRangeGestureProbe(newer)
                            continue
                        }
                    }
                    runHostRangeGestureProbe(req)
                }
            }
        }

        override fun onTrackpadHoverTargetChanged(
            targetOffset: Int,
            hasAbsoluteOffsets: Boolean,
            mode: TrackpadInteractionMode,
        ) {
            if (!uiState.trackpadActive || uiState.hasActiveClause || !hasAbsoluteOffsets) return
            val ic = currentInputConnection ?: return
            val layout = uiState.trackpadTextLayout ?: return
            if (layout.totalTextLength <= 0) return

            if (mode.isRangeSelect || mode == TrackpadInteractionMode.DELETE_SELECT) {
                // Non-destructive live range preview: update visual selection & host selection ONLY;
                // DELETE_SELECT NEVER deletes a single character until the user releases!
                lastTrackpadEdgeScrollDirY = 0
                val clampedLocal = targetOffset.coerceIn(0, layout.totalTextLength)
                val absFocus = (layout.baseOffset + clampedLocal).coerceAtLeast(0)
                val anchor = trackpadSelectionAnchorAbs
                    ?: (layout.baseOffset + layout.caretOffset).coerceAtLeast(0)
                trackpadSelectionAnchorAbs = anchor
                trackpadSelectionFocusAbs = absFocus
                if (uiState.trackpadSelectionAnchorAbs != anchor || uiState.trackpadSelectionFocusAbs != absFocus) {
                    uiState = uiState.copy(
                        trackpadSelectionAnchorAbs = anchor,
                        trackpadSelectionFocusAbs = absFocus,
                    )
                }
                if (absFocus != lastTrackpadLiveSelectFocusAbs) {
                    lastTrackpadLiveSelectFocusAbs = absFocus
                    applyFocusSafeRangeSelection(ic, anchor, absFocus)
                }
                return
            }

            val clampedLocal = targetOffset.coerceIn(0, layout.totalTextLength)
            val absOffset = (layout.baseOffset + clampedLocal).coerceAtLeast(0)
            trackpadSelectionFocusAbs = absOffset
            if (targetOffset >= layout.totalTextLength) return
            val probeLocal = targetOffset.coerceIn(0, layout.totalTextLength - 1)
            val now = SystemClock.uptimeMillis()
            if (!trackpadServo.shouldProbe(probeLocal, now)) return
            trackpadServo.markProbeSent(probeLocal, now)
            applyFocusSafeSelection(ic, (layout.baseOffset + probeLocal).coerceAtLeast(0))
        }

        override fun onTrackpadEdgeScrollStep(
            dxChars: Int,
            dyLines: Int,
            mode: TrackpadInteractionMode,
        ) {
            if (!uiState.trackpadActive || (dxChars == 0 && dyLines == 0)) return
            val ic = currentInputConnection ?: return
            val win = readLiveTextWindow(ic) ?: return
            if (!win.hasAbsoluteOffsets || win.fullText.isEmpty()) return

            val layout = uiState.trackpadTextLayout
            val estimatedUnits = layout?.estimatedVisualUnitsPerLine(36) ?: 36
            val currentAbs = when {
                trackpadSelectionFocusAbs != null -> trackpadSelectionFocusAbs!!
                mode == TrackpadInteractionMode.CURSOR && lastTextTapSelStart >= 0 -> lastTextTapSelStart
                else -> win.baseOffset + win.caretOffset
            }
            var nextLocal = (currentAbs - win.baseOffset).coerceIn(0, win.fullText.length)
            if (dyLines != 0) {
                nextLocal = RelativeTrackpadStepResolver.resolveVerticalOffset(
                    fullText = win.fullText,
                    caretOffset = nextLocal,
                    dyLines = dyLines,
                    softWrapVisualUnitsPerLine = estimatedUnits,
                )
            }
            if (dxChars != 0) {
                nextLocal = (nextLocal + dxChars).coerceIn(0, win.fullText.length)
            }
            val nextAbs = (win.baseOffset + nextLocal).coerceIn(win.baseOffset, win.baseOffset + win.fullText.length)
            if (nextAbs == currentAbs) return

            // Viewport is about to scroll: reset pre-scroll servo Y anchors so fresh visible lines render cleanly!
            trackpadServo.reset()
            trackpadRangeGestureJob?.cancel()
            pendingRangePointer = null
            trackpadHostHitTestOwnedFocus = false
            lastTrackpadEdgeScrollDirY = dyLines.coerceIn(-1, 1)

            if (mode == TrackpadInteractionMode.CURSOR) {
                applyFocusSafeSelection(ic, nextAbs)
                trackpadSelectionFocusAbs = nextAbs
                lastTextTapSelStart = nextAbs
                requestRichCursorUpdates()
            } else {
                val anchor = trackpadSelectionAnchorAbs ?: (win.baseOffset + win.caretOffset).coerceAtLeast(0)
                trackpadSelectionAnchorAbs = anchor
                trackpadSelectionFocusAbs = nextAbs
                lastTrackpadLiveSelectFocusAbs = nextAbs
                uiState = uiState.copy(
                    trackpadSelectionAnchorAbs = anchor,
                    trackpadSelectionFocusAbs = nextAbs,
                )
                // Pass (anchor, nextAbs) so Android EditText.bringPointIntoView(end) scrolls to keep focus visible!
                applyFocusSafeRangeSelection(ic, anchor, nextAbs)
                requestRichCursorUpdates()
            }
        }

        override fun onTrackpadRelativeSelectStep(
            dx: Int,
            dy: Int,
            mode: TrackpadInteractionMode,
        ) {
            if (!uiState.trackpadActive || mode == TrackpadInteractionMode.CURSOR || (dx == 0 && dy == 0)) return
            onTrackpadEdgeScrollStep(dxChars = dx, dyLines = dy, mode = mode)
        }

        override fun onTrackpadCommitPointer(
            targetWindowX: Float,
            targetWindowY: Float,
            startWindowX: Float,
            startWindowY: Float,
            hoverTarget: TrackpadHoverTarget?,
            mode: TrackpadInteractionMode,
            releaseRootX: Float?,
            releaseRootY: Float?,
            edgeScrollOwnedOffset: Boolean,
        ) {
            trackpadLayoutJob?.cancel()
            trackpadRangeGestureJob?.cancel()
            pendingRangePointer = null
            val hostHitTestOwned = trackpadHostHitTestOwnedFocus
            trackpadHostHitTestOwnedFocus = false
            trackpadRangeAnchorScreenX = null
            trackpadRangeAnchorScreenY = null
            val snapshotLayout = uiState.trackpadTextLayout
            val capturedAnchorAbs = trackpadSelectionAnchorAbs
            val capturedFocusAbs = trackpadSelectionFocusAbs
            val capturedLockedForceRange = forceCompletedSelectionRange
            forceCompletedSelectionRange = null
            trackpadServo.reset()
            trackpadLockedLineY = null
            lastTrackpadMoveWasHorizontal = false
            lastHorizontalDir = 0
            softWrapBlockedDir = 0
            softWrapBounceRemaining = 0
            lastTrackpadEdgeScrollDirY = 0
            lastTrackpadLiveSelectFocusAbs = -1
            trackpadModeInternal = TrackpadInteractionMode.CURSOR
            trackpadSelectionAnchorAbs = null
            trackpadSelectionFocusAbs = null

            if (uiState.trackpadActive ||
                uiState.trackpadCursorX != null ||
                uiState.trackpadCursorY != null ||
                uiState.trackpadTextLayout != null ||
                uiState.trackpadSelectionAnchorAbs != null
            ) {
                uiState = uiState.copy(
                    trackpadActive = false,
                    trackpadMode = TrackpadInteractionMode.CURSOR,
                    trackpadSelectionAnchorAbs = null,
                    trackpadSelectionFocusAbs = null,
                    trackpadRangeAnchorWindowX = null,
                    trackpadRangeAnchorWindowY = null,
                    trackpadCursorX = null,
                    trackpadCursorY = null,
                    trackpadTextLayout = null,
                )
            }

            // =========================================================================
            // MODE B & C: Text Selection Commit (SELECT) OR Atomic Range Delete (DELETE_SELECT)
            // =========================================================================
            if (mode.isRangeSelect || mode == TrackpadInteractionMode.DELETE_SELECT) {
                val icImmediate = currentInputConnection
                val liveWin = if (icImmediate != null) readLiveTextWindow(icImmediate) else null
                val liveBase = when {
                    liveWin != null && liveWin.hasAbsoluteOffsets -> liveWin.baseOffset
                    snapshotLayout != null && snapshotLayout.hasAbsoluteOffsets -> snapshotLayout.baseOffset
                    else -> 0
                }
                val liveEndAbs = when {
                    liveWin != null && liveWin.hasAbsoluteOffsets -> liveWin.baseOffset + liveWin.fullText.length
                    snapshotLayout != null && snapshotLayout.hasAbsoluteOffsets -> snapshotLayout.baseOffset + snapshotLayout.totalTextLength
                    else -> Int.MAX_VALUE
                }
                val anchorAbs = (capturedAnchorAbs
                    ?: if (liveWin != null && liveWin.hasAbsoluteOffsets) liveWin.baseOffset + liveWin.caretOffset else latestKnownSelStart)
                    .coerceIn(liveBase, liveEndAbs)
                val resolvedFocusAbs = when {
                    (edgeScrollOwnedOffset || hostHitTestOwned) && capturedFocusAbs != null ->
                        capturedFocusAbs.coerceIn(liveBase, liveEndAbs)
                    hoverTarget != null &&
                        hoverTarget.mode != TrackpadHoverMode.FREE_RETICLE &&
                        snapshotLayout?.hasAbsoluteOffsets == true -> {
                        if (hoverTarget.isAtSentenceEnd) {
                            liveEndAbs
                        } else {
                            (snapshotLayout.baseOffset + hoverTarget.targetOffset).coerceIn(liveBase, liveEndAbs)
                        }
                    }
                    capturedFocusAbs != null -> capturedFocusAbs.coerceIn(liveBase, liveEndAbs)
                    else -> anchorAbs
                }

                val selStart = minOf(anchorAbs, resolvedFocusAbs)
                val selEnd = maxOf(anchorAbs, resolvedFocusAbs)

                trackpadLandJob?.cancel()
                trackpadLandJob = serviceScope.launch {
                    flushPendingLettersBeforeControl()
                    cachedClauseLeftContext = null
                    dismissReselectUiIfNeeded()
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    flushSpatialCalibration()

                    val ic = currentInputConnection ?: return@launch
                    if (mode.isRangeSelect) {
                        applyFocusSafeRangeSelection(ic, selStart, selEnd)
                        latestKnownSelStart = selStart
                        latestKnownSelEnd = selEnd
                        lastTextTapSelStart = selEnd
                        val selCount = (selEnd - selStart).coerceAtLeast(0)
                        uiState = uiState.copy(
                            hasTextSelection = selCount > 0,
                            selectedCharCount = selCount,
                            shiftOnce = if (selCount > 0) false else uiState.shiftOnce,
                        )
                        if (selCount > 0) {
                            modifierHold.reset()
                        }
                        requestRichCursorUpdates()
                    } else {
                        // DELETE_SELECT: ONLY delete here on finger release!
                        if (selEnd > selStart) {
                            rescoreJob?.cancel()
                            midSentenceReconcileJob?.cancel()
                            midSentencePreBefore = null
                            quanpinGhostSettleJob?.cancel()
                            cancelActiveLocalOpenJev(liveOnly = true)
                            recentWordTaps.clear()
                            if (uiState.hasActiveClause && engine.isInitialized) {
                                engine.clearComposingKeepHistory()
                            }
                            isApplyingEngineEdit = true
                            lastInternalEditAtMs = SystemClock.uptimeMillis()
                            try {
                                ic.beginBatchEdit()
                                ic.setSelection(selStart, selEnd)
                                ic.commitText("", 1)
                                ic.endBatchEdit()
                            } catch (_: Throwable) {
                                // Fallback: deleteSurroundingText if host rejected setSelection+commitText
                                try {
                                    ic.deleteSurroundingText(selEnd - selStart, 0)
                                } catch (_: Throwable) {
                                    // Ignore transient host rejection
                                }
                            } finally {
                                lastInternalEditAtMs = SystemClock.uptimeMillis()
                                isApplyingEngineEdit = false
                            }
                            latestKnownSelStart = selStart
                            latestKnownSelEnd = selStart
                            lastTextTapSelStart = selStart
                            lastTrackpadCommittedAbsOffset = selStart
                            uiState = uiState.copy(
                                hasActiveClause = false,
                                hasUncertain = false,
                                composingText = "",
                                ghostKey = "",
                            )
                        } else {
                            // User slid back to starting point -> cancel without deleting anything!
                            applyFocusSafeSelection(ic, anchorAbs)
                            latestKnownSelStart = anchorAbs
                            latestKnownSelEnd = anchorAbs
                            lastTextTapSelStart = anchorAbs
                        }
                        requestRichCursorUpdates()
                    }
                }
                return
            }

            // =========================================================================
            // MODE A: Standard Spacebar Cursor Trackpad Commit
            // (If user just completed a Force Touch selection via RELEASE_UP and lifted off,
            //  preserve that exact selection range & open the Selection Edit Panel!)
            // =========================================================================
            if (capturedLockedForceRange != null && capturedLockedForceRange.second > capturedLockedForceRange.first) {
                val (selStart, selEnd) = capturedLockedForceRange
                val icLock = currentInputConnection
                if (icLock != null) {
                    applyFocusSafeRangeSelection(icLock, selStart, selEnd)
                }
                latestKnownSelStart = selStart
                latestKnownSelEnd = selEnd
                lastTextTapSelStart = selStart
                lastTrackpadCommittedAbsOffset = selEnd
                uiState = uiState.copy(
                    hasTextSelection = true,
                    selectedCharCount = selEnd - selStart,
                )
                requestRichCursorUpdates()
                return
            }

            val decorView = window?.window?.decorView
            val winLoc = IntArray(2)
            if (decorView != null) {
                decorView.getLocationOnScreen(winLoc)
            }
            val targetScreenX = targetWindowX + winLoc[0]
            val targetScreenY = targetWindowY + winLoc[1]
            val openHoneycomb = !edgeScrollOwnedOffset && hoverTarget?.mode == TrackpadHoverMode.ON_CHAR

            // Synchronously commit Tier 0 offset & arm post-trackpad selection catcher right away so
            // an immediate re-press (< 100ms after lift) starts from the exact landed offset with ZERO race!
            var syncLandedOffset = -1
            val icSync = currentInputConnection
            if (icSync != null && !uiState.hasActiveClause) {
                if (edgeScrollOwnedOffset && capturedFocusAbs != null) {
                    applyFocusSafeSelection(icSync, capturedFocusAbs)
                    syncLandedOffset = capturedFocusAbs
                    lastTextTapSelStart = capturedFocusAbs
                    lastTrackpadCommittedAbsOffset = capturedFocusAbs
                } else if (hoverTarget != null &&
                    hoverTarget.mode != TrackpadHoverMode.FREE_RETICLE &&
                    snapshotLayout?.hasAbsoluteOffsets == true
                ) {
                    val liveWin = readLiveTextWindow(icSync)
                    val liveBase = if (liveWin != null && liveWin.hasAbsoluteOffsets) liveWin.baseOffset else snapshotLayout.baseOffset
                    val liveEndAbs = if (liveWin != null && liveWin.hasAbsoluteOffsets) {
                        liveWin.baseOffset + liveWin.fullText.length
                    } else {
                        snapshotLayout.baseOffset + snapshotLayout.totalTextLength
                    }
                    val desiredOffset = if (hoverTarget.isAtSentenceEnd) {
                        liveEndAbs
                    } else {
                        (snapshotLayout.baseOffset + hoverTarget.targetOffset).coerceIn(liveBase, liveEndAbs)
                    }
                    applyFocusSafeSelection(icSync, desiredOffset)
                    syncLandedOffset = desiredOffset
                    lastTextTapSelStart = desiredOffset
                    lastTrackpadCommittedAbsOffset = desiredOffset
                }
            }

            trackpadLandJob?.cancel()
            trackpadLandJob = serviceScope.launch {
                flushPendingLettersBeforeControl()
                cachedClauseLeftContext = null
                val hadReselect = uiState.reselectActive
                dismissReselectUiIfNeeded()
                lastInternalEditAtMs = SystemClock.uptimeMillis()
                flushSpatialCalibration()

                if (hadReselect && !uiState.hasActiveClause && engine.isInitialized) {
                    engine.closeReselect()
                }
                if (commitActiveClauseAndEnqueueRescore()) {
                    requestRichCursorUpdates()
                    awaitNextCursorAnchor(36L)
                }

                val ic = currentInputConnection ?: return@launch
                var landedOffset = syncLandedOffset
                var landed = syncLandedOffset >= 0

                // Tier 0 (0ms Exact Direct Offset, 100% Focus-Safe): jump directly via ic.setSelection()
                // (NEVER sends DPAD/MOVE_END keys -> mathematically impossible to escape focus & hide keyboard!).
                if (!landed &&
                    hoverTarget != null &&
                    hoverTarget.mode != TrackpadHoverMode.FREE_RETICLE &&
                    snapshotLayout?.hasAbsoluteOffsets == true
                ) {
                    val liveWin = readLiveTextWindow(ic)
                    val liveBase = if (liveWin != null && liveWin.hasAbsoluteOffsets) liveWin.baseOffset else snapshotLayout.baseOffset
                    val liveEndAbs = if (liveWin != null && liveWin.hasAbsoluteOffsets) {
                        liveWin.baseOffset + liveWin.fullText.length
                    } else {
                        snapshotLayout.baseOffset + snapshotLayout.totalTextLength
                    }
                    val desiredOffset = if (hoverTarget.isAtSentenceEnd) {
                        liveEndAbs
                    } else {
                        (snapshotLayout.baseOffset + hoverTarget.targetOffset).coerceIn(liveBase, liveEndAbs)
                    }
                    applyFocusSafeSelection(ic, desiredOffset)
                    landedOffset = desiredOffset
                    lastTextTapSelStart = desiredOffset
                    lastTrackpadCommittedAbsOffset = desiredOffset
                    landed = true
                }

                if (!landed) {
                    if (hoverTarget?.isAtSentenceEnd == true) {
                        landed = tryLandAtSentenceEnd(ic)
                    } else {
                        landed = tryLandViaVisualServoing(
                            ic = ic,
                            targetScreenX = targetScreenX,
                            targetScreenY = targetScreenY,
                            landOnCharLeft = openHoneycomb,
                        )
                        if (!landed) {
                            landed = tryLandViaSelectGesture(ic, targetScreenX, targetScreenY)
                        }
                        if (!landed) {
                            // Focus-safe relative ic.setSelection fallback when host provides zero
                            // CursorAnchorInfo (e.g. Chrome WebAPK returning NaN): ZERO DPAD keys ->
                            // impossible to escape focus, while still moving the caret where dragged!
                            val liveWin = readLiveTextWindow(ic)
                            if (liveWin != null && liveWin.hasAbsoluteOffsets && liveWin.fullText.isNotEmpty()) {
                                val density = resources.displayMetrics.density
                                val dxChars = ((targetWindowX - startWindowX) / (16f * density)).toInt().coerceIn(-30, 30)
                                val dyLines = ((targetWindowY - startWindowY) / (28f * density)).toInt().coerceIn(-6, 6)
                                var localTarget = liveWin.caretOffset
                                if (dyLines != 0) {
                                    localTarget = RelativeTrackpadStepResolver.resolveVerticalOffset(
                                        fullText = liveWin.fullText,
                                        caretOffset = localTarget,
                                        dyLines = dyLines,
                                    )
                                }
                                if (dxChars != 0) {
                                    localTarget = (localTarget + dxChars).coerceIn(0, liveWin.fullText.length)
                                }
                                val absTarget = (liveWin.baseOffset + localTarget)
                                    .coerceIn(liveWin.baseOffset, liveWin.baseOffset + liveWin.fullText.length)
                                if (absTarget != liveWin.baseOffset + liveWin.caretOffset) {
                                    applyFocusSafeSelection(ic, absTarget)
                                    lastTextTapSelStart = absTarget
                                    landed = true
                                }
                            }
                        }
                    }
                    // NEVER fall back to blind KEYCODE_DPAD_* / KEYCODE_MOVE_END from trackpad commit:
                    // sending directional KeyEvents past the editor boundary triggers ViewRootImpl.focusSearch(),
                    // steals focus onto buttons below/beside the input box, and hides the keyboard!
                    landedOffset = lastTextTapSelStart
                    if (landedOffset >= 0) {
                        lastTrackpadCommittedAbsOffset = landedOffset
                    }
                }

                requestRichCursorUpdates()

                // Two-State UX on Release:
                // - ON_CHAR: Highlighted character box -> immediately open Honeycomb for THAT char!
                // - BETWEEN_CHARS: Vertical I-beam line -> move cursor ONLY (and allow immediate re-press to select text!)
                if (openHoneycomb && hoverTarget != null) {
                    val anchorX = hoverTarget.wordBox?.centerX ?: hoverTarget.charBox?.centerX ?: targetWindowX
                    val anchorY = hoverTarget.wordBox?.centerY ?: hoverTarget.charBox?.centerY ?: targetWindowY
                    openHoneycombAtCurrentCursor(
                        allowEndFallback = false,
                        knownSelStart = landedOffset,
                        overrideAnchorX = anchorX,
                        overrideAnchorY = anchorY,
                    )
                }
            }
        }

        override fun onOpenHoneycombFromCatcher(
            tapX: Float?,
            tapY: Float?,
            caretAnchorX: Float?,
            caretAnchorY: Float?,
            preferLeftChar: Boolean,
        ) {
            var resolvedSelStart = when {
                lastTextTapSelStart >= 0 -> lastTextTapSelStart
                latestKnownSelStart >= 0 && latestKnownSelStart == latestKnownSelEnd -> latestKnownSelStart
                else -> -1
            }
            val resolvedCandidatesStart =
                if (lastTapCandidatesStart >= 0) lastTapCandidatesStart else latestKnownCandidatesStart
            val resolvedCandidatesEnd =
                if (lastTapCandidatesEnd > lastTapCandidatesStart) lastTapCandidatesEnd else latestKnownCandidatesEnd
            var resolvedAnchorX = caretAnchorX ?: tapX
            var resolvedAnchorY = caretAnchorY ?: tapY

            if (preferLeftChar) {
                val ic = currentInputConnection
                if (ic != null) {
                    isApplyingEngineEdit = true
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    try {
                        val ext = try {
                            ic.getExtractedText(ExtractedTextRequest(), 0)
                        } catch (_: Throwable) {
                            null
                        }
                        when {
                            ext != null && ext.selectionStart > 0 -> {
                                val target = ext.selectionStart - 1
                                ic.setSelection(target, target)
                                resolvedSelStart = target
                            }
                            resolvedSelStart > 0 -> {
                                val target = resolvedSelStart - 1
                                ic.setSelection(target, target)
                                resolvedSelStart = target
                            }
                            else -> sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
                        }
                    } finally {
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        isApplyingEngineEdit = false
                    }
                    if (resolvedSelStart >= 0) {
                        lastTextTapSelStart = resolvedSelStart
                    }
                }
            } else if (tapX != null && tapY != null) {
                val ic = currentInputConnection
                val layout = buildLiveTrackpadTextLayout()
                val beforeCh = ic?.getTextBeforeCursor(1, 0)?.toString()?.firstOrNull()
                val afterCh = ic?.getTextAfterCursor(1, 0)?.toString()?.firstOrNull()
                val resolution = DirectTapCharResolver.resolve(
                    layout = layout,
                    tapWindowX = tapX,
                    tapWindowY = tapY,
                    caretWindowX = caretAnchorX,
                    fallbackHasCharLeft = beforeCh != null && !beforeCh.isWhitespace(),
                    fallbackHasCharRight = afterCh != null && !afterCh.isWhitespace(),
                    leftBiasThresholdPx = 3f * resources.displayMetrics.density,
                )
                resolvedAnchorX = resolution.anchorX
                resolvedAnchorY = resolution.anchorY

                if (resolution.needsCaretMove && ic != null) {
                    isApplyingEngineEdit = true
                    lastInternalEditAtMs = SystemClock.uptimeMillis()
                    try {
                        if (layout != null && resolution.targetOffset != null) {
                            val targetOffset = resolution.targetOffset
                            if (layout.hasAbsoluteOffsets) {
                                val absTarget = (layout.baseOffset + targetOffset).coerceAtLeast(0)
                                ic.setSelection(absTarget, absTarget)
                                resolvedSelStart = absTarget
                            } else {
                                val delta = targetOffset - layout.caretOffset
                                val steps = kotlin.math.abs(delta).coerceAtMost(8)
                                val keyCode = if (delta < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
                                repeat(steps) { sendDownUpKeyEvents(keyCode) }
                                if (resolvedSelStart >= 0) {
                                    resolvedSelStart = (resolvedSelStart + delta).coerceAtLeast(0)
                                }
                            }
                        } else if (resolution.shiftLeftByOne) {
                            val ext = try {
                                ic.getExtractedText(ExtractedTextRequest(), 0)
                            } catch (_: Throwable) {
                                null
                            }
                            if (ext != null && ext.selectionStart > 0) {
                                val target = ext.selectionStart - 1
                                ic.setSelection(target, target)
                                resolvedSelStart = target
                            } else if (resolvedSelStart > 0) {
                                val target = resolvedSelStart - 1
                                ic.setSelection(target, target)
                                resolvedSelStart = target
                            } else {
                                sendDownUpKeyEvents(KeyEvent.KEYCODE_DPAD_LEFT)
                            }
                        }
                    } finally {
                        lastInternalEditAtMs = SystemClock.uptimeMillis()
                        isApplyingEngineEdit = false
                    }
                    if (resolvedSelStart >= 0) {
                        lastTextTapSelStart = resolvedSelStart
                    }
                }
            }

            openHoneycombAtCurrentCursor(
                allowEndFallback = true,
                knownSelStart = resolvedSelStart,
                knownCandidatesStart = resolvedCandidatesStart,
                knownCandidatesEnd = resolvedCandidatesEnd,
                overrideAnchorX = resolvedAnchorX,
                overrideAnchorY = resolvedAnchorY,
            )
        }
    }

    private data class LiveTextWindow(
        val fullText: String,
        val caretOffset: Int,
        val selectionEnd: Int = caretOffset,
        val baseOffset: Int,
        val hasAbsoluteOffsets: Boolean,
    )

    private fun configureTrackpadMeasurePaint(textSizePx: Float) {
        trackpadMeasurePaint.textSize = textSizePx
        trackpadMeasurePaint.letterSpacing = cursorEditorLetterSpacing
        trackpadMeasurePaint.textScaleX = cursorEditorTextScaleX
        val baseFamily = cursorEditorFontFamily?.takeIf { it.isNotBlank() }
        val baseTypeface = if (baseFamily != null) {
            Typeface.create(baseFamily, cursorEditorTextStyle)
        } else {
            Typeface.defaultFromStyle(cursorEditorTextStyle)
        }
        val effectiveTypeface = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P && cursorEditorFontWeight in 100..1000) {
            val isItalic = (cursorEditorTextStyle and Typeface.ITALIC) != 0
            Typeface.create(baseTypeface, cursorEditorFontWeight, isItalic)
        } else {
            baseTypeface
        }
        trackpadMeasurePaint.typeface = effectiveTypeface
    }

    private fun readLiveTextWindow(ic: InputConnection): LiveTextWindow? {
        val extracted = try {
            ic.getExtractedText(ExtractedTextRequest(), 0)
        } catch (_: Throwable) {
            null
        }
        if (extracted?.text != null && extracted.selectionStart >= 0) {
            val text = extracted.text.toString()
            val selStart = extracted.selectionStart.coerceIn(0, text.length)
            val selEnd = if (extracted.selectionEnd >= 0) {
                extracted.selectionEnd.coerceIn(0, text.length)
            } else {
                selStart
            }
            return LiveTextWindow(
                fullText = text,
                caretOffset = selStart,
                selectionEnd = selEnd,
                baseOffset = extracted.startOffset.coerceAtLeast(0),
                hasAbsoluteOffsets = true,
            )
        }
        // Tier 0B (Android 12+ / API 31+): Chrome, WebView, Gemini, Gmail, and Compose BasicTextField
        // often return null for getExtractedText() while providing surrounding text. Even when
        // surrounding.offset == -1, recover exact baseOffset from CursorAnchorInfo.selectionStart
        // or <500 prefix proof so Tier 0 direct ic.setSelection() works with ZERO DPAD keys!
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val surrounding = try {
                ic.getSurroundingText(4000, 4000, 0)
            } catch (_: Throwable) {
                null
            }
            if (surrounding != null) {
                val text = surrounding.text.toString()
                val sel = surrounding.selectionStart
                if (sel >= 0) {
                    val safeSel = sel.coerceIn(0, text.length)
                    val safeEnd = if (surrounding.selectionEnd >= 0) {
                        surrounding.selectionEnd.coerceIn(0, text.length)
                    } else {
                        safeSel
                    }
                    val resolvedBase = CursorMoveGuard.resolveLiveWindowBaseOffset(
                        reportedOffset = surrounding.offset,
                        caretInWindow = safeSel,
                        lastAnchorSelStart = lastCursorAnchorSelStart,
                        requestedBeforeLen = 4000,
                    )
                    return LiveTextWindow(
                        fullText = text,
                        caretOffset = safeSel,
                        selectionEnd = safeEnd,
                        baseOffset = resolvedBase ?: 0,
                        hasAbsoluteOffsets = resolvedBase != null,
                    )
                }
            }
        }
        val before = try {
            ic.getTextBeforeCursor(1000, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val selected = try {
            ic.getSelectedText(0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val after = try {
            ic.getTextAfterCursor(1000, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val combined = before + selected + after
        if (combined.isEmpty()) return null
        val resolvedBase = CursorMoveGuard.resolveLiveWindowBaseOffset(
            reportedOffset = -1,
            caretInWindow = before.length,
            lastAnchorSelStart = lastCursorAnchorSelStart,
            requestedBeforeLen = 1000,
        )
        return LiveTextWindow(
            fullText = combined,
            caretOffset = before.length,
            selectionEnd = before.length + selected.length,
            baseOffset = resolvedBase ?: 0,
            hasAbsoluteOffsets = resolvedBase != null,
        )
    }

    private fun buildLiveTrackpadTextLayout(
        overrideFocusAbs: Int? = null,
        edgeScrollDirY: Int = 0,
        overrideCaretAbs: Int? = null,
    ): TrackpadTextLayout? {
        val ic = currentInputConnection ?: return null
        val (liveCx, liveCy) = resolveCursorAnchorInImeWindow()

        val win = readLiveTextWindow(ic) ?: return null
        if (win.fullText.isEmpty()) return null

        val decorView = window?.window?.decorView
        val winLoc = IntArray(2)
        if (decorView != null) {
            decorView.getLocationOnScreen(winLoc)
        }
        val winX = winLoc[0].toFloat()
        val winY = winLoc[1].toFloat()

        val visibleLinesWindow = cursorVisibleLineBounds.map { lb ->
            LineBoundsF(
                left = lb.left - winX,
                top = lb.top - winY,
                right = lb.right - winX,
                bottom = lb.bottom - winY,
            )
        }

        val cx: Float
        val cy: Float
        val effectiveCaretOffset: Int
        if (overrideFocusAbs != null && edgeScrollDirY != 0 && visibleLinesWindow.isNotEmpty()) {
            val edgeLine = if (edgeScrollDirY < 0) visibleLinesWindow.first() else visibleLinesWindow.last()
            cx = edgeLine.left
            cy = edgeLine.centerY
            effectiveCaretOffset = (overrideFocusAbs - win.baseOffset).coerceIn(0, win.fullText.length)
        } else {
            if (liveCx == null || liveCy == null) return null
            cx = liveCx
            cy = liveCy
            effectiveCaretOffset = if (overrideCaretAbs != null && win.hasAbsoluteOffsets) {
                (overrideCaretAbs - win.baseOffset).coerceIn(0, win.fullText.length)
            } else {
                win.caretOffset
            }
        }

        val density = resources.displayMetrics.density
        val lineH = if (cursorLineHeightPx > 4f) cursorLineHeightPx else 22f * density
        val textSizePx = when {
            cursorEditorTextSizePx > 6f -> cursorEditorTextSizePx
            cursorLineHeightPx > 8f -> cursorLineHeightPx * 0.67f
            else -> 16f * density
        }
        configureTrackpadMeasurePaint(textSizePx)

        val decorW = (decorView?.width ?: resources.displayMetrics.widthPixels).toFloat()
        val editorWin = cursorEditorBoundsScreen
        val editorBoundsWindow = when {
            editorWin != null && editorWin.width > 4f && editorWin.height > 4f ->
                LineBoundsF(
                    left = editorWin.left - winX,
                    top = editorWin.top - winY,
                    right = editorWin.right - winX,
                    bottom = editorWin.bottom - winY,
                )
            visibleLinesWindow.isNotEmpty() ->
                LineBoundsF(
                    left = visibleLinesWindow.minOf { it.left },
                    top = visibleLinesWindow.first().top,
                    right = visibleLinesWindow.maxOf { it.right },
                    bottom = visibleLinesWindow.last().bottom,
                )
            else -> null
        }
        val vpLeft = if (editorWin != null) (editorWin.left - winX).coerceAtLeast(8f * density) else 16f * density
        val vpRight = if (editorWin != null) (editorWin.right - winX).coerceAtMost(decorW - 8f * density) else (decorW - 16f * density)

        val built = TrackpadTextLayoutBuilder.build(
            fullText = win.fullText,
            caretOffset = effectiveCaretOffset,
            hasAbsoluteOffsets = win.hasAbsoluteOffsets,
            caretWindowX = cx,
            caretWindowY = cy,
            lineHeightPx = lineH,
            visibleLineBoundsWindow = visibleLinesWindow,
            viewportLeft = vpLeft,
            viewportRight = vpRight,
            measureCharWidth = { s -> trackpadMeasurePaint.measureText(s) },
            measuredLinePitchPx = cursorMeasuredLinePitchPx,
            charWidthCalibrationScale = cursorCharWidthScale,
            hostMetrics = hostTextMetrics,
            winX = winX,
        )?.copy(
            baseOffset = win.baseOffset,
            editorBoundsWindow = editorBoundsWindow,
        )
        return if (uiState.trackpadActive &&
            trackpadModeInternal == TrackpadInteractionMode.CURSOR &&
            built != null &&
            built.hasAbsoluteOffsets
        ) {
            trackpadServo.applyAnchorsToLayout(built)
        } else {
            built
        }
    }

    private fun visualWidthUnits(s: String): Int {
        var units = 0
        for (ch in s) {
            units += if (ch.code > 0x7F) 2 else 1
        }
        return units
    }

    private fun requestRichCursorUpdates() {
        val ic = currentInputConnection ?: return
        var accepted = false
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            var filter = InputConnection.CURSOR_UPDATE_FILTER_INSERTION_MARKER or
                InputConnection.CURSOR_UPDATE_FILTER_CHARACTER_BOUNDS or
                InputConnection.CURSOR_UPDATE_FILTER_EDITOR_BOUNDS or
                InputConnection.CURSOR_UPDATE_FILTER_TEXT_APPEARANCE
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                filter = filter or InputConnection.CURSOR_UPDATE_FILTER_VISIBLE_LINE_BOUNDS
            }
            accepted = ic.requestCursorUpdates(
                InputConnection.CURSOR_UPDATE_IMMEDIATE or InputConnection.CURSOR_UPDATE_MONITOR,
                filter,
            )
        }
        // CRITICAL: Many WebView/Chrome/WeChat/custom InputConnections return `false` on the
        // 2-arg API 33+ filter overload without delegating to the 1-arg method! Always fall back!
        if (!accepted) {
            ic.requestCursorUpdates(
                InputConnection.CURSOR_UPDATE_IMMEDIATE or InputConnection.CURSOR_UPDATE_MONITOR
            )
        }
    }

    private suspend fun awaitNextCursorAnchor(timeoutMs: Long): Boolean {
        val waiter = CompletableDeferred<Unit>()
        cursorAnchorWaiter = waiter
        val got = withTimeoutOrNull(timeoutMs) {
            waiter.await()
            true
        } ?: false
        if (cursorAnchorWaiter === waiter) {
            cursorAnchorWaiter = null
        }
        return got
    }

    private fun applyFocusSafeSelection(ic: InputConnection, absPos: Int): Boolean {
        val safePos = absPos.coerceAtLeast(0)
        isApplyingEngineEdit = true
        lastInternalEditAtMs = SystemClock.uptimeMillis()
        return try {
            ic.setSelection(safePos, safePos)
        } catch (_: Throwable) {
            false
        } finally {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            isApplyingEngineEdit = false
        }
    }

    private fun applyFocusSafeRangeSelection(ic: InputConnection, startAbs: Int, endAbs: Int): Boolean {
        val safeStart = startAbs.coerceAtLeast(0)
        val safeEnd = endAbs.coerceAtLeast(0)
        isApplyingEngineEdit = true
        lastInternalEditAtMs = SystemClock.uptimeMillis()
        return try {
            ic.setSelection(safeStart, safeEnd)
        } catch (_: Throwable) {
            false
        } finally {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            isApplyingEngineEdit = false
        }
    }

    private fun tryLandAtSentenceEnd(ic: InputConnection): Boolean {
        // 100% Focus-Safe Direct Selection ONLY — NEVER sends KEYCODE_MOVE_END or KEYCODE_DPAD_RIGHT
        // (both can leave touch mode / trigger ViewRootImpl.focusSearch and hide the keyboard!).
        val win = readLiveTextWindow(ic)
        if (win != null && win.hasAbsoluteOffsets) {
            val endPos = win.baseOffset + win.fullText.length
            applyFocusSafeSelection(ic, endPos)
            lastTextTapSelStart = endPos
            return true
        }
        val beforeAll = try {
            ic.getTextBeforeCursor(4000, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        val afterAll = try {
            ic.getTextAfterCursor(4000, 0)?.toString().orEmpty()
        } catch (_: Throwable) {
            ""
        }
        if (!CursorMoveGuard.hasVisibleRemainingText(afterAll)) return true
        val baseOffset = CursorMoveGuard.resolveLiveWindowBaseOffset(
            reportedOffset = -1,
            caretInWindow = beforeAll.length,
            lastAnchorSelStart = lastCursorAnchorSelStart,
            requestedBeforeLen = 4000,
        )
        if (baseOffset != null) {
            val estEnd = baseOffset + beforeAll.length + afterAll.length
            applyFocusSafeSelection(ic, estEnd)
            lastTextTapSelStart = estEnd
        }
        return true
    }

    private suspend fun runHostRangeGestureProbe(req: PendingRangePointer) {
        if (!uiState.trackpadActive || trackpadModeInternal == TrackpadInteractionMode.CURSOR) return
        val ic = currentInputConnection ?: return
        val anchorX = trackpadRangeAnchorScreenX
        val anchorY = trackpadRangeAnchorScreenY
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE ||
            hostRangeGestureUnsupportedForEditor ||
            anchorX == null ||
            anchorY == null
        ) {
            keyboardCallbacks.onTrackpadHoverTargetChanged(req.fallbackTargetOffset, req.hasAbsoluteOffsets, req.mode)
            return
        }

        val layout = uiState.trackpadTextLayout
        val anchor = trackpadSelectionAnchorAbs
            ?: if (layout != null && layout.hasAbsoluteOffsets) (layout.baseOffset + layout.caretOffset).coerceAtLeast(0) else null
            ?: return
        trackpadSelectionAnchorAbs = anchor

        val decorView = window?.window?.decorView
        val winLoc = IntArray(2)
        decorView?.getLocationOnScreen(winLoc)
        val ptrScreenX = req.ptrWindowX + winLoc[0]
        val ptrScreenY = req.ptrWindowY + winLoc[1]
        val density = resources.displayMetrics.density
        val lineH = if (cursorLineHeightPx > 4f) cursorLineHeightPx else 22f * density

        val spec = RangeGestureAreaResolver.buildSpec(
            anchorScreenX = anchorX,
            anchorScreenY = anchorY,
            ptrScreenX = ptrScreenX,
            ptrScreenY = ptrScreenY,
            visibleLinesScreen = cursorVisibleLineBounds,
            lineHeightPx = lineH,
            density = density,
        )
        lastRangeGestureProbeAtMs = SystemClock.uptimeMillis()

        if (spec.cancelToAnchor) {
            // Do NOT mark `trackpadHostHitTestOwnedFocus = true` here — no SelectRangeGesture
            // succeeded yet, so if a subsequent move hits an unsupported area it must fall back!
            trackpadSelectionFocusAbs = anchor
            if (uiState.trackpadSelectionAnchorAbs != anchor || uiState.trackpadSelectionFocusAbs != anchor) {
                uiState = uiState.copy(
                    trackpadSelectionAnchorAbs = anchor,
                    trackpadSelectionFocusAbs = anchor,
                )
            }
            if (lastTrackpadLiveSelectFocusAbs != anchor) {
                lastTrackpadLiveSelectFocusAbs = anchor
                applyFocusSafeSelection(ic, anchor)
            }
            return
        }

        // CRITICAL: AOSP TextView requires selectionStartArea <= selectionEndArea in reading order;
        // always pass `spec.orderedStartArea` (earlier) and `spec.orderedEndArea` (later)!
        val firstArea = spec.orderedStartArea
        val secondArea = spec.orderedEndArea
        val gesture = SelectRangeGesture.Builder()
            .setSelectionStartArea(
                RectF(firstArea.left, firstArea.top, firstArea.right, firstArea.bottom)
            )
            .setSelectionEndArea(
                RectF(secondArea.left, secondArea.top, secondArea.right, secondArea.bottom)
            )
            .setGranularity(HandwritingGesture.GRANULARITY_CHARACTER)
            .build()

        val resultDeferred = CompletableDeferred<Int>()
        isApplyingEngineEdit = true
        lastInternalEditAtMs = SystemClock.uptimeMillis()
        val code = try {
            ic.performHandwritingGesture(gesture, mainExecutor) { res ->
                resultDeferred.complete(res)
            }
            withTimeoutOrNull(90L) { resultDeferred.await() }
                ?: InputConnection.HANDWRITING_GESTURE_RESULT_FAILED
        } catch (_: Throwable) {
            InputConnection.HANDWRITING_GESTURE_RESULT_UNSUPPORTED
        } finally {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            isApplyingEngineEdit = false
        }

        if (!uiState.trackpadActive || trackpadModeInternal == TrackpadInteractionMode.CURSOR) return

        when (code) {
            InputConnection.HANDWRITING_GESTURE_RESULT_SUCCESS -> {
                val win = readLiveTextWindow(ic)
                if (win != null && win.hasAbsoluteOffsets) {
                    val minAbs = win.baseOffset
                    val maxAbs = win.baseOffset + win.fullText.length
                    val hostLo = minOf(win.baseOffset + win.caretOffset, win.baseOffset + win.selectionEnd)
                    val hostHi = maxOf(win.baseOffset + win.caretOffset, win.baseOffset + win.selectionEnd)
                    val exactFocus = RangeGestureAreaResolver.resolveExactFocus(
                        anchorAbs = anchor,
                        hostLo = hostLo,
                        hostHi = hostHi,
                        spec = spec,
                        minAbs = minAbs,
                        maxAbs = maxAbs,
                    )
                    val wantLo = minOf(anchor, exactFocus)
                    val wantHi = maxOf(anchor, exactFocus)
                    if (hostLo != wantLo || hostHi != wantHi) {
                        applyFocusSafeRangeSelection(ic, anchor, exactFocus)
                    }
                    trackpadHostHitTestOwnedFocus = true
                    trackpadSelectionFocusAbs = exactFocus
                    lastTrackpadLiveSelectFocusAbs = exactFocus
                    if (uiState.trackpadSelectionAnchorAbs != anchor || uiState.trackpadSelectionFocusAbs != exactFocus) {
                        uiState = uiState.copy(
                            trackpadSelectionAnchorAbs = anchor,
                            trackpadSelectionFocusAbs = exactFocus,
                        )
                    }
                }
            }
            InputConnection.HANDWRITING_GESTURE_RESULT_UNSUPPORTED -> {
                hostRangeGestureUnsupportedForEditor = true
                keyboardCallbacks.onTrackpadHoverTargetChanged(req.fallbackTargetOffset, req.hasAbsoluteOffsets, req.mode)
            }
            else -> {
                // Always fall back cleanly when SelectRangeGesture returns FAILED/timeout so
                // selection & deletion NEVER freeze at 0 characters!
                trackpadHostHitTestOwnedFocus = false
                keyboardCallbacks.onTrackpadHoverTargetChanged(req.fallbackTargetOffset, req.hasAbsoluteOffsets, req.mode)
            }
        }
    }

    private suspend fun tryLandViaSelectGesture(
        ic: InputConnection,
        targetScreenX: Float,
        targetScreenY: Float,
    ): Boolean {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.UPSIDE_DOWN_CAKE) return false
        return try {
            val hitHalfPx = (3f * resources.displayMetrics.density).coerceAtLeast(3f)
            val area = RectF(
                targetScreenX - hitHalfPx,
                targetScreenY - hitHalfPx,
                targetScreenX + hitHalfPx,
                targetScreenY + hitHalfPx,
            )
            val gesture = SelectGesture.Builder()
                .setSelectionArea(area)
                .setGranularity(HandwritingGesture.GRANULARITY_CHARACTER)
                .build()
            val resultDeferred = CompletableDeferred<Int>()
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            ic.performHandwritingGesture(gesture, mainExecutor) { code ->
                resultDeferred.complete(code)
            }
            val code = withTimeoutOrNull(140L) { resultDeferred.await() } ?: return false
            if (code != InputConnection.HANDWRITING_GESTURE_RESULT_SUCCESS) return false

            val win = readLiveTextWindow(ic) ?: return false
            if (!win.hasAbsoluteOffsets) return false
            val selStart = win.baseOffset + win.caretOffset
            if (selStart < 0) return false
            applyFocusSafeSelection(ic, selStart)
            lastTextTapSelStart = selStart
            true
        } catch (_: Throwable) {
            false
        }
    }

    private suspend fun tryLandViaVisualServoing(
        ic: InputConnection,
        targetScreenX: Float,
        targetScreenY: Float,
        landOnCharLeft: Boolean = true,
    ): Boolean {
        var curX = cursorScreenX ?: return false
        var curY = cursorScreenY ?: return false
        val initialWin = readLiveTextWindow(ic) ?: return false
        if (!initialWin.hasAbsoluteOffsets) return false

        val minAbs = initialWin.baseOffset
        val maxAbs = initialWin.baseOffset + initialWin.fullText.length
        var curAbs = (initialWin.baseOffset + initialWin.caretOffset).coerceIn(minAbs, maxAbs)
        val density = resources.displayMetrics.density
        val lineH = if (cursorLineHeightPx > 4f) cursorLineHeightPx else 22f * density
        val avgCharW = (lineH * 0.78f).coerceIn(10f * density, 28f * density)

        // Phase A: 100% Focus-Safe Vertical Targeting via ic.setSelection() (ZERO DPAD_UP/DPAD_DOWN keys!)
        val estLineWidthPx = cursorVisibleLineBounds.maxOfOrNull { it.width }
            ?: cursorEditorBoundsScreen?.width
            ?: (resources.displayMetrics.widthPixels * 0.8f)
        val estLineChars = (estLineWidthPx / avgCharW).toInt().coerceIn(8, 36)
        var vSteps = 0
        while (kotlin.math.abs(targetScreenY - curY) > lineH * 0.45f && vSteps < 14) {
            val dir = if (targetScreenY < curY) -1 else 1
            val linesAway = (kotlin.math.abs(targetScreenY - curY) / lineH).toInt().coerceIn(1, 3)
            val step = (estLineChars * linesAway).coerceAtLeast(4)
            val nextAbs = (curAbs + dir * step).coerceIn(minAbs, maxAbs)
            if (nextAbs == curAbs) break

            val prevY = curY
            applyFocusSafeSelection(ic, nextAbs)
            requestRichCursorUpdates()
            awaitNextCursorAnchor(42L)

            val newX = cursorScreenX ?: curX
            val newY = cursorScreenY ?: curY
            curAbs = nextAbs
            curX = newX
            curY = newY
            if ((dir > 0 && curY >= targetScreenY - lineH * 0.45f) ||
                (dir < 0 && curY <= targetScreenY + lineH * 0.45f)
            ) {
                break
            }
            if (kotlin.math.abs(curY - prevY) < lineH * 0.2f && (curAbs == minAbs || curAbs == maxAbs)) {
                break
            }
            vSteps++
        }

        // Phase B: 100% Focus-Safe Horizontal Targeting via ic.setSelection() (ZERO DPAD_LEFT/DPAD_RIGHT keys!)
        val lockedLineY = curY
        val snapTolPx = 2.5f * density
        var hIters = 0
        while (hIters < 50) {
            val diffX = targetScreenX - curX
            if (kotlin.math.abs(diffX) <= snapTolPx) break
            val dir = if (diffX < 0f) -1 else 1
            val availChars = if (dir < 0) curAbs - minAbs else maxAbs - curAbs
            if (availChars <= 0) break

            val absDiff = kotlin.math.abs(diffX)
            val burst = if (absDiff > avgCharW * 3.0f && availChars > 3) {
                kotlin.math.min(4, ((absDiff / avgCharW).toInt() - 1).coerceAtLeast(1))
                    .coerceAtMost(availChars - 1)
            } else {
                1
            }

            val prevX = curX
            val prevAbs = curAbs
            val targetAbs = (prevAbs + dir * burst).coerceIn(minAbs, maxAbs)
            if (targetAbs == prevAbs) break

            applyFocusSafeSelection(ic, targetAbs)
            requestRichCursorUpdates()
            awaitNextCursorAnchor(36L)

            val newX = cursorScreenX ?: break
            val newY = cursorScreenY ?: lockedLineY

            // Prevent soft-wrap spillover onto adjacent visual line
            if (CursorMoveGuard.isVisualLineWrap(lockedLineY, newY, lineH)) {
                applyFocusSafeSelection(ic, prevAbs)
                requestRichCursorUpdates()
                awaitNextCursorAnchor(24L)
                curAbs = prevAbs
                break
            }

            curAbs = targetAbs
            if (kotlin.math.abs(newX - prevX) < 1f) break

            if (burst == 1 && ((dir > 0 && newX >= targetScreenX) || (dir < 0 && newX <= targetScreenX))) {
                val undoDelta = if (landOnCharLeft) {
                    CursorMoveGuard.resolveCharLandingUndo(prevX, newX, targetScreenX, dir)
                } else {
                    if (kotlin.math.abs(prevX - targetScreenX) < kotlin.math.abs(newX - targetScreenX)) {
                        if (dir > 0) -1 else 1
                    } else {
                        0
                    }
                }
                if (undoDelta != 0) {
                    applyFocusSafeSelection(ic, prevAbs)
                    requestRichCursorUpdates()
                    awaitNextCursorAnchor(24L)
                    curAbs = prevAbs
                }
                break
            }

            curX = newX
            hIters++
        }

        lastTextTapSelStart = curAbs
        return true
    }

    private fun registerDndHapticReceiver() {
        if (dndReceiverRegistered) return
        try {
            val filter = IntentFilter(NotificationManager.ACTION_INTERRUPTION_FILTER_CHANGED)
            ContextCompat.registerReceiver(
                this,
                dndFilterReceiver,
                filter,
                ContextCompat.RECEIVER_NOT_EXPORTED,
            )
            dndReceiverRegistered = true
        } catch (e: Throwable) {
            android.util.Log.w("VoidInputIme", "Failed to register DND receiver", e)
        }
    }

    private fun unregisterDndHapticReceiver() {
        if (!dndReceiverRegistered) return
        try {
            unregisterReceiver(dndFilterReceiver)
        } catch (_: Throwable) {
        }
        dndReceiverRegistered = false
    }

    private fun refreshEffectiveHapticEnabled() {
        val next = settings.hapticEnabled && !VoidKeyHaptics.isSystemDndOrSleepActive(this)
        val nextTrackpad = HapticPolicy.shouldEmitTrackpadHaptic(settings.hapticEnabled)
        if (uiState.effectiveHapticEnabled != next || uiState.trackpadHapticEnabled != nextTrackpad) {
            uiState = uiState.copy(
                effectiveHapticEnabled = next,
                trackpadHapticEnabled = nextTrackpad,
            )
        }
    }

    private fun hasRecordAudioPermission(): Boolean {
        return ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) ==
            PackageManager.PERMISSION_GRANTED
    }

    private fun startBuiltInVoiceDictation(lockedImmediately: Boolean) {
        disarmTapCatchers(clearLastTap = true)
        dismissReselectUiIfNeeded()
        rescoreJob?.cancel()
        quanpinGhostSettleJob?.cancel()
        midSentenceReconcileJob?.cancel()
        midSentencePreBefore = null
        cancelActiveLocalOpenJev(liveOnly = true)
        voiceFinishJob?.cancel()

        if (!hasRecordAudioPermission()) {
            try {
                val intent = Intent(this, VoicePermissionActivity::class.java).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(intent)
            } catch (e: Throwable) {
                android.util.Log.w("VoidInputIme", "Failed to launch VoicePermissionActivity", e)
                Toast.makeText(this, "请在系统设置中授予忘筌麦克风权限", Toast.LENGTH_SHORT).show()
            }
            return
        }

        val activeVoiceModelPath = LocalModelManager.resolveActiveModelFile(this, settings)?.absolutePath
        val isOnline = VoiceNetworkMonitor.isOnline(this)
        var chosenRoute = VoiceRoutingPolicy.resolveStartRoute(settings, isOnline)
        val localReady = !activeVoiceModelPath.isNullOrBlank() && OpenJevNative.isAvailable

        val initialStage = if (lockedImmediately) {
            VoiceDictationStage.LISTENING_LOCKED
        } else {
            VoiceDictationStage.LISTENING_PTT
        }

        if (chosenRoute == VoiceExecutionRoute.GEMINI_AUDIO_DIRECT) {
            cancelInFlightVoiceChunks()
            voiceCompletedChunks.set(0)
            setVoiceKeepScreenOn(true)
            voiceInitialLeftContext = try {
                currentInputConnection?.getTextBeforeCursor(160, 0)?.toString().orEmpty()
            } catch (_: Throwable) {
                ""
            }
            // Pre-warm DNS + TLS keep-alive while the user starts speaking (~150-300ms faster finish)
            val prewarmBaseUrl = settings.voiceGeminiBaseUrl
            serviceScope.launch {
                GeminiVoiceClient.prewarmConnection(prewarmBaseUrl)
            }

            val capturedApiKey = settings.voiceGeminiApiKey
            val capturedModel = settings.voiceGeminiModel
            val capturedBaseUrl = settings.voiceGeminiBaseUrl
            val capturedCtx = voiceInitialLeftContext

            val wavRec = PcmWavRecorder(
                onAudioLevel = { level ->
                    if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                        uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
                    ) {
                        uiState = uiState.copy(voiceAudioLevel = level)
                    }
                },
                onBackgroundChunkReady = { chunkIndex, pcmBytes ->
                    // Compress to 10x smaller ADTS AAC immediately (releasing raw PCM right away)
                    // and upload with bounded concurrency (max 2 in-flight) so 1-10 min monologues
                    // keep RAM < 1 MB and never hit Gemini 429 burst limits.
                    val deferred = serviceScope.async(Dispatchers.IO) {
                        try {
                            val encoded = FastVoiceAudioEncoder.encodePcm16Mono(pcmBytes)
                            val resultText = voiceUploadSemaphore.withPermit {
                                val prevText = if (chunkIndex > 0) {
                                    voiceChunkResults[chunkIndex - 1]?.let { prev ->
                                        if (prev.isCompleted && !prev.isCancelled) {
                                            runCatching { prev.await() }.getOrNull().orEmpty()
                                        } else {
                                            ""
                                        }
                                    }.orEmpty()
                                } else {
                                    ""
                                }
                                val chunkCtx = (capturedCtx + prevText).takeLast(160)
                                GeminiVoiceClient.transcribeEncodedAudio(
                                    audio = encoded,
                                    apiKey = capturedApiKey,
                                    model = capturedModel,
                                    baseUrl = capturedBaseUrl,
                                    leftContext = chunkCtx,
                                )?.text
                            }
                            if (!resultText.isNullOrBlank()) {
                                val doneCount = voiceCompletedChunks.incrementAndGet()
                                withContext(Dispatchers.Main) {
                                    if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                                        uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
                                    ) {
                                        uiState = uiState.copy(voiceStatusHint = "✦ Gemini · 已转写 $doneCount 段")
                                    }
                                }
                            }
                            resultText
                        } catch (ce: CancellationException) {
                            throw ce
                        } catch (t: Throwable) {
                            android.util.Log.w("VoidInputIme", "Background voice chunk #$chunkIndex failed", t)
                            null
                        }
                    }
                    voiceChunkResults[chunkIndex] = deferred
                },
            ).also {
                pcmWavRecorder?.cancel()
                pcmWavRecorder = it
            }

            activeVoiceRoute = chosenRoute
            val badge = VoiceRoutingPolicy.badgeLabel(chosenRoute, settings, localReady)
            uiState = uiState.copy(
                voiceStage = initialStage,
                voiceCancelHovered = false,
                voiceTranscript = "",
                voiceAudioLevel = 0.12f,
                voiceNanoReady = true,
                voiceStatusHint = badge,
            )

            serviceScope.launch {
                flushPendingLettersBeforeControl()
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    if (committed.handled) {
                        applySnapshotToInputConnection(committed, allowRescore = false)
                    } else {
                        engine.clearComposingKeepHistory()
                    }
                    uiState = uiState.copy(
                        ghostKey = "",
                        composingText = "",
                        hasActiveClause = false,
                    )
                }
                if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                    uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
                ) {
                    if (!wavRec.start()) {
                        activeVoiceRoute = VoiceExecutionRoute.ASR_THEN_LOCAL_LLM
                        startSpeechRecognizerVoiceSession(activeVoiceModelPath, localReady)
                    }
                }
            }
            return
        }

        activeVoiceRoute = chosenRoute
        setVoiceKeepScreenOn(true)
        val badge = VoiceRoutingPolicy.badgeLabel(chosenRoute, settings, localReady)
        uiState = uiState.copy(
            voiceStage = initialStage,
            voiceCancelHovered = false,
            voiceTranscript = "",
            voiceAudioLevel = 0.1f,
            voiceNanoReady = localReady,
            voiceStatusHint = badge,
        )

        serviceScope.launch {
            flushPendingLettersBeforeControl()
            if (uiState.hasActiveClause && engine.isInitialized) {
                val committed = engine.commit(preserveSpace = false)
                if (committed.handled) {
                    applySnapshotToInputConnection(committed, allowRescore = false)
                } else {
                    engine.clearComposingKeepHistory()
                }
                uiState = uiState.copy(
                    ghostKey = "",
                    composingText = "",
                    hasActiveClause = false,
                )
            }
            if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
            ) {
                startSpeechRecognizerVoiceSession(activeVoiceModelPath, localReady)
            }
        }
    }

    private fun startSpeechRecognizerVoiceSession(
        activeVoiceModelPath: String?,
        localReady: Boolean,
    ) {
        val recognizer = voiceRecognizer ?: ContinuousVoiceRecognizer(
            context = this,
            onTranscriptUpdated = { liveText ->
                if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                    uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
                ) {
                    uiState = uiState.copy(voiceTranscript = liveText)
                }
            },
            onAudioLevel = { level ->
                if (uiState.voiceStage == VoiceDictationStage.LISTENING_PTT ||
                    uiState.voiceStage == VoiceDictationStage.LISTENING_LOCKED
                ) {
                    uiState = uiState.copy(voiceAudioLevel = level)
                }
            },
            onErrorHint = { err ->
                Toast.makeText(this, err, Toast.LENGTH_SHORT).show()
                cancelBuiltInVoiceDictation()
            },
        ).also { voiceRecognizer = it }

        if (!recognizer.isAvailable()) {
            cancelBuiltInVoiceDictation()
            launchSystemGoogleVoiceIme()
            return
        }

        if (activeVoiceRoute != VoiceExecutionRoute.ASR_RAW_ONLY && localReady) {
            voicePolisher.warmupAsync(serviceScope, activeVoiceModelPath)
        }

        val primaryLang = if (uiState.mode == ActivationMode.INACTIVE) "en-US" else "zh-CN"
        if (!recognizer.start(primaryLang)) {
            cancelBuiltInVoiceDictation()
        }
    }

    private fun finishBuiltInVoiceDictation() {
        voiceFinishJob?.cancel()
        val routeAtFinish = activeVoiceRoute
        uiState = uiState.copy(
            voiceStage = VoiceDictationStage.PROCESSING,
            voiceCancelHovered = false,
            voiceAudioLevel = 0f,
        )
        voiceFinishJob = serviceScope.launch {
            try {
                val ic = currentInputConnection
                val leftContext = try {
                    ic?.getTextBeforeCursor(160, 0)?.toString().orEmpty()
                } catch (_: Throwable) {
                    ""
                }
                val modelPath = LocalModelManager.resolveActiveModelFile(this@VoidInputImeService, settings)?.absolutePath

                if (routeAtFinish == VoiceExecutionRoute.GEMINI_AUDIO_DIRECT) {
                    val (finalIdx, finalPcm) = pcmWavRecorder?.stopAndDrainFinalPcm() ?: (0 to null)
                    val capturedKey = settings.voiceGeminiApiKey
                    val capturedModel = settings.voiceGeminiModel
                    val capturedBaseUrl = settings.voiceGeminiBaseUrl

                    val hasPendingBgChunk = (0 until finalIdx).any { idx ->
                        val d = voiceChunkResults[idx]
                        d != null && !d.isCompleted && !d.isCancelled
                    }

                    val parallelFinalJob: Deferred<VoicePolishResult?>? = if (hasPendingBgChunk && finalPcm != null) {
                        serviceScope.async(Dispatchers.IO) {
                            try {
                                val encoded = FastVoiceAudioEncoder.encodePcm16Mono(finalPcm)
                                voiceUploadSemaphore.withPermit {
                                    GeminiVoiceClient.transcribeEncodedAudio(
                                        audio = encoded,
                                        apiKey = capturedKey,
                                        model = capturedModel,
                                        baseUrl = capturedBaseUrl,
                                        leftContext = leftContext,
                                    )
                                }
                            } catch (ce: CancellationException) {
                                throw ce
                            } catch (t: Throwable) {
                                android.util.Log.w("VoidInputIme", "Final parallel voice chunk failed", t)
                                null
                            }
                        }
                    } else {
                        null
                    }

                    // 1. Commit any background VAD chunks in order with a per-chunk safety timeout so
                    // one stalled chunk can never hang the IME or lose all other completed chunks.
                    var lastCommittedChar: Char? = leftContext.lastOrNull()
                    var committedAny = false
                    var failedBgChunks = 0
                    val committedPrefix = StringBuilder()
                    for (i in 0 until finalIdx) {
                        val deferred = voiceChunkResults.remove(i) ?: continue
                        val chunkResult = withTimeoutOrNull(30_000L) {
                            runCatching { deferred.await() }.getOrNull()
                        }
                        if (chunkResult == null) {
                            deferred.cancel()
                            failedBgChunks++
                            continue
                        }
                        val chunkText = chunkResult.trim()
                        if (chunkText.isNotEmpty()) {
                            val piece = joinChunkBoundary(lastCommittedChar, chunkText)
                            if (ic != null) {
                                commitVoiceResultText(ic, piece)
                            }
                            committedPrefix.append(piece)
                            lastCommittedChar = piece.lastOrNull()
                            committedAny = true
                        }
                    }
                    cancelInFlightVoiceChunks()

                    // 2. Commit final trailing audio: either from already-in-flight parallel job OR via live SSE streaming!
                    var finalFailed = false
                    if (parallelFinalJob != null) {
                        val res = withTimeoutOrNull(30_000L) {
                            runCatching { parallelFinalJob.await() }.getOrNull()
                        }
                        if (res == null) {
                            parallelFinalJob.cancel()
                            finalFailed = true
                        } else {
                            val tailText = res.text.trim()
                            if (tailText.isNotEmpty()) {
                                val piece = joinChunkBoundary(lastCommittedChar, tailText)
                                if (ic != null) {
                                    commitVoiceResultText(ic, piece)
                                }
                                committedAny = true
                            }
                        }
                    } else if (finalPcm != null) {
                        val encoded = withContext(Dispatchers.IO) {
                            FastVoiceAudioEncoder.encodePcm16Mono(finalPcm)
                        }
                        val streamContext = (leftContext + committedPrefix.toString()).takeLast(160)
                        var firstStreamDelta = true
                        val streamResult = GeminiVoiceClient.transcribeEncodedAudioStreaming(
                            audio = encoded,
                            apiKey = capturedKey,
                            model = capturedModel,
                            baseUrl = capturedBaseUrl,
                            leftContext = streamContext,
                            onDelta = { delta ->
                                withContext(Dispatchers.Main) {
                                    val piece = if (firstStreamDelta) {
                                        firstStreamDelta = false
                                        joinChunkBoundary(lastCommittedChar, delta)
                                    } else {
                                        delta
                                    }
                                    if (piece.isNotEmpty()) {
                                        if (ic != null) {
                                            commitVoiceResultText(ic, piece)
                                        }
                                        lastCommittedChar = piece.lastOrNull()
                                        committedAny = true
                                    }
                                }
                            },
                        )
                        if (streamResult == null) {
                            finalFailed = true
                        }
                    }

                    if ((finalFailed || failedBgChunks > 0) && !committedAny) {
                        Toast.makeText(
                            this@VoidInputImeService,
                            "Gemini 语音请求失败，请检查网络或 API Key（离线时会自动回退本地）",
                            Toast.LENGTH_SHORT,
                        ).show()
                    } else if (failedBgChunks > 0 || finalFailed) {
                        Toast.makeText(
                            this@VoidInputImeService,
                            "已保存其余语音内容（有部分分段网络超时）",
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                    return@launch
                }

                val recognizer = voiceRecognizer ?: return@launch
                val rawTranscript = recognizer.finishAndCollectFinalTranscript(waitMs = 550L)
                    .ifBlank { uiState.voiceTranscript.trim() }
                if (rawTranscript.isBlank()) return@launch

                val polish: VoicePolishResult = when (routeAtFinish) {
                    VoiceExecutionRoute.ASR_RAW_ONLY -> {
                        VoicePolishResult(
                            text = RamblingCleanupPrompt.ensureMinimalPunctuationFallback(rawTranscript),
                            usedLlm = false,
                            latencyMs = 0L,
                        )
                    }
                    else -> {
                        voicePolisher.polishRamblingTranscript(modelPath, rawTranscript, leftContext)
                    }
                }

                val finalText = polish.text.ifBlank { rawTranscript }
                if (ic != null) {
                    commitVoiceResultText(ic, finalText)
                }
            } catch (ce: CancellationException) {
                throw ce
            } catch (t: Throwable) {
                android.util.Log.e("VoidInputIme", "Voice finish pipeline failed", t)
                Toast.makeText(
                    this@VoidInputImeService,
                    "语音处理出现异常，已安全恢复键盘",
                    Toast.LENGTH_SHORT,
                ).show()
            } finally {
                setVoiceKeepScreenOn(false)
                resetVoiceIdleState()
            }
        }
    }

    private fun setVoiceKeepScreenOn(keepOn: Boolean) {
        try {
            val w = window?.window ?: return
            if (keepOn) {
                w.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            } else {
                w.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
            }
        } catch (_: Throwable) {
        }
    }

    private fun commitVoiceResultText(ic: InputConnection, text: String) {
        isApplyingEngineEdit = true
        lastInternalEditAtMs = SystemClock.uptimeMillis()
        try {
            ic.commitText(text, 1)
        } catch (t: Throwable) {
            android.util.Log.w("VoidInputIme", "commitVoiceResultText failed", t)
        } finally {
            lastInternalEditAtMs = SystemClock.uptimeMillis()
            isApplyingEngineEdit = false
        }
    }

    private fun resetVoiceIdleState() {
        setVoiceKeepScreenOn(false)
        voiceCompletedChunks.set(0)
        uiState = uiState.copy(
            voiceStage = VoiceDictationStage.IDLE,
            voiceCancelHovered = false,
            voiceTranscript = "",
            voiceAudioLevel = 0f,
            hasTextSelection = false,
            selectedCharCount = 0,
        )
        cachedClauseLeftContext = null
        requestRichCursorUpdates()
    }

    private fun joinChunkBoundary(prevChar: Char?, nextPiece: String): String {
        if (prevChar == null || nextPiece.isEmpty()) return nextPiece
        val nextChar = nextPiece[0]
        val prevLatin = prevChar in 'a'..'z' || prevChar in 'A'..'Z' || prevChar in '0'..'9'
        val nextLatin = nextChar in 'a'..'z' || nextChar in 'A'..'Z' || nextChar in '0'..'9'
        val prevAsciiPunct = prevChar == ',' || prevChar == '.' || prevChar == '?' || prevChar == '!' || prevChar == ':' || prevChar == ';'
        return if ((prevLatin || prevAsciiPunct) && nextLatin) " $nextPiece" else nextPiece
    }

    private fun cancelInFlightVoiceChunks() {
        for (deferred in voiceChunkResults.values) {
            deferred.cancel()
        }
        voiceChunkResults.clear()
    }

    private fun cancelBuiltInVoiceDictation() {
        voiceFinishJob?.cancel()
        voiceFinishJob = null
        cancelInFlightVoiceChunks()
        voiceCompletedChunks.set(0)
        voiceRecognizer?.cancel()
        pcmWavRecorder?.cancel()
        setVoiceKeepScreenOn(false)
        uiState = uiState.copy(
            voiceStage = VoiceDictationStage.IDLE,
            voiceCancelHovered = false,
            voiceTranscript = "",
            voiceAudioLevel = 0f,
        )
    }

    private fun collectVoiceImeCandidates(
        imm: InputMethodManager,
        imeList: List<InputMethodInfo>,
        enabledOnly: Boolean,
    ): Pair<List<VoiceImeDescriptor>, Map<String, Pair<InputMethodInfo, InputMethodSubtype?>>> {
        val descriptors = ArrayList<VoiceImeDescriptor>(imeList.size)
        val lookup = HashMap<String, Pair<InputMethodInfo, InputMethodSubtype?>>(imeList.size)
        for (imi in imeList) {
            if (imi.packageName == packageName) continue
            val subtypes = if (enabledOnly) {
                try {
                    imm.getEnabledInputMethodSubtypeList(imi, true)
                } catch (_: Throwable) {
                    emptyList()
                }
            } else {
                List(imi.subtypeCount) { idx -> imi.getSubtypeAt(idx) }
            }
            var voiceSubtype: InputMethodSubtype? = subtypes.firstOrNull {
                it.mode.equals("voice", ignoreCase = true)
            }
            if (voiceSubtype == null) {
                for (i in 0 until imi.subtypeCount) {
                    val sub = imi.getSubtypeAt(i)
                    if (sub.mode.equals("voice", ignoreCase = true)) {
                        voiceSubtype = sub
                        break
                    }
                }
            }
            descriptors.add(
                VoiceImeDescriptor(
                    imeId = imi.id,
                    packageName = imi.packageName,
                    hasVoiceSubtype = voiceSubtype != null,
                    voiceSubtypeIndex = if (voiceSubtype != null) 0 else null,
                )
            )
            lookup[imi.id] = imi to voiceSubtype
        }
        return descriptors to lookup
    }

    /**
     * Switches directly to Google's official standalone Voice Typing IME (or another enabled
     * voice-mode IME). Because Google Voice Typing declares `isAuxiliary = true`, Android returns
     * automatically to VoidInput when the user finishes dictating.
     */
    private fun launchSystemGoogleVoiceIme() {
        val imm = getSystemService(Context.INPUT_METHOD_SERVICE) as? InputMethodManager ?: return
        val enabledList = try {
            imm.enabledInputMethodList ?: emptyList()
        } catch (_: Throwable) {
            emptyList()
        }
        val (enabledDescriptors, enabledLookup) = collectVoiceImeCandidates(
            imm = imm,
            imeList = enabledList,
            enabledOnly = true,
        )
        val bestEnabled = VoiceImeResolver.pickBest(enabledDescriptors)
        if (bestEnabled != null) {
            val subtype = enabledLookup[bestEnabled.imeId]?.second
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                    switchInputMethod(bestEnabled.imeId, subtype)
                } else {
                    switchInputMethod(bestEnabled.imeId)
                }
                return
            } catch (e: Throwable) {
                android.util.Log.w("VoidInputIme", "switchInputMethod(${bestEnabled.imeId}) failed", e)
            }
        }

        // Google Voice Typing may be pre-installed (e.g. Pixel `com.google.android.tts`)
        // but not yet toggled on in Android's On-screen keyboard settings.
        val installedList = try {
            imm.inputMethodList ?: emptyList()
        } catch (_: Throwable) {
            emptyList()
        }
        val (installedDescriptors, _) = collectVoiceImeCandidates(
            imm = imm,
            imeList = installedList,
            enabledOnly = false,
        )
        val bestInstalled = VoiceImeResolver.pickBest(installedDescriptors)
        if (bestInstalled != null) {
            Toast.makeText(
                this,
                "请在「屏幕键盘」中开启 Google 语音输入，开启后句号上划即可一键启动",
                Toast.LENGTH_LONG,
            ).show()
            try {
                val intent = Intent(Settings.ACTION_INPUT_METHOD_SETTINGS).apply {
                    addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                }
                startActivity(intent)
            } catch (e: Throwable) {
                android.util.Log.w("VoidInputIme", "Failed to open ACTION_INPUT_METHOD_SETTINGS", e)
            }
        } else {
            Toast.makeText(
                this,
                "未检测到系统语音输入法（请安装 Google 语音服务）",
                Toast.LENGTH_SHORT,
            ).show()
        }
    }
}

internal object OpenJevRescoreGuards {
    fun shouldContinueLiveRescore(
        isActive: Boolean,
        reselectActive: Boolean,
        hasPendingLetters: Boolean,
    ): Boolean = isActive && !reselectActive && !hasPendingLetters

    fun shouldRunMidSentenceReconcile(
        isActive: Boolean,
        modeActive: Boolean,
        engineReady: Boolean,
        hasActiveClause: Boolean,
        reselectActive: Boolean,
        hasPendingLetters: Boolean,
        openJevActive: Boolean,
    ): Boolean =
        isActive &&
            modeActive &&
            engineReady &&
            !hasActiveClause &&
            !reselectActive &&
            !hasPendingLetters &&
            openJevActive

    fun shouldCancelMidSentenceReconcileOnSelection(
        action: SelectionTapAction,
        isApplyingEngineEdit: Boolean,
        newSelStart: Int,
        newSelEnd: Int,
        nowMs: Long,
        lastInternalEditAtMs: Long,
    ): Boolean {
        if (action != SelectionTapAction.IGNORE) return true
        return !isApplyingEngineEdit &&
            newSelStart >= 0 &&
            newSelStart != newSelEnd &&
            (nowMs - lastInternalEditAtMs) >= SelectionTapGuard.INTERNAL_EDIT_ECHO_WINDOW_MS
    }

    fun shouldApplyCommittedRescoreToIc(
        isActive: Boolean,
        modeActive: Boolean,
        reselectActive: Boolean,
        sameIc: Boolean,
        expectedDisplayed: String,
        liveDisplayed: String,
    ): Boolean =
        isActive &&
            modeActive &&
            !reselectActive &&
            sameIc &&
            liveDisplayed == expectedDisplayed

    fun resolveMidSentenceCommitRescoreQueue(
        snapCommittedId: Int?,
        snapExtraIds: List<Int>,
        reconciled: EngineSnapshot,
    ): Pair<Int?, List<Int>> {
        val superseded = reconciled.supersededCommittedRescoreIds.toSet()
        val ordered = ArrayList<Int>(4)
        fun addUnique(id: Int?) {
            if (id != null && id > 0 && !ordered.contains(id)) {
                ordered.add(id)
            }
        }
        addUnique(reconciled.committedRescoreId)
        for (id in reconciled.extraCommittedRescoreIds) {
            addUnique(id)
        }
        if (snapCommittedId != null && snapCommittedId !in superseded) {
            addUnique(snapCommittedId)
        }
        for (id in snapExtraIds) {
            if (id !in superseded) {
                addUnique(id)
            }
        }
        return if (ordered.isEmpty()) {
            null to emptyList()
        } else {
            ordered.first() to ordered.drop(1)
        }
    }
}

internal enum class SelectionTapAction {
    IGNORE,
    SINGLE_TAP,
    DOUBLE_TAP_COLLAPSED,
    DOUBLE_TAP_WORD_SELECTED,
}

internal object SelectionTapGuard {
    const val START_INPUT_GRACE_MS = 220L
    const val INTERNAL_EDIT_ECHO_WINDOW_MS = 180L
    const val DOUBLE_TAP_WORD_SELECT_WINDOW_MS = 500L
    const val DOUBLE_TAP_COLLAPSED_WINDOW_MS = 620L

    /**
     * Returns true when the user manually moved the caret or made a text selection away from
     * the end of an active composing span, so IME should finish composing in place immediately
     * instead of letting subsequent typing jump the cursor back to the old composing end.
     */
    fun shouldDetachActiveComposing(
        hasActiveClause: Boolean,
        isApplyingEngineEdit: Boolean,
        oldSelStart: Int,
        newSelStart: Int,
        newSelEnd: Int,
        candidatesStart: Int,
        candidatesEnd: Int,
        nowMs: Long,
        inputStartedAtMs: Long,
        lastInternalEditAtMs: Long,
    ): Boolean {
        if (!hasActiveClause || isApplyingEngineEdit) return false
        if (newSelStart < 0 || oldSelStart < 0) return false
        if ((nowMs - inputStartedAtMs) < START_INPUT_GRACE_MS) return false
        if ((nowMs - lastInternalEditAtMs) < INTERNAL_EDIT_ECHO_WINDOW_MS) return false
        if (newSelStart != newSelEnd) return true
        if (candidatesStart >= 0 && candidatesEnd > candidatesStart) {
            return newSelStart != candidatesEnd
        }
        return newSelStart != oldSelStart
    }

    fun classifySelectionChange(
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
        lastTapSelStart: Int,
        lastTapAtMs: Long,
    ): SelectionTapAction {
        if (!modeActive || !engineReady || isApplyingEngineEdit) return SelectionTapAction.IGNORE
        if (newSelStart < 0 || newSelEnd < newSelStart) return SelectionTapAction.IGNORE
        if (oldSelStart < 0 || (nowMs - inputStartedAtMs) < START_INPUT_GRACE_MS) return SelectionTapAction.IGNORE
        if ((nowMs - lastInternalEditAtMs) < INTERNAL_EDIT_ECHO_WINDOW_MS) return SelectionTapAction.IGNORE

        // Collapsing an existing system selection back to a single caret: treat as SINGLE_TAP
        // so the non-obstructing `⬡` micro-pill immediately appears right above the newly tapped word!
        if (oldSelStart != oldSelEnd) {
            return if (newSelStart == newSelEnd) {
                SelectionTapAction.SINGLE_TAP
            } else {
                SelectionTapAction.IGNORE
            }
        }

        // Case 1: Host EditText turned a fast double-tap into native word selection right around lastTapSelStart
        if (newSelEnd > newSelStart) {
            val selLen = newSelEnd - newSelStart
            val withinWindow = lastTapSelStart >= 0 && (nowMs - lastTapAtMs) in 1L..DOUBLE_TAP_WORD_SELECT_WINDOW_MS
            val coversPriorTap = lastTapSelStart in newSelStart..newSelEnd
            return if (withinWindow && coversPriorTap && selLen <= 16) {
                SelectionTapAction.DOUBLE_TAP_WORD_SELECTED
            } else {
                SelectionTapAction.IGNORE
            }
        }

        // Case 2: Collapsed caret movement
        if (oldSelStart == newSelStart) return SelectionTapAction.IGNORE
        val isQuickRepeatNearSameChar =
            lastTapSelStart >= 0 &&
                (nowMs - lastTapAtMs) in 1L..DOUBLE_TAP_COLLAPSED_WINDOW_MS &&
                kotlin.math.abs(newSelStart - lastTapSelStart) <= 1
        return if (isQuickRepeatNearSameChar) {
            SelectionTapAction.DOUBLE_TAP_COLLAPSED
        } else {
            SelectionTapAction.SINGLE_TAP
        }
    }

    /**
     * Returns true when an explicit user click on the host input view (`onViewClicked`) should
     * arm the cursor-catcher `⬡` micro-pill / fallback strip — including when the tap lands right
     * at the existing cursor position so `onUpdateSelection` does not fire or is a no-op.
     */
    fun shouldArmCatcherOnViewClick(
        modeActive: Boolean,
        engineReady: Boolean,
        isApplyingEngineEdit: Boolean,
        trackpadActive: Boolean,
        reselectActive: Boolean,
        hasSelectedText: Boolean,
        focusChanged: Boolean,
        nowMs: Long,
        inputStartedAtMs: Long,
    ): Boolean {
        if (!modeActive || !engineReady || isApplyingEngineEdit) return false
        if (trackpadActive || reselectActive || hasSelectedText) return false
        // Avoid popping the pill the instant an unfocused field first receives focus to begin typing.
        if (focusChanged && (nowMs - inputStartedAtMs) < START_INPUT_GRACE_MS) return false
        return true
    }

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
    maxChars: Int = 240,
    strideChars: Int = 120,
): String {
    val stripped = if (composing.isNotEmpty() && raw.endsWith(composing)) {
        raw.dropLast(composing.length)
    } else {
        raw
    }
    if (stripped.length <= maxChars || maxChars <= 0) return stripped
    val safeStride = strideChars.coerceIn(1, maxChars)
    val blocks = (stripped.length - maxChars + safeStride - 1) / safeStride
    val drop = (blocks * safeStride).coerceAtMost(stripped.length - 1)
    return stripped.substring(drop)
}

/**
 * Anchor-stabilized KV prefix window tracker:
 * Unlike pure length-based modulo snapping (which degrades back to a 1-char sliding window once a
 * document exceeds `InputConnection.getTextBeforeCursor(N)`'s fetch cap!), remembers a 24-char
 * start anchor of the last snapped window. As long as that anchor still appears in `raw` and the
 * tail since the anchor is `<= maxChars`, the exact same start offset is reused (100% KV prefix
 * cache hit on arbitrary-length documents — 300 chars or 50,000 chars!). Once the tail exceeds
 * `maxChars`, the anchor advances forward in whole `strideChars` jumps.
 */
internal class KvPrefixWindowTracker {
    private var anchorTag: String = ""

    companion object {
        private const val ANCHOR_LEN = 24
        private const val MIN_ANCHOR_LEN = 12
    }

    fun reset() {
        anchorTag = ""
    }

    fun stabilize(
        raw: String,
        composing: String,
        maxChars: Int = 240,
        strideChars: Int = 120,
    ): String {
        val stripped = if (composing.isNotEmpty() && raw.endsWith(composing)) {
            raw.dropLast(composing.length)
        } else {
            raw
        }
        if (maxChars <= 0 || stripped.isEmpty()) {
            anchorTag = ""
            return ""
        }
        val safeStride = strideChars.coerceIn(1, maxChars)
        if (stripped.length <= maxChars) {
            anchorTag = if (stripped.length >= MIN_ANCHOR_LEN) stripped.take(ANCHOR_LEN) else ""
            return stripped
        }

        if (anchorTag.length >= MIN_ANCHOR_LEN) {
            val idx = stripped.lastIndexOf(anchorTag)
            if (idx >= 0) {
                val tailLen = stripped.length - idx
                if (tailLen <= maxChars) {
                    return stripped.substring(idx)
                }
                val blocks = (tailLen - maxChars + safeStride - 1) / safeStride
                val nextStart = (idx + blocks * safeStride).coerceAtMost(stripped.length - 1)
                val window = stripped.substring(nextStart)
                anchorTag = if (window.length >= MIN_ANCHOR_LEN) window.take(ANCHOR_LEN) else ""
                return window
            }
        }

        val blocks = (stripped.length - maxChars + safeStride - 1) / safeStride
        val drop = (blocks * safeStride).coerceAtMost(stripped.length - 1)
        val window = stripped.substring(drop)
        anchorTag = if (window.length >= MIN_ANCHOR_LEN) window.take(ANCHOR_LEN) else ""
        return window
    }
}

internal object CursorMoveGuard {
    /**
     * Count logical Unicode code points (treating surrogate pairs such as emojis as 1 cursor step)
     * so clamping DPAD_LEFT/DPAD_RIGHT never overshoots offset 0 or text end!
     */
    fun countLogicalChars(s: CharSequence): Int {
        if (s.isEmpty()) return 0
        return Character.codePointCount(s, 0, s.length)
    }

    /**
     * Count logical characters before the cursor on the CURRENT line only (strictly after the
     * last '\n'), so horizontal trackpad sliding never wraps onto the previous paragraph/line!
     */
    fun charsBeforeOnCurrentLine(before: CharSequence): Int {
        if (before.isEmpty()) return 0
        val lastNl = before.lastIndexOf('\n')
        val start = if (lastNl >= 0) lastNl + 1 else 0
        if (start >= before.length) return 0
        return Character.codePointCount(before, start, before.length)
    }

    /**
     * Count logical characters after the cursor on the CURRENT line only (strictly before the
     * first '\n'), so horizontal trackpad sliding never wraps onto the next paragraph/line!
     */
    fun charsAfterOnCurrentLine(after: CharSequence): Int {
        if (after.isEmpty()) return 0
        val firstNl = after.indexOf('\n')
        val end = if (firstNl >= 0) firstNl else after.length
        if (end <= 0) return 0
        return Character.codePointCount(after, 0, end)
    }

    /**
     * Detect whether a horizontal cursor step soft-wrapped onto an adjacent visual line
     * (insertion marker Y jumped by more than ~45% of line height from the locked line Y).
     */
    fun isVisualLineWrap(lockedLineY: Float, currentLineY: Float, lineHeightPx: Float): Boolean {
        val threshold = (lineHeightPx * 0.45f).coerceAtLeast(10f)
        return kotlin.math.abs(currentLineY - lockedLineY) > threshold
    }

    /**
     * Returns true when the user is still pushing into a soft-wrap visual wall in [blockedDir].
     */
    fun shouldBlockSoftWrap(dx: Int, blockedDir: Int): Boolean {
        if (blockedDir == 0 || dx == 0) return false
        return (dx < 0 && blockedDir < 0) || (dx > 0 && blockedDir > 0)
    }

    /**
     * Clamp horizontal DPAD steps strictly to available characters before/after the cursor.
     * Prevents sending KEYCODE_DPAD_LEFT at offset 0 (which triggers Android ViewRootImpl focus
     * traversal in WeChat to jump out of the EditText onto the Voice button, making the cursor
     * disappear!) or KEYCODE_DPAD_RIGHT past the end of the text.
     */
    fun clampHorizontalSteps(dx: Int, charsBefore: Int, charsAfter: Int): Int {
        if (dx < 0) {
            val avail = charsBefore.coerceAtLeast(0)
            if (avail == 0) return 0
            // When very close to start (<= 2 chars), cap to 1 step per tick to avoid async overshoot
            val maxLeft = if (avail <= 2) 1 else avail
            return -kotlin.math.min(-dx, maxLeft)
        }
        if (dx > 0) {
            val avail = charsAfter.coerceAtLeast(0)
            if (avail == 0) return 0
            val maxRight = if (avail <= 2) 1 else avail
            return kotlin.math.min(dx, maxRight)
        }
        return 0
    }

    /**
     * When a 1-char horizontal step crosses `targetX` (covering character span `[min(prevX, newX), max(prevX, newX)]`),
     * decide whether to adjust 1 step so hovering directly ON TOP of a character (`字的正上方`,
     * up to 85% across its glyph width) lands consistently on that character's LEFT edge
     * (matching VoidInput's Look-Right-First Honeycomb targeting!).
     *
     * Returns `-1` to step 1 left, `+1` to step 1 right, or `0` to stay put.
     */
    fun resolveCharLandingUndo(prevX: Float, newX: Float, targetX: Float, dir: Int): Int {
        if (dir > 0 && newX > prevX && targetX <= newX) {
            val charW = newX - prevX
            return if (targetX < prevX + charW * 0.85f) -1 else 0
        }
        if (dir < 0 && newX < prevX && targetX >= newX) {
            val charW = prevX - newX
            return if (targetX > newX + charW * 0.85f) 1 else 0
        }
        return 0
    }

    /**
     * Returns true when `(targetX, targetY)` sits strictly past the right edge of the visible text line
     * at `targetY` (used with API 34+ `SelectGesture` so aiming past line end lands at `selEnd`).
     */
    fun isPastLineRightEdge(targetX: Float, targetY: Float, lineBounds: List<LineBoundsF>): Boolean {
        if (lineBounds.isEmpty()) return false
        val line = lineBounds.firstOrNull { targetY >= it.top - 6f && targetY <= it.bottom + 6f }
            ?: return false
        return targetX > line.right - 2f
    }

    /**
     * Returns true ONLY when [after] contains at least one real non-zero-width character.
     * Prevents trailing WebView/contenteditable sentinels (`\u200B`, `\uFEFF`, `\u2060`, `\r`)
     * from tricking end-of-sentence navigation into sending focus-escaping `KEYCODE_DPAD_RIGHT`!
     */
    fun hasVisibleRemainingText(after: CharSequence): Boolean {
        for (i in 0 until after.length) {
            val ch = after[i]
            if (ch != '\u200B' && ch != '\uFEFF' && ch != '\u200C' && ch != '\u200D' && ch != '\u2060' && ch != '\r') {
                return true
            }
        }
        return false
    }

    /**
     * Resolve exact document-start `baseOffset` for a `getSurroundingText` / `getTextBeforeCursor`
     * text window so `ic.setSelection(baseOffset + localOffset, ...)` works 100% focus-safely
     * even when host editors return `null` for `getExtractedText()` and `-1` for `SurroundingText.offset`:
     * 1. Trust explicit `reportedOffset >= 0`.
     * 2. Recover `lastAnchorSelStart - caretInWindow` when `CursorAnchorInfo.selectionStart` is known.
     * 3. When we requested `requestedBeforeLen` (>= 1000) chars and got `< 500` chars before the caret,
     *    the window starts at document offset `0`.
     */
    fun resolveLiveWindowBaseOffset(
        reportedOffset: Int,
        caretInWindow: Int,
        lastAnchorSelStart: Int,
        requestedBeforeLen: Int,
    ): Int? {
        if (reportedOffset >= 0) return reportedOffset
        if (caretInWindow < 0) return null
        if (lastAnchorSelStart >= caretInWindow) {
            return lastAnchorSelStart - caretInWindow
        }
        val safePrefixCutoff = kotlin.math.min(500, requestedBeforeLen / 2)
        if (requestedBeforeLen >= 800 && caretInWindow < safePrefixCutoff) {
            return 0
        }
        return null
    }

    private fun hasInteriorNewlineBeforeVisibleText(after: CharSequence): Boolean {
        // Trim trailing '\n' / '\r' / zero-width chars: WebView/contenteditable editors often keep
        // a trailing '\n' or <br> on the final line which does NOT represent a focus-safe line below!
        var end = after.length
        while (end > 0) {
            val ch = after[end - 1]
            if (ch == '\n' || ch == '\r' || ch == '\u200B' || ch == '\uFEFF' ||
                ch == '\u200C' || ch == '\u200D' || ch == '\u2060'
            ) {
                end--
            } else {
                break
            }
        }
        for (i in 0 until end) {
            if (after[i] == '\n') return true
        }
        return false
    }

    /**
     * Strict guard before sending `KEYCODE_DPAD_UP` / `KEYCODE_DPAD_DOWN`:
     * Only permits a vertical DPAD key when an interior hard newline (`'\n'` followed by visible text)
     * OR host-verified `visibleLineBounds` proves another line exists in that direction.
     * Never permits `DPAD_DOWN` when `visibleLineBounds` confirms the caret is already on the bottom line!
     */
    fun canSafelyStepVerticalDpad(
        movingUp: Boolean,
        textBefore: CharSequence,
        textAfter: CharSequence,
        curY: Float?,
        visibleLineBounds: List<LineBoundsF>,
    ): Boolean {
        if (movingUp) {
            if (!hasVisibleRemainingText(textBefore)) return false
            if (visibleLineBounds.isNotEmpty() && curY != null) {
                return curY > visibleLineBounds.first().bottom + 2f
            }
            return '\n' in textBefore
        } else {
            if (!hasVisibleRemainingText(textAfter)) return false
            if (visibleLineBounds.isNotEmpty() && curY != null) {
                return curY < visibleLineBounds.last().top - 2f
            }
            return hasInteriorNewlineBeforeVisibleText(textAfter)
        }
    }

    /**
     * Stop 1-by-1 `KEYCODE_DPAD_RIGHT` end-of-sentence fallback immediately when no real text
     * remains OR when the previous step failed to shrink `after.length` (meaning the caret is
     * already at the boundary and another `DPAD_RIGHT` would escape focus and hide the keyboard!).
     */
    fun shouldAbortDpadEndAdvance(prevAfterLen: Int, curAfter: CharSequence): Boolean {
        if (!hasVisibleRemainingText(curAfter)) return true
        if (curAfter.length >= prevAfterLen) return true
        return false
    }
}


