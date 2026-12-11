package com.voidinput.android

import android.content.Intent
import android.inputmethodservice.InputMethodService
import android.text.SpannableString
import android.text.Spanned
import android.text.style.UnderlineSpan
import android.view.KeyEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.platform.ComposeView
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
import kotlinx.coroutines.launch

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
    private val openJevClient = OpenJevClient()

    private var settings = VoidInputAndroidSettings()
    private var currentPackageName: String? = null
    private var currentEditorInfo: EditorInfo? = null
    private var rescoreJob: Job? = null

    private var uiState by mutableStateOf(KeyboardUiState())

    override fun onCreate() {
        super.onCreate()
        savedStateController.performAttach()
        savedStateController.performRestore(null)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_CREATE)

        prefs = VoidInputPrefs(this)
        settings = prefs.loadSettings()
        uiState = uiState.copy(
            showXiaoheHints = settings.showXiaoheHints,
            splitMode = settings.splitMode,
        )

        engine = VoidInputEngineBridge(this)
        serviceScope.launch {
            engine.initialize(prefs.loadUserLexiconJson(), settings)
            uiState = uiState.copy(engineReady = true)
            refreshOpenJevHealth()
        }
    }

    override fun onCreateInputView(): View {
        val decorView = window?.window?.decorView
        decorView?.setViewTreeLifecycleOwner(this)
        decorView?.setViewTreeViewModelStoreOwner(this)
        decorView?.setViewTreeSavedStateRegistryOwner(this)

        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_START)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_RESUME)

        return ComposeView(this).apply {
            setViewTreeLifecycleOwner(this@VoidInputImeService)
            setViewTreeViewModelStoreOwner(this@VoidInputImeService)
            setViewTreeSavedStateRegistryOwner(this@VoidInputImeService)
            setContent {
                VoidInputKeyboardView(
                    state = uiState,
                    hapticEnabled = settings.hapticEnabled,
                    callbacks = keyboardCallbacks,
                )
            }
        }
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        currentEditorInfo = attribute
        currentPackageName = attribute?.packageName

        // Reload settings in case user tweaked them in MainActivity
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
        uiState = uiState.copy(
            mode = mode,
            layer = KeyboardLayer.ALPHA,
            shiftOnce = false,
            ghostKey = "",
            hasActiveClause = false,
            hasUncertain = false,
            reselectActive = false,
            reselectOptions = emptyList(),
            enterAction = enterAction,
            showXiaoheHints = settings.showXiaoheHints,
            splitMode = settings.splitMode,
        )

        serviceScope.launch {
            if (engine.isInitialized) {
                engine.updateSettings(settings)
                engine.reset()
            }
            refreshOpenJevHealth()
        }
    }

    override fun onFinishInput() {
        super.onFinishInput()
        rescoreJob?.cancel()
        serviceScope.launch {
            if (engine.isInitialized) {
                engine.reset()
            }
        }
        uiState = uiState.copy(
            ghostKey = "",
            hasActiveClause = false,
            hasUncertain = false,
            reselectActive = false,
            reselectOptions = emptyList(),
        )
    }

    override fun onDestroy() {
        rescoreJob?.cancel()
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_PAUSE)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_STOP)
        lifecycleRegistry.handleLifecycleEvent(Lifecycle.Event.ON_DESTROY)
        store.clear()
        engine.close()
        serviceScope.cancel()
        super.onDestroy()
    }

    // Physical / Bluetooth keyboard support (great for Pixel 11 Fold + external keyboard!)
    override fun onKeyDown(keyCode: Int, event: KeyEvent?): Boolean {
        if (event == null || uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
            return super.onKeyDown(keyCode, event)
        }
        if (event.isCtrlPressed || event.isAltPressed || event.isMetaPressed) {
            commitActiveSyncHint()
            return super.onKeyDown(keyCode, event)
        }
        val unicode = event.unicodeChar
        if (unicode in 'a'.code..'z'.code || unicode in 'A'.code..'Z'.code) {
            keyboardCallbacks.onLetter(unicode.toChar().toString())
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
        return ic.getTextBeforeCursor(220, 0)?.toString().orEmpty()
    }

    private fun refreshOpenJevHealth() {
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

    private fun applySnapshotToInputConnection(snap: EngineSnapshot) {
        val ic = currentInputConnection
        if (ic != null) {
            ic.beginBatchEdit()
            try {
                val commitText = snap.commitText
                if (commitText != null) {
                    ic.commitText(commitText, 1)
                }
                if (snap.composingText.isNotEmpty()) {
                    val spannable = SpannableString(snap.composingText)
                    // Only underline genuinely uncertain ranges — zero noise on confident words!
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
                } else if (commitText == null && snap.handled) {
                    ic.setComposingText("", 1)
                }
            } finally {
                ic.endBatchEdit()
            }
        }

        uiState = uiState.copy(
            ghostKey = snap.ghostKey,
            hasActiveClause = snap.composingText.isNotEmpty() || snap.ghostKey.isNotEmpty(),
            hasUncertain = snap.uncertainRanges.isNotEmpty(),
            reselectActive = snap.reselectActive,
            reselectOptions = snap.reselectOptions,
        )

        if (snap.userLexiconDirty) {
            serviceScope.launch {
                val exported = engine.exportUserLexiconJson()
                if (!exported.isNullOrBlank()) {
                    prefs.saveUserLexiconJson(exported)
                }
            }
        }

        if (snap.needsRescore && settings.openjevUrl.isNotBlank() && snap.composingText.isNotEmpty()) {
            scheduleOpenJevRescore(snap.revision)
        } else {
            rescoreJob?.cancel()
        }
    }

    private fun scheduleOpenJevRescore(targetRevision: Int) {
        rescoreJob?.cancel()
        rescoreJob = serviceScope.launch {
            delay(180)
            val url = settings.openjevUrl
            if (url.isBlank() || !engine.isInitialized) return@launch
            val leftCtx = getLeftContext()
            val pending = engine.buildOpenJevRequest(leftCtx, currentPackageName ?: "Android")
                ?: return@launch
            if (pending.revision != targetRevision) return@launch

            val rawResp = openJevClient.score(url, pending.bodyJson) ?: return@launch
            val patched = engine.applyOpenJevResponse(pending.revision, rawResp) ?: return@launch
            applySnapshotToInputConnection(patched)
        }
    }

    private val keyboardCallbacks = object : KeyboardCallbacks {
        override fun onLetter(ch: String) {
            val wasShift = uiState.shiftOnce
            if (wasShift) {
                uiState = uiState.copy(shiftOnce = false)
            }

            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                currentInputConnection?.commitText(ch, 1)
                return
            }

            serviceScope.launch {
                val snap = engine.onLetter(ch, getLeftContext())
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    currentInputConnection?.commitText(ch, 1)
                }
            }
        }

        override fun onSymbol(ch: String) {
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
                    currentInputConnection?.commitText(ch, 1)
                }
            }
        }

        override fun onSpace() {
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                currentInputConnection?.commitText(" ", 1)
                return
            }
            serviceScope.launch {
                val snap = engine.onSpace(getLeftContext())
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    currentInputConnection?.commitText(" ", 1)
                }
            }
        }

        override fun onBackspace() {
            if (uiState.mode != ActivationMode.ACTIVE || !engine.isInitialized) {
                sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                return
            }
            serviceScope.launch {
                val snap = engine.onBackspace()
                if (snap.handled) {
                    applySnapshotToInputConnection(snap)
                } else {
                    sendDownUpKeyEvents(KeyEvent.KEYCODE_DEL)
                }
            }
        }

        override fun onEnter() {
            val ic = currentInputConnection ?: return
            serviceScope.launch {
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    applySnapshotToInputConnection(committed)
                }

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
            // Single-tap Shift while actively composing Chinese opens the Slot-Machine reel!
            if (uiState.mode == ActivationMode.ACTIVE &&
                uiState.hasActiveClause &&
                !uiState.shiftOnce &&
                engine.isInitialized
            ) {
                onOpenReselect()
                return
            }
            uiState = uiState.copy(shiftOnce = !uiState.shiftOnce)
        }

        override fun onToggleMode() {
            if (uiState.mode == ActivationMode.BYPASSED) return
            val nextActive = uiState.mode != ActivationMode.ACTIVE
            prefs.setAppActive(currentPackageName, nextActive)

            serviceScope.launch {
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
            val next = if (uiState.layer == KeyboardLayer.ALPHA) {
                KeyboardLayer.SYMBOLS
            } else {
                KeyboardLayer.ALPHA
            }
            uiState = uiState.copy(layer = next, shiftOnce = false)
        }

        override fun onOpenReselect() {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.openReselect(caretOffset = null, force = true)
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onSelectCandidate(index: Int) {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.selectCandidate(index)
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onCloseReselect() {
            if (!engine.isInitialized) return
            serviceScope.launch {
                val snap = engine.closeReselect()
                applySnapshotToInputConnection(snap)
            }
        }

        override fun onMoveCursor(delta: Int) {
            // Commit active composing cleanly before moving native cursor horizontally
            serviceScope.launch {
                if (uiState.hasActiveClause && engine.isInitialized) {
                    val committed = engine.commit(preserveSpace = false)
                    applySnapshotToInputConnection(committed)
                }
                val keyCode = if (delta < 0) KeyEvent.KEYCODE_DPAD_LEFT else KeyEvent.KEYCODE_DPAD_RIGHT
                sendDownUpKeyEvents(keyCode)
            }
        }

        override fun onOpenSettings() {
            val intent = Intent(this@VoidInputImeService, MainActivity::class.java).apply {
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            startActivity(intent)
        }
    }
}
