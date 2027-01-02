package app.filterspike

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.AccessibilityServiceInfo
import android.app.KeyguardManager
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.res.Configuration
import android.graphics.Bitmap
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.provider.Settings
import android.util.Log
import android.view.Display
import android.view.WindowInsets
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import android.view.accessibility.AccessibilityWindowInfo
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * The spike's whole loop:
 *
 *  motion (finger-down / scroll / window change)
 *    -> drop rects, show veil if the screen is "risky"
 *    -> debounce
 *    -> capture: the app window only (API 34+, veil stays up) or the whole display
 *       (veil must come down first, so content is exposed until rects appear)
 *    -> photo regions -> exposure classifier (Modesty) -> cover rects
 *    -> show rects, drop veil
 *
 * Every stage is timed into [Metrics].
 */
class FilterService : AccessibilityService() {

    private fun bgExecutor(name: String) = Executors.newSingleThreadExecutor { r ->
        Thread({
            // The XNNPACK pool threads inherit this nice value from the thread that creates them (the worker).
            android.os.Process.setThreadPriority(Exp.int("prio", android.os.Process.THREAD_PRIORITY_LESS_FAVORABLE))
            r.run()
        }, name).apply { isDaemon = true }
    }

    private val main = Handler(Looper.getMainLooper())
    private val worker = bgExecutor("filter-worker")
    /** Accessibility-tree reads are IPC to the app (slow in Chrome); kept off the scan path. */
    private val treeWorker = bgExecutor("filter-tree")
    /** Screenshot callbacks: the ~10 MB HardwareBuffer copy runs here, not on the UI thread that moves covers. */
    private val captureWorker = bgExecutor("filter-capture")
    @Volatile private var treeBusy = false
    private lateinit var prefs: Prefs
    private lateinit var overlay: Overlay
    /** The protected-screen question (FLAG_SECURE screens we cannot capture). */
    private lateinit var secureGate: SecureGate
    /** Class of the current app's last TYPE_WINDOW_STATE_CHANGED (activity or dialog): names a kind of screen. */
    @Volatile private var currentWindowCls = ""
    /** State machine for protected (`FLAG_SECURE`) screens: splash grace, two-capture clear streak, and back-loop guard. */
    private val secureState = SecureScreenState(SECURE_GRACE_MS, SECURE_LEAVE_AGAIN_MS)
    @Volatile private var modesty: Modesty? = null
    /** Photo-cell map model for PhotoRegions (Prefs.regionFinder); null = colour rules only. Worker thread only. */
    private var cellMap: CellMap? = null
    /** Finds faces in covered photos ([checkFaces]); made and used on [faceWorker], which no scan waits for. */
    @Volatile private var smallChild: SmallChild? = null
    private val faceWorker = Executors.newSingleThreadExecutor { r ->
        Thread({ android.os.Process.setThreadPriority(android.os.Process.THREAD_PRIORITY_BACKGROUND); r.run() }, "faces").apply { isDaemon = true }
    }
    /** Main thread: the covers it took back where our captures show them. */
    private val freed = Freed()
    /** Scores whose photos are at [faceWorker], by identity. Worker thread only. */
    private val asking: MutableSet<Modesty.Scores> = java.util.Collections.newSetFromMap(java.util.IdentityHashMap())
    /** Scores of photos already classified by the current model (worker thread only). */
    private val scoreCache = ScoreCache()
    /** Level and sensitivity of the stored scores (worker): a close one is the mean of two views ([ModestyThresholds.isOpen]), so it holds only for them. */
    private var scoredFor: Pair<Int, Sensitivity>? = null
    private val photoPrinter by lazy { PhotoPrinter() }
    /** Classified photos by page position (worker thread); [memoryEpoch] changes (main thread) invalidate it. */
    private val photoMemory = PhotoMemory()
    @Volatile private var memoryEpoch = 0
    private var memoryEpochSeen = 0
    private var scanReason = "start"

    @Volatile private var currentPkg = ""
    /** Last blurred frame per app (a few hundred bytes each, RAM only): the app-switch curtain. */
    private val appFrames = object : LinkedHashMap<String, Pair<Bitmap, Rect>>(16, 0.75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<String, Pair<Bitmap, Rect>>) = size > 24
    }
    private var excluded = false
    /**
     * The app behind each window, as its events told it (a window in [getWindows] does not say): a window of an app that is
     * never filtered is not captured, even while another app counts as the current one.
     */
    private val windowPkgs = object : LinkedHashMap<Int, String>(16, 0.75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<Int, String>) = size > 64
    }
    private var lastMotionAt = 0L
    private var lastMotionKind = "start"
    private var lastDetectionAt = 0L
    @Volatile private var mediaDense = false
    /**
     * The last scan found a screen full of photos (PhotoRegions, not the accessibility tree).
     * Chrome's tree walk never finishes inside its 40ms budget, so [mediaDense] stayed false on
     * a photo grid and photos showed for 1.5-3 s on the first scroll (phone, 4 Dec 2026).
     */
    @Volatile private var regionsDense = false
    private var lastContentScanAt = 0L
    /** The latest content event that came too early for a scan ([ScanPlan.contentWait]); [missedContent] makes up for it, once. */
    private var missedContentAt = 0L
    private val missedContent = Runnable { onMissedContent() }
    /** The generation whose last scan left photos without a score, and how many scans since the last motion only went on with such photos. */
    private var restGen = -1
    private var restScans = 0
    /** The covers went because there was no window to scan (an open shade, the lock screen): look again when there is one ([onWindowsChanged]). */
    private var appHidden = false
    /** Failed captures in a row (not the refused ones: too soon, or a protected screen). */
    private var captureFailures = 0

    /** Vertical scroll offset from scroll events: covers ride along with it instead of a veil. */
    /** ms from the frame callback of our overlay until the display shows it (53, `gfxinfo framestats`, Redmi 13), less [FRAME_LAG_MS]. `exp.txt` `lead`. */
    private val drawLead = Exp.int("lead", 25).toDouble()
    private val scroll = ScrollTracker().apply {
        path.foretell = Exp.int("glide", 1) == 1
        path.lead = drawLead
    }
    /** Tree worker only. */
    private val listProbe = ListScrollProbe()
    private var lastScanStartAt = 0L
    private val coverTimer = CoverTimer()
    /** A row that moves sideways takes its covers along ([slide]). `exp.txt` `slide=0`: they stand until the next scan, as before 29 Dec 2026. */
    private val side = SideScroll().apply { path.foretell = Exp.int("glide", 1) == 1; path.lead = drawLead }
    /** Covers that scrolled off the screen come back with their photos. `exp.txt` `away=0`: only the next scan covers them again, as before 1 Jan 2027. */
    private val awayOn = Exp.int("away", 1) == 1
    /** `exp.txt` `seen=0`: pictures go out with the scroll events, the first at the first event ([ScrollLook]). Else the dp of new content they wait for. */
    private val seenDp = Exp.int("seen", 24)
    /** `exp.txt` `first=0`: all covers of a scan come together at its end ([Overlay.add]). */
    private val firstOn = Exp.int("first", 1) == 1
    private val faceWait = Exp.int("facewait", 1) == 1
    /** Scroll offset of the last picture. */
    private var lookedY = 0f
    private val scrollLook = Runnable {
        if (scanInFlight || excluded || !overlay.isAttached || !canTrack() || !scroll.path.moving(SystemClock.uptimeMillis().toDouble()) ||
            abs(scroll.velocity) >= Overlay.dp(this, FAST_SCROLL_DP_S)) return@Runnable
        scanReason = "scrolling"
        startScan()
    }
    private val slideOn = Exp.int("slide", 1) == 1
    private val settleScroll = Runnable { scroll.settle() }

    /**
     * Bumped on every motion that invalidates the covers (window change, untracked scroll);
     * results of scans started before it are thrown away. A tracked scroll does not bump it:
     * those results are shifted by the distance scrolled since capture instead.
     */
    private var generation = 0
    private var scanInFlight = false
    private var scanStartedAt = 0L
    private var scanPending = false

    private val scanRunnable = Runnable { startScan() }
    /** When the planned [scanRunnable] starts. */
    private var scanDueAt = 0L

    // Smart debounce (16 Dec 2026): a touch or a new window scans as soon as the screenshot interval allows, then
    // once more when the app's events go quiet (the screen settled), instead of one scan after a fixed wait.
    /** When the last screenshot was requested: Android refuses another within [CAPTURE_GAP_MS]. */
    private var lastCaptureAt = 0L
    /** First and latest event of the current burst (touch, window, content while settling). */
    private var burstStartAt = 0L
    private var lastActivityAt = 0L
    private var settleReason = ""
    private val settleRunnable = Runnable { onSettled() }
    /** The last applied scan's coarse pixel sample: an identical capture needs no new scan work. */
    private class FrameSig(val pkg: String, val gen: Int, val anchorY: Float, val w: Int, val h: Int, val px: IntArray,
                           val area: IntArray) {
        fun at(anchorY: Float) = FrameSig(pkg, gen, anchorY, w, h, px, area)
    }
    @Volatile private var lastSig: FrameSig? = null
    /** The regions of the scan that set [lastSig], in bitmap coordinates (reused while only their pixels change). */
    @Volatile private var lastRegions: List<Rect>? = null
    /** Gap between content-event scans: longer while only known photos/videos change ([ContentChange]). */
    @Volatile private var contentGapMs = CONTENT_MIN_GAP_MS

    /**
     * Borderline covers waiting for a second look ([CoverHold]); main thread. [covers] is the whole cover list of that scan,
     * the waiting ones included. Void once [gen] is no longer the current generation (the screen changed).
     */
    private class Held(val gen: Int, val frameAt: Double, val anchorY: Float, val wobble: Float, val covers: List<CoverRect>, val waiting: List<Rect>, val content: Rect, val fullScreenVideo: Boolean)
    private var held: Held? = null

    /**
     * What was covered on a screen when another window opened over it ([Behind]): the [covers] of [window], whole, where they were drawn. Null = nothing, or nothing of it can be seen
     * any more. Main thread. `exp.txt` `behind=0`: such covers go, as before 27 Dec 2026.
     */
    private class Under(val window: Int, val covers: List<CoverRect>)
    private var under: Under? = null
    private val behindOn = Exp.int("behind", 1) == 1
    /** Window events of a keyboard that opens or closes leave the covers in place. `exp.txt` `keyhold=0`: they go, as before 31 Dec 2026. */
    private val keyHold = KeyboardHold()
    private val keyHoldOn = Exp.int("keyhold", 1) == 1
    /** The generation that [keyHold] is about. */
    private var keyHoldGen = -1
    /** What the last change of the windows said; a scan or a window event may have seen the keyboard before it. */
    private var keyboardWasUp = false
    /** Where the system says that the keyboard is. The covers leave more free while it opens ([Keyboard.Opening]). */
    private var keyboardAt: List<IntArray> = emptyList()
    private val keyboardOpening = Keyboard.Opening()
    private val placeKeyboard = Runnable { freeKeyboard() }
    /** The covers that went before the keyboard showed, where they were drawn, and the content's offset then. */
    private var clearedForKeyboard: Pair<List<CoverRect>, Float>? = null
    private val lateClear = Runnable { onLateClear() }
    /** The window that the covers on screen were found in. */
    private var coversWindow = NO_WINDOW_ID

    /** Looks at a playing video without waiting for an event ([VideoWatch]); main thread. */
    private val watch = VideoWatch()
    private val watchRunnable = Runnable { lookAgain() }
    /** The generation whose last look kept a cover it found clean ([VideoWatch.doubtful]): the next scan decides. */
    private var doubtGen = -1
    /** When the model last had its say about the screen (an applied scan). */
    @Volatile private var lastModelAt = 0L
    /** Until its battery cost is measured on the phone, `play` does without it (`exp.txt` `watch=0` turns it off in spike). */
    private val watchOn by lazy { Exp.int("watch", if (BuildConfig.DEBUG_TOOLS) 1 else 0) == 1 }
    private val homePkgs = HashMap<String, Boolean>()

    /**
     * Covers ride along with a display capture too (Android 11-13, or the "display only" test setting), see [OwnCovers].
     * `play` keeps the old way until this is checked on a phone (`exp.txt` `displaytrack=0` turns it off in spike).
     */
    private val displayTrackOn by lazy { Exp.int("displaytrack", if (BuildConfig.DEBUG_TOOLS) 1 else 0) == 1 }
    /** Why the covers on screen may no longer fit: the next settled scan takes them off for one capture. Main thread. */
    private var peekWhy: String? = null
    private var lastPeekAt = 0L
    /** The last scan saw a short-video player: every swipe there brings another video under the cover. */
    @Volatile private var shortVideo = false
    /** Our covers in a display capture. [covers] at the capture's scroll offset, [masks]: pixels that may be theirs. */
    private class OwnInFrame(val covers: List<CoverRect>, val masks: List<IntArray>)

    /** False until the user has accepted the prominent disclosure (spec 8.4.2): no capture before. */
    private var started = false
    private var screenOffRegistered = false

    private val screenOffReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == Intent.ACTION_SCREEN_ON) {
                DailyMetrics.onScreen(this@FilterService, true)
                return
            }
            if (intent?.action != Intent.ACTION_SCREEN_OFF) return
            DailyMetrics.onScreen(this@FilterService, false)
            cancelScans()
            generation++
            // Nothing from before the screen went off may carry over: scroll offsets, saved veil frames (they
            // hold screen pixels), and a pending protected-screen grace period.
            scroll.resetMotion()
            side.reset()
            appFrames.clear()
            runCatching { worker.execute { PhotoRegions.clearCache() } }
            // An open question would lie on the lock screen and take its touches. It comes back with the first refused capture.
            val gateWasShown = ::secureGate.isInitialized && secureGate.isShown
            if (gateWasShown) secureGate.hide()
            secureState.onScreenOff(gateWasShown)
            if (::overlay.isInitialized) {
                under = null
                overlay.opened.clear()   // photos the user opened stay open until now (user, 26 Dec 2026)
                overlay.clearRects()
                overlay.hideVeil(immediate = true)
                overlay.setVeilFrame(null, null)
            }
            appHidden = true
        }
    }

    override fun onServiceConnected() {
        prefs = Prefs(this)
        instance = this
        reapplyServiceInfo()
        // HyperOS sometimes ignores setServiceInfo during initial bind; retry shortly after.
        main.postDelayed({ if (instance === this) reapplyServiceInfo() }, 500L)
        ensureStarted()
        returnToSetup()
        StopNotice.onConnected(this)
        DailyMetrics.onServiceConnected(this)
        DailyMetrics.send(this)
    }

    /**
     * Setup step 2 done: if the in-app guide sent the user to Settings a few minutes ago, bring the home
     * screen (step 3) back, so nobody hunts for "back" through three Settings pages. A bound accessibility
     * service may start activities from the background. Enabling from Settings on its own does nothing.
     */
    private fun returnToSetup() {
        val openedAt = prefs.a11yGuideOpenedAt
        if (openedAt == 0L) return
        prefs.a11yGuideOpenedAt = 0L
        if (!prefs.consented || System.currentTimeMillis() - openedAt > SETUP_RETURN_WINDOW_MS) return
        // Let the system's confirm dialog close first.
        main.postDelayed({
            runCatching {
                startActivity(
                    Intent(this, HomeActivity::class.java).addFlags(
                        Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                )
            }
        }, 600L)
    }

    /**
     * Sets the service flags again at runtime. On the Redmi 13 (HyperOS, 6 Dec 2026) the first enable after an
     * install often leaves `windows` empty (the XML flagRetrieveInteractiveWindows not in effect), so no app
     * window is found and nothing is scanned until the user toggles the service off and on again.
     */
    private fun reapplyServiceInfo() {
        val info = serviceInfo ?: return
        info.flags = info.flags or AccessibilityServiceInfo.FLAG_RETRIEVE_INTERACTIVE_WINDOWS or
            AccessibilityServiceInfo.FLAG_INCLUDE_NOT_IMPORTANT_VIEWS
        serviceInfo = info
    }

    private var lastReapplyAt = 0L
    /** Fallback window id from AccessibilityEvent when `windows` is empty on first enable (HyperOS bug). */
    private var lastAppWindowId = NO_WINDOW_ID
    /** While `windows` is empty and window capture fails, fall back to display capture until this uptime. */
    private var windowCaptureFallbackUntil = 0L
    /** The GPU failed while the model ran ([useCpu]); until the process ends the model stays on the CPU. Worker thread only. */
    private var gpuBroken = false
    @Volatile private var modelsLoading = false
    @Volatile private var lastModelLoadAttemptAt = 0L

    override fun onConfigurationChanged(newConfig: Configuration) {
        super.onConfigurationChanged(newConfig)
        if (!started) return
        cancelScans()
        generation++
        scroll.resetMotion()
        side.reset()
        appFrames.clear()
        under = null
        if (::overlay.isInitialized) {
            overlay.clearRects()
            overlay.hideVeil(immediate = true)
            overlay.setVeilFrame(null, null)
            onMotion("window", WINDOW_DEBOUNCE_MS)   // an app that handles the change by itself may send no event
        }
    }

    /**
     * Starts the overlay and loads the models, but only after consent. The service can be
     * switched on in Android settings without opening the app; it then stays idle (no capture,
     * no overlay) until the disclosure is accepted, and picks up consent on the next event.
     */
    private fun ensureStarted(): Boolean {
        if (started) return true
        if (!prefs.consented) return false
        started = true
        if (!screenOffRegistered) {
            registerReceiver(screenOffReceiver, IntentFilter(Intent.ACTION_SCREEN_OFF).apply { addAction(Intent.ACTION_SCREEN_ON) })
            screenOffRegistered = true
        }
        DailyMetrics.onFilterStarted(this)
        Metrics.init(this)
        Stats.markActive(this)
        ReportMail.clearCache(this)
        overlay = Overlay(
            this, scroll.path, side,
            pkgNow = { currentPkg },
            onReport = if (getString(R.string.contact_email).isNotEmpty()) ::reportRevealedPhoto else null,
        ) { onTouch() }
        secureGate = SecureGate(this)
        overlay.attach()
        loadModels()
        FlavorHooks.onServiceStarted(this)
        return true
    }

    private var reportMailBusy = false

    /**
     * User tapped the mail-report button next to "cover again" on a revealed photo.
     * Captures one fresh frame on demand, crops strictly to [screenRect], writes a single
     * overwritten cache file, and opens the phone's mail app for the user to review and send.
     */
    private fun reportRevealedPhoto(cover: CoverRect, screenRect: Rect) {
        if (!started || !prefs.consented || excluded || isExcluded(currentPkg) || reportMailBusy) return
        reportMailBusy = true
        overlay.hideButtonsForReport()
        fun fail() {
            reportMailBusy = false
            if (started) overlay.showNotice(getString(R.string.report_mail_failed))
        }
        fun takeOnce(retried: Boolean) {
            if (!started || !prefs.consented || excluded || isExcluded(currentPkg)) {
                reportMailBusy = false
                return
            }
            val display = displayBounds()
            val win = if (!usesDisplayCapture()) windowToScan(windows) else null
            val winBounds = if (win != null) Rect().also { win.getBoundsInScreen(it) } else display
            val onCaptured: (Bitmap?, String?) -> Unit = { bmp, err ->
                if (bmp == null) {
                    if (err == "throttled" && !retried && started) {
                        main.postDelayed({ takeOnce(retried = true) }, CAPTURE_GAP_MS)
                    } else {
                        fail()
                    }
                } else {
                    captureWorker.execute {
                        val file = try {
                            ReportMail.savePhoto(this, bmp, screenRect, winBounds)
                        } finally {
                            bmp.recycle()
                        }
                        main.post {
                            reportMailBusy = false
                            if (!started) return@post
                            if (file != null) ReportMail.openMail(this, file, prefs, cover.why)
                            else overlay.showNotice(getString(R.string.report_mail_failed))
                        }
                    }
                }
            }
            if (win != null) captureWindow(win.id, onCaptured) else captureDisplay(onCaptured)
        }
        val wait = max(captureWait(), if (usesDisplayCapture()) VEIL_DOWN_SETTLE_MS else 0L)
        if (wait > 0L) main.postDelayed({ takeOnce(retried = false) }, wait) else takeOnce(retried = false)
    }

    // ---- collector flavor: error reports (spec 6.2.7); no-ops elsewhere ----------------------

    /** A report screen opened (main thread): drop the covers and stop scanning until [resumeAfterReport]. */
    fun pauseForReport() {
        if (!started) return
        cancelScans()
        generation++
        overlay.clearRects()
        overlay.hideVeil(immediate = true)
    }

    fun resumeAfterReport() {
        if (started && !excluded) scheduleScan(WINDOW_DEBOUNCE_MS, "report")
    }

    /** Scores one box of a report frame on the worker thread; null when no model is loaded. */
    fun classifyForReport(bmp: Bitmap, r: Rect, done: (Modesty.Scores?) -> Unit) {
        worker.execute {
            val s = runCatching { modesty?.classify(bmp, r) }.getOrNull()
            main.post { done(s) }
        }
    }

    private fun loadModels() {
        if (modelsLoading) return
        modelsLoading = true
        lastModelLoadAttemptAt = SystemClock.uptimeMillis()
        worker.execute {
            try {
                scoreCache.clear()
                loadModesty()
                cellMap?.close()
                cellMap = runCatching { CellMap(this) }
                    .onFailure { Log.e(TAG, "cellmap model (colour rules stay)", it) }
                    .getOrNull()
                asking.clear()
                runCatching { faceWorker.execute {
                    smallChild?.close()
                    smallChild = runCatching { SmallChild(this) }
                        .onFailure { Log.e(TAG, "face finder (small children by the whole photo only)", it) }
                        .getOrNull()
                } }
                warmUpRegions()
                modesty?.let { m -> runCatching { m.batchSelfCheck() }
                    .onSuccess { d -> if (d != null) Log.i(TAG, "modesty batch vs single: max score diff %.4f".format(java.util.Locale.US, d)) }
                    .onFailure { Log.e(TAG, "modesty batch check", it); if (it is Modesty.GpuError) useCpu() } }
                // Spike experiment (exp.txt "selfbench=1"): 30 back-to-back invokes on this worker thread, to tell
                // "slow in the app process" from "slow only next to a scrolling app".
                if (Exp.int("selfbench", 0) == 1) modesty?.let { m -> runCatching {
                    val bmp = Bitmap.createBitmap(640, 640, Bitmap.Config.ARGB_8888)
                    val rnd = java.util.Random(7)   // deterministic noise: scores comparable across delegates/builds
                    bmp.setPixels(IntArray(640 * 640) { 0xFF000000.toInt() or rnd.nextInt(0x1000000) }, 0, 640, 0, 0, 640, 640)
                    val ms = ArrayList<Double>()
                    m.resetTimes()
                    repeat(30) { val t = System.nanoTime(); m.classify(bmp, Rect(0, 0, 640, 640)); ms += (System.nanoTime() - t) / 1e6 }
                    Log.i(TAG, "selfbench stages per call (ms): draw %.1f pixels %.1f fill %.1f run %.1f".format(java.util.Locale.US,
                        m.stageNs[0] / 30e6, m.stageNs[1] / 30e6, m.stageNs[2] / 30e6, m.stageNs[3] / 30e6))
                    m.classify(bmp, Rect(0, 0, 640, 640)).let { Log.i(TAG, "selfbench scores: w %.5f c %.5f r %.5f m %.5f n %.5f s %.5f".format(
                        java.util.Locale.US, it.woman, it.casual, it.reveal, it.manPartial, it.nude, it.strong)) }
                    bmp.recycle()
                    ms.sort()
                    Log.i(TAG, "selfbench: classify ms min %.1f median %.1f mean %.1f max %.1f".format(
                        java.util.Locale.US, ms.first(), ms[ms.size / 2], ms.average(), ms.last()))
                } }
            } finally {
                modelsLoading = false
            }
            // The scans asked for meanwhile were skipped, and a still screen sends no other event.
            if (modesty != null) main.post { if (started && !excluded && currentPkg.isNotEmpty()) scheduleScan(captureWait(), "start") }
        }
    }

    /** Worker thread. */
    private fun loadModesty() {
        modesty = runCatching { Modesty.createBest(this, gpu = !gpuBroken) }
            .onSuccess { Log.i(TAG, "modesty model loaded (${it.backend}), nudity output: ${it.hasNude}") }
            .onFailure { Metrics.lastError = "מודל הצניעות לא נטען: ${it.message}"; Log.e(TAG, "modesty model", it) }
            .getOrNull()
    }

    /** Worker thread: the GPU failed while the model ran, so the CPU takes over. */
    private fun useCpu() {
        gpuBroken = true
        runCatching { modesty?.close() }
        loadModesty()
    }

    /**
     * The first PhotoRegions.find after start took ~500 ms (cold ART JIT; later scans ~40 ms on the Redmi 13,
     * 6 Dec 2026), so the first screen waited half a second for its covers. Runs it on a synthetic grid of noisy
     * tiles first, on the worker thread that scans.
     */
    private fun warmUpRegions() = runCatching {
        val w = 1080; val h = 2460; val rnd = java.util.Random(1)   // Redmi 13 screen: the cell map warms up at its real size
        val px = IntArray(w * h) { i ->
            val x = i % w; val y = i / w
            if (x % 360 < 16 || y % 480 < 16) -1 else 0xFF000000.toInt() or rnd.nextInt(0x1000000)
        }
        val bmp = Bitmap.createBitmap(px, w, h, Bitmap.Config.ARGB_8888)
        val t = SystemClock.uptimeMillis()
        repeat(3) { PhotoRegions.find(bmp, Rect(0, 0, w, h)) }
        val t2 = SystemClock.uptimeMillis()
        cellMap?.let { cm -> repeat(3) { cm.mask(bmp, Rect(0, 104, w, h - 68)) } }
        bmp.recycle()
        Log.i(TAG, "PhotoRegions warm-up: ${t2 - t} ms, cellmap warm-up: ${SystemClock.uptimeMillis() - t2} ms (last ${"%.1f".format(java.util.Locale.US, cellMap?.lastMs ?: 0.0)} ms)")
    }

    /** Called on the main thread when the user accepts or withdraws consent in the app. */
    fun onConsentChanged() {
        if (prefs.consented) ensureStarted() else stopFiltering()
    }

    /** Consent withdrawn in the app: remove every overlay and stop capturing at once. */
    private fun stopFiltering() {
        if (!started) return
        started = false
        reportMailBusy = false
        ReportMail.clearCache(this)
        DailyMetrics.onFilterStopped(this)
        FlavorHooks.onServiceStopped(this)
        if (screenOffRegistered) {
            runCatching { unregisterReceiver(screenOffReceiver) }
            screenOffRegistered = false
        }
        cancelScans()
        generation++
        overlay.opened.clear()
        overlay.detach()
        secureGate.hide()
        appFrames.clear()
        worker.execute {
            modesty?.close(); modesty = null
            cellMap?.close(); cellMap = null
            runCatching { faceWorker.execute { smallChild?.close(); smallChild = null } }
            scoreCache.clear()
            PhotoRegions.clearCache()
        }
    }

    override fun onDestroy() {
        val wasStarted = started
        instance = null
        started = false
        reportMailBusy = false
        ReportMail.clearCache(this)
        StopNotice.onStopped(this)
        DailyMetrics.onFilterStopped(this)
        DailyMetrics.flush(this)
        if (wasStarted) FlavorHooks.onServiceStopped(this)
        if (screenOffRegistered) {
            runCatching { unregisterReceiver(screenOffReceiver) }
            screenOffRegistered = false
        }
        main.removeCallbacksAndMessages(null)
        if (::overlay.isInitialized) overlay.detach()
        if (::secureGate.isInitialized) secureGate.hide()
        appFrames.clear()
        worker.execute {
            modesty?.close(); modesty = null
            cellMap?.close(); cellMap = null
            PhotoRegions.clearCache()
        }
        worker.shutdown()
        faceWorker.execute { smallChild?.close(); smallChild = null }
        faceWorker.shutdown()
        treeWorker.shutdown()
        captureWorker.shutdown()
        super.onDestroy()
    }

    override fun onInterrupt() {}

    override fun onAccessibilityEvent(e: AccessibilityEvent) {
        if (!ensureStarted()) return
        if (e.eventType == AccessibilityEvent.TYPE_WINDOWS_CHANGED) return onWindowsChanged()   // it names no package
        val pkg = e.packageName?.toString() ?: return
        if (pkg in OVERLAY_PKGS && e.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED) onSystemWindow()
        // System overlays (status bar, HyperOS floating plugins, keyboards) are not the app the
        // user is in: letting them change currentPkg broke per-app logic such as auto-skip in
        // YouTube Shorts (miui.systemui.plugin took over, phone, 5 Dec 2026).
        if (pkg != currentPkg && isNoApp(pkg)) return

        // Keep currentPkg accurate even if a late window event from the previous app arrived
        // or the foreground app only sent scroll/content events (phone, 5 Dec 2026: YouTube stayed
        // stuck as currentPkg while scrolling Facebook).
        if (pkg != currentPkg && (currentPkg.isEmpty() ||
                e.eventType == AccessibilityEvent.TYPE_VIEW_SCROLLED ||
                e.eventType == AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED)) {
            onAppChanged(pkg)
        }
        // Before handling the event, so synchronous scans (e.g. onScrolled) and noteUnder() already see the window id.
        rememberAppWindow(pkg, e)
        when (e.eventType) {
            AccessibilityEvent.TYPE_WINDOW_STATE_CHANGED -> {
                currentWindowCls = screenClass(currentPkg, e.className?.toString() ?: "", currentWindowCls)
                // Display capture (API 30-33) gives a black frame, not an error, and our own question
                // window is in that frame: leaving the protected screen is noticed here instead.
                if (usesDisplayCapture()) {
                    if (secureState.onDisplayWindowChanged(secureKindKey(), secureGate.key)) secureGate.hide()
                }
                // No black cover on arrival at a screen that refused capture before (removed 17 Dec
                // 2026): WhatsApp protects a contact's photo but not a group's in the same screens, so
                // every group/unprotected avatar flashed black for a moment (user). Cover only after
                // this scan's capture is actually refused (user, 16 Dec 2026: never cover blindly).
                logDebug { "window event: id=${e.windowId} covers in $coversWindow cls=${e.className} changes=${e.contentChangeTypes}" }
                val same = e.windowId != NO_WINDOW_ID && e.windowId == coversWindow
                val appeared = e.contentChangeTypes and AccessibilityEvent.CONTENT_CHANGE_TYPE_PANE_APPEARED != 0
                if (keyHoldOn && same && appeared) keyboardOpening.expect(SystemClock.uptimeMillis())
                if (!excluded) noteKeyboard(windows)
                onMotion("window", WINDOW_DEBOUNCE_MS, same, pane = appeared || e.contentChangeTypes and AccessibilityEvent.CONTENT_CHANGE_TYPE_PANE_DISAPPEARED != 0)
            }
            AccessibilityEvent.TYPE_VIEW_SCROLLED -> onScrolled(e)
            AccessibilityEvent.TYPE_WINDOW_CONTENT_CHANGED -> onContentChanged()
        }
    }

    /**
     * Window id for the empty-`windows` fallback, taken only from the app the user is in: a late
     * event from the previous app must not make the fallback capture that app's (old) window.
     * The same for [windowPkgs]: a widget's events carry the home screen's window id and the widget's package.
     */
    private fun rememberAppWindow(pkg: String, e: AccessibilityEvent) {
        if (pkg != currentPkg || e.windowId == NO_WINDOW_ID) return
        if (e.windowId != lastAppWindowId) windowCaptureFallbackUntil = 0L
        lastAppWindowId = e.windowId
        windowPkgs[e.windowId] = pkg
    }

    private fun onAppChanged(pkg: String) {
        currentPkg = pkg
        currentWindowCls = ""
        scroll.onAppChanged()
        side.reset()
        listProbe.reset()
        pendingList.set(null)
        secureState.onAppChanged()
        secureGate.hide()
        memoryEpoch++
        lastAppWindowId = NO_WINDOW_ID
        windowCaptureFallbackUntil = 0L
        mediaDense = false
        regionsDense = false
        skipStreak = 0; streakNotified = false   // the runaway guard is per app visit
        // Curtain on app switch: the blurred last frame of the app we enter (it usually reopens
        // where it was). Unknown app: keep the current blurred frame, which still reads as frosted
        // glass fading into the new app. The flat curtain was ugly (user, 4 Dec 2026).
        appFrames[pkg]?.let { (f, r) -> overlay.setVeilFrame(f, r) }
        val wasExcluded = excluded
        excluded = isExcluded(pkg)
        if (excluded) {
            cancelScans()
            generation++
            under = null
            overlay.detach()
        } else if (wasExcluded) {
            overlay.attach()
        }
    }

    /** A window of System UI opened (the shade, the volume panel): covers must not float over it when it hides the app. */
    private fun onSystemWindow() {
        if (!excluded && overlay.isAttached && overlay.currentRects.isNotEmpty()) scheduleScan(WINDOW_DEBOUNCE_MS, "content")
    }

    /** The shade opened over the covers or closed again, the phone was unlocked: often no event of the app itself tells. */
    private fun onWindowsChanged() {
        noteKeyboard(windows)
        val toggled = keyboardWasUp != keyboardAt.isNotEmpty()
        keyboardWasUp = keyboardAt.isNotEmpty()
        // It opened or closed: the app may have moved its content without a scroll.
        if (toggled && !excluded && overlay.isAttached) scheduleScan(WINDOW_DEBOUNCE_MS, "content")
        if (excluded || !overlay.isAttached || !appHidden && overlay.currentRects.isEmpty()) return
        val appSeen = windowToScan(windows) != null
        if (appSeen == !appHidden) return
        if (appSeen) onMotion("window", WINDOW_DEBOUNCE_MS) else scheduleScan(0L, "content")
    }

    /** Content changing without motion (carousels, lazy-loaded images). Rate-limited. */
    private fun onContentChanged() {
        if (excluded || !overlay.isAttached) return
        // While a touch or window change settles, content events mean the screen is still drawing.
        if (main.hasCallbacks(settleRunnable)) noteActivity()
        val now = SystemClock.uptimeMillis()
        // A second look is already scheduled and sees this change too; a content scan would only postpone it.
        val wait = max(if (held?.gen == generation) CAPTURE_GAP_MS else 0L,
            ScanPlan.contentWait(now, lastMotionAt, lastContentScanAt, contentGapMs))
        if (wait == 0L) {
            lastContentScanAt = now
            scheduleScan(CONTENT_DEBOUNCE_MS, "content")
        } else {
            // Too early. No other event may follow (a photo that loads late), so look once when the time comes.
            missedContentAt = now
            if (!main.hasCallbacks(missedContent)) main.postDelayed(missedContent, wait)
        }
    }

    private fun onMissedContent() {
        if (excluded || !overlay.isAttached) return
        // A scan that is planned, or that started after the event, sees the change by itself.
        if (scanIsNear() || main.hasCallbacks(settleRunnable) || lastScanStartAt > missedContentAt + SETTLE_QUIET_MS / 2) return
        val now = SystemClock.uptimeMillis()
        lastContentScanAt = now
        scheduleScan(max(captureWait(), missedContentAt + CONTENT_DEBOUNCE_MS - now), "content")
    }

    /** Applies the user's settings that the overlay reads directly. */
    private fun syncPrefs() {
        overlay.showLabels = prefs.debugLabels
        overlay.touchEnabled = prefs.touchTrigger
        overlay.revealEnabled = prefs.revealButton
        overlay.fades = !usesDisplayCapture()
        overlay.blurred = prefs.blurCovers
        overlay.remembers = awayOn && !usesDisplayCapture()
    }

    /** [sameWindow]: the window of the covers told of a change; it may be only the keyboard ([KeyboardHold]). */
    private fun onMotion(kind: String, debounceMs: Long, sameWindow: Boolean = false, pane: Boolean = false) {
        if (excluded || !overlay.isAttached) return
        syncPrefs()
        noteMotion(kind)
        peekWhy = null
        generation++
        memoryEpoch++   // untracked motion: page positions are no longer comparable
        if (kind == "window") {
            listProbe.reset()
            pendingList.set(null)
            noteUnder()
        }
        // System trigger: rects never follow moving content, they just go.
        if (!staysForKeyboard(kind, sameWindow, pane)) {
            overlay.clearRects()
            if (kind == "window") coverAround()
        }
        if (shouldVeil()) overlay.showVeil()
        if (kind == "scroll") scheduleScan(debounceMs, kind) else scanNowAndSettle(kind)
    }

    /** The covers of a window that only opened or closed the keyboard stay until the next scan. Not with a display capture: a scan can't see what is under them there. */
    private fun staysForKeyboard(kind: String, sameWindow: Boolean, pane: Boolean): Boolean {
        val now = SystemClock.uptimeMillis()
        main.removeCallbacks(lateClear)
        val same = keyHoldOn && kind == "window" && sameWindow && !usesDisplayCapture()
        // Covers that went already may come back only for the same page.
        if (!same || !keyHold.waiting && overlay.currentRects.isNotEmpty()) { keyHold.done(); clearedForKeyboard = null }
        keyHoldGen = generation
        if (!keyHold.window(now, same, keyboardAt.isNotEmpty(), pane)) return false
        main.postDelayed(lateClear, keyHold.wait(now))
        return true
    }

    private fun onLateClear() {
        if (keyHoldGen != generation) return keyHold.done()
        val now = SystemClock.uptimeMillis()
        if (keyHold.late(now) != KeyboardHold.Act.CLEAR) return
        clearedForKeyboard = overlay.drawn().map { (c, r) -> c.copy(rect = r) } to anchorAt(now.toDouble())
        overlay.clearRects()
        coverAround()
    }

    /** The keyboard moved: covers that wait stay, and those that just went come back. */
    private fun holdForKeyboard() {
        val now = SystemClock.uptimeMillis()
        if (keyHoldGen != generation) return
        val act = keyHold.keyboard(now)
        if (act == KeyboardHold.Act.RESTORE) clearedForKeyboard?.let { (covers, anchor) ->
            if (overlay.currentRects.isEmpty() && covers.isNotEmpty()) {
                Log.d(TAG, "keyboard: ${covers.size} covers are back")
                overlay.setRects(covers, anchor)
            }
        }
        clearedForKeyboard = null
        if (!keyHold.waiting) return
        main.removeCallbacks(lateClear)
        main.postDelayed(lateClear, keyHold.wait(now))
    }

    /** A scan placed the covers anew. */
    private fun endKeyboardHold() {
        main.removeCallbacks(lateClear)
        keyHold.done()
        clearedForKeyboard = null
    }

    /**
     * Another window comes over what is covered now: some of it may still be seen around the new one ([Behind]). Not on the home screen, whose window is empty where the wallpaper shows.
     * A display capture has everything in it that can be seen. [front]: the window that was photographed, null = the one that the system says is in front.
     */
    private fun noteUnder(front: Int? = null) {
        if (!behindOn || usesDisplayCapture() || onHomeScreen()) { under = null; return }
        // A list in the sheet itself moved on: what was covered in the sheet is not behind it, and would come back over the screen when it closes.
        if (under != null && (front ?: windowToScan(windows)?.id) == coversWindow) return
        val now = overlay.drawn().filter { !it.first.behind && !it.second.isEmpty }.map { (c, r) -> c.copy(rect = r) }
        // A menu over a dialog: both may have covers.
        if (now.isNotEmpty()) under = under.let { Under(it?.window ?: coversWindow, it?.covers.orEmpty() + now) }
    }

    /** Until the new window is photographed its bounds tell where it is. When it closed again, the covers are back before the photos can be seen. */
    private fun coverAround() {
        val u = under ?: return
        val w = windowToScan(windows) ?: return
        val left = if (w.id != u.window) u.covers.flatMap { c -> strips(c, Behind.minus(ints(c.rect), ints(Rect().also { w.getBoundsInScreen(it) }))) }
            else if (coversWindow != u.window) u.covers else return     // the same window may show another screen now
        if (left.isNotEmpty()) overlay.setRects(left)
    }

    /** The parts [left] of cover [c], which is behind another window now. No round corners where it was cut. */
    private fun strips(c: CoverRect, left: List<IntArray>): List<CoverRect> = left.map {
        c.copy(rect = Rect(it[0], it[1], it[2], it[3]), openTop = c.openTop || it[1] > c.rect.top, openBottom = c.openBottom || it[3] < c.rect.bottom, revealable = false, behind = true)
    }

    private fun noteMotion(kind: String) {
        lastMotionAt = SystemClock.uptimeMillis()
        lastMotionKind = kind
        restScans = 0
        contentGapMs = CONTENT_MIN_GAP_MS   // what the user does usually brings new content
    }

    /**
     * Covers follow the content where the capture leaves our overlays out (window capture, API 34+), and
     * since 24 Dec 2026 in display captures too, where the scan leaves out what is under them ([OwnCovers]).
     */
    private fun canTrack(): Boolean = prefs.veilMode != VeilMode.ALWAYS &&
        if (usesDisplayCapture() || SystemClock.uptimeMillis() < windowCaptureFallbackUntil) displayTrackOn else true

    /** Covers follow the content although the captures show them ([OwnCovers]). */
    private fun tracksInDisplay() = (usesDisplayCapture() || SystemClock.uptimeMillis() < windowCaptureFallbackUntil) && canTrack()

    private fun soundPlays() = runCatching { getSystemService(android.media.AudioManager::class.java).isMusicActive }.getOrDefault(false)

    /** Display capture only: something hints that the covers on screen no longer fit what is under them. */
    private fun doubtCovers(why: String) {
        if (tracksInDisplay() && overlay.drawn().isNotEmpty()) peekWhy = why
    }

    /** Take the covers off for this capture? Only on a settled screen, and not again and again. */
    private fun mayPeek(reason: String): Boolean =
        peekWhy != null && reason != "scrolling" && !main.hasCallbacks(settleRunnable) && scroll.velocity == 0f &&
            SystemClock.uptimeMillis() - lastPeekAt >= PEEK_GAP_MS

    /**
     * Scrolling without a veil (user, 5 Dec 2026): covers move with the content, and the screen is
     * rescanned while it scrolls, so a new photo is covered once it is classified (cover after
     * classify; the veil is an opt-in setting now). Events without a usable distance fall back
     * to the old path: drop the covers, optional veil, scan when the screen stops.
     */
    private fun onScrolled(e: AccessibilityEvent) {
        if (excluded || !overlay.isAttached) return
        main.removeCallbacks(settleRunnable)   // a scroll has its own scans while moving and when it stops
        if (!canTrack()) return onMotion("scroll", SCROLL_DEBOUNCE_MS)
        val before = scroll.y
        val kind = scroll.onScroll(e)
        logDebug { "scroll $kind pkg=$currentPkg cls=${e.className} d=${e.scrollDeltaX},${e.scrollDeltaY} " +
            "pos=${e.scrollY}/${e.maxScrollY} x=${e.scrollX}/${e.maxScrollX} sent=${e.eventTime} y=${scroll.y.toInt()} v=${scroll.velocity.toInt()}" }
        when (kind) {
            ScrollTracker.Kind.UNKNOWN -> return onMotion("scroll", SCROLL_DEBOUNCE_MS)
            // The covers stay where they are for this one event; the scan below measures them again. In a display capture that scan could not see what is under them.
            ScrollTracker.Kind.FIRST -> if (usesDisplayCapture()) return onMotion("scroll", SCROLL_DEBOUNCE_MS)
            ScrollTracker.Kind.VERTICAL -> {
                // Chrome says so when a link opens another page at its top, and covers of the old page came up over it (Redmi, 1 Jan 2027).
                if (abs(scroll.y - before) > displayBounds().height()) overlay.forgetAway()
                onContentMoved()
            }
            ScrollTracker.Kind.LIST -> probeList(e)
            ScrollTracker.Kind.HORIZONTAL -> slide(e)   // the rescan below places new ones
            ScrollTracker.Kind.DUPLICATE -> return   // the same motion, already counted
        }
        if (kind == ScrollTracker.Kind.HORIZONTAL) doubtCovers("carousel")
        else if (shortVideo) doubtCovers("short video")
        else if (peekWhy == "touch") peekWhy = null   // that finger-down was the start of this scroll
        releaseHeld("scroll")   // no second look at a moving photo: cover it now, the cover rides along
        syncPrefs()
        noteMotion("scroll")
        // Rescan while scrolling slowly enough to read; a fling waits for the settle scan.
        val now = SystemClock.uptimeMillis()
        if (seenDp > 0 && kind == ScrollTracker.Kind.VERTICAL) planScrollLook()
        else if (!scanInFlight && now - lastScanStartAt >= SCROLL_SCAN_GAP_MS &&
            abs(scroll.velocity) < Overlay.dp(this, FAST_SCROLL_DP_S)
        ) {
            scanReason = "scrolling"
            startScan()
        }
        scheduleScan(SCROLL_DEBOUNCE_MS, "scroll")   // and once more when it stops
    }

    /** The next picture while the content scrolls: when something new is in sight and Android takes one ([ScrollLook]). [scrollLook] checks the speed. */
    private fun planScrollLook() {
        main.removeCallbacks(scrollLook)
        if (scanInFlight) return     // [afterScan] plans it
        val now = SystemClock.uptimeMillis().toDouble()
        if (!scroll.path.moving(now)) return
        val wait = ScrollLook.wait(scroll.path.offset(now) - lookedY, Overlay.dp(this, seenDp).toFloat(), scroll.velocity / 1000, captureWait()) ?: return
        main.postDelayed(scrollLook, wait)
    }

    /**
     * A carousel or a shelf moved sideways: the covers inside it go along, the others stay. Where it is on the screen is asked once a gesture, off the main thread (IPC).
     * Not with a display capture: what is under a cover there is not known, and [doubtCovers] looks again.
     */
    private fun slide(e: AccessibilityEvent) {
        val dx = scroll.sideways(e)
        if (!slideOn || usesDisplayCapture() || dx == 0) return
        when (side.moved("${e.windowId}/${e.className}/${e.maxScrollX}", dx, scroll.sentAt(e).toDouble())) {
            SideScroll.Heard.OTHER -> return
            SideScroll.Heard.SAME -> overlay.onMoved()
            SideScroll.Heard.NEW -> {
                overlay.sideStart(side.before)
                val ev = AccessibilityEvent(e)
                val gen = generation; val gesture = side.gesture
                treeWorker.execute {
                    val r = Rect()
                    val at = SystemClock.uptimeMillis()
                    val found = runCatching { ev.source?.getBoundsInScreen(r) != null }.getOrDefault(false) && !r.isEmpty
                    main.post {
                        if (generation != gen || side.gesture != gesture) return@post
                        val rides = found && overlay.slide(r, at)
                        logDebug { "sideways: row [${r.left},${r.top},${r.right},${r.bottom}] covers ride=$rides, asked in ${SystemClock.uptimeMillis() - at}ms" }
                        if (!rides) side.nothingThere()
                    }
                }
            }
        }
    }

    private fun onContentMoved() {
        overlay.onMoved()
        main.removeCallbacks(settleScroll)
        main.postDelayed(settleScroll, ScrollTracker.IDLE_MS + 10)
    }

    /** Latest AdapterView scroll event waiting for the tree worker; older ones are dropped. */
    private val pendingList = java.util.concurrent.atomic.AtomicReference<AccessibilityEvent?>()

    /** Measures an AdapterView scroll on the tree worker (IPC), then moves the covers. */
    private fun probeList(e: AccessibilityEvent) {
        if (pendingList.getAndSet(AccessibilityEvent(e)) != null) return   // a probe is already queued
        val gen = generation
        val pkg = currentPkg
        treeWorker.execute {
            val ev = pendingList.getAndSet(null) ?: return@execute
            val dy = runCatching { listProbe.measure(ev) }.getOrNull()
            val at = listProbe.measuredAt
            val top = listProbe.top; val bottom = listProbe.bottom; val boundsAt = listProbe.boundsAt
            if (dy != null && dy != 0) main.post {
                if (generation != gen || currentPkg != pkg) return@post
                overlay.within(top, bottom, boundsAt)
                scroll.addMove(dy, sentAt = at)
                onContentMoved()
            }
        }
    }

    /**
     * Finger down. With tracked scrolling the covers stay put (the scroll events that follow move
     * them); a tap that changes the screen is caught by the scan below or by a window change.
     */
    private fun onTouch() {
        if (excluded || !overlay.isAttached) return
        // Typing changes text, not photos (14 Dec 2026): with the keyboard up, a touch schedules no scan. A photo that
        // does appear (a new chat message) comes with a content or window event, which scans on its own.
        if (keyboardShown()) { Metrics.touchSkipped++; Log.d(TAG, "touch: keyboard up, no scan"); return }
        if (!canTrack()) return onMotion("touch", TOUCH_DEBOUNCE_MS)
        syncPrefs()
        noteMotion("touch")
        // A covered video goes on under its cover, unseen: a tap looks at it again.
        if (soundPlays()) doubtCovers("touch")
        scanNowAndSettle("touch")
    }

    /** Milliseconds until Android accepts another screenshot (0 = now). */
    private fun captureWait(): Long = max(0L, lastCaptureAt + CAPTURE_GAP_MS - SystemClock.uptimeMillis())

    /**
     * A scan right away (or when the screenshot interval ends: earlier it would only be refused), so a photo that
     * appears is covered as soon as possible; and a settle scan once events go quiet, for what was still drawing.
     */
    private fun scanNowAndSettle(reason: String) {
        // A finger down usually starts a scroll: wait a moment, so its scroll scan takes the capture instead.
        scheduleScan(max(captureWait(), if (reason == "touch") TOUCH_QUICK_MS else 0L), reason)
        if (!main.hasCallbacks(settleRunnable)) settleReason = reason
        noteActivity()
    }

    /** Pushes the settle scan back while the screen keeps changing, up to [SETTLE_MAX_MS] after the burst began. */
    private fun noteActivity() {
        val now = SystemClock.uptimeMillis()
        if (!main.hasCallbacks(settleRunnable)) burstStartAt = now
        lastActivityAt = now
        main.removeCallbacks(settleRunnable)
        main.postDelayed(settleRunnable, min(SETTLE_QUIET_MS, max(0L, burstStartAt + SETTLE_MAX_MS - now)))
    }

    private fun onSettled() {
        // A planned scan sees the settled screen too. Taking its place here ended the touch scan's wait for a scroll.
        if (scanIsNear()) return
        // So did a scan that started after the last event.
        if (peekWhy == null && lastScanStartAt > lastActivityAt + SETTLE_QUIET_MS / 2) {
            Log.d(TAG, "settle: covered by a later scan")
            return
        }
        scheduleScan(captureWait(), settleReason)
    }

    /** The covers leave the keyboard free ([Keyboard]). */
    private fun noteKeyboard(all: List<AccessibilityWindowInfo>) {
        val at = all.filter { it.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD }.map { w -> ints(Rect().also { w.getBoundsInScreen(it) }) }
        val screen = ints(displayBounds())
        val now = Keyboard.area(at, screen, keyboardAt)
        val moved = !Keyboard.same(now, keyboardAt)
        if (moved) {
            logDebug { "keyboard: ${now.map { it.toList() }} windows=${at.map { it.toList() }}" }
            keyboardAt = now
            keyboardOpening.seen(now, screen, SystemClock.uptimeMillis())
        }
        freeKeyboard()
        if (moved) holdForKeyboard()
    }

    private fun freeKeyboard() {
        val now = SystemClock.uptimeMillis()
        main.removeCallbacks(placeKeyboard)
        overlay.keyboard = keyboardOpening.area(keyboardAt, ints(displayBounds()), now)
        val wait = keyboardOpening.wait(now)
        if (wait > 0) main.postDelayed(placeKeyboard, wait)
    }

    /** The soft keyboard is on screen: it is its own window in [getWindows] (needs the interactive-windows flag). */
    private fun keyboardShown(): Boolean = runCatching {
        windows.any { it.type == AccessibilityWindowInfo.TYPE_INPUT_METHOD }
    }.getOrDefault(false)

    /**
     * Watchdog: a scan that never finishes must not leave the screen covered. Past
     * [SCAN_STUCK_MS] the veil comes down and is not raised again until a scan completes.
     */
    private fun scanStuck(): Boolean =
        scanInFlight && SystemClock.uptimeMillis() - scanStartedAt > SCAN_STUCK_MS

    private fun shouldVeil(): Boolean = if (scanStuck()) false else when (prefs.veilMode) {
        VeilMode.OFF -> false
        VeilMode.ALWAYS -> true
        VeilMode.SMART ->
            SystemClock.uptimeMillis() - lastDetectionAt < RECENT_DETECTION_MS ||
                mediaDense || regionsDense || VIDEO_FEED_PKGS.any { currentPkg.startsWith(it) }
    }

    private fun scheduleScan(delayMs: Long, reason: String) {
        // A motion-triggered scan must not be downgraded to "content" by a later content event.
        if (reason != "content" || !main.hasCallbacks(scanRunnable)) scanReason = reason
        planScan(delayMs)
    }

    private fun planScan(delayMs: Long) {
        main.removeCallbacks(scanRunnable)
        main.postDelayed(scanRunnable, delayMs)
        scanDueAt = SystemClock.uptimeMillis() + delayMs
    }

    /** A scan starts in a moment. The next look at a protected screen is planned far ahead: it does not stand for a look at what changed meanwhile. */
    private fun scanIsNear() = main.hasCallbacks(scanRunnable) && scanDueAt - SystemClock.uptimeMillis() <= CAPTURE_GAP_MS

    /** Drops every scan and look that is planned. */
    private val stuckWatchdog = Runnable { if (scanStuck()) overlay.hideVeil() }

    private fun cancelScans() {
        for (r in arrayOf(scanRunnable, settleRunnable, watchRunnable, missedContent, stuckWatchdog, lateClear, scrollLook)) main.removeCallbacks(r)
    }

    /** No motion by the user behind this scan: the app's content changed, or the service looked by itself. */
    private fun quiet(reason: String) = reason == "content" || reason == WATCH

    /**
     * Plans the next look at a screen that may be playing a video. [changed]: this scan saw another picture than the last one.
     * A display capture has our own covers in it: it can watch the rest of the screen, never a covered video.
     */
    private fun scheduleWatch(reason: String, changed: Boolean) {
        main.removeCallbacks(watchRunnable)
        val display = usesDisplayCapture()
        if (!watchOn || excluded || (display && !canTrack() && overlay.currentRects.isNotEmpty())) return
        if (changed && !quiet(reason)) watch.restart()
        val playing = soundPlays()
        if (lastRegions.isNullOrEmpty() && !playing) return   // text only: nothing to watch
        val wait = watch.next(changed, covered = !display && overlay.currentRects.isNotEmpty(), playing) ?: return
        main.postDelayed(watchRunnable, wait)
    }

    private fun lookAgain() {
        if (!started || excluded || !overlay.isAttached) return
        if (scanInFlight || main.hasCallbacks(scanRunnable)) return   // that scan plans the next look when it ends
        if (onHomeScreen() || keyboardShown()) return
        Metrics.watchLooks++
        lastContentScanAt = SystemClock.uptimeMillis()   // a content event now would only repeat this look
        scanReason = WATCH
        startScan()
    }

    /** What the last scan left open: a scan asked for meanwhile, a second look, a doubtful cover, photos without a score, or a video to watch. */
    private fun afterScan(reason: String, changed: Boolean) {
        if (seenDp > 0 && canTrack()) planScrollLook()
        if (scanPending) { scanPending = false; scheduleScan(captureWait(), "pending") }
        else if (held?.gen == generation) scheduleScan(captureWait(), "second look")
        else if (doubtGen == generation && !main.hasCallbacks(scanRunnable)) scheduleScan(captureWait(), WATCH)
        else if (restGen == generation && !main.hasCallbacks(scanRunnable)) { restScans++; scheduleScan(captureWait(), REST) }
        else if (peekWhy != null && overlay.drawn().isNotEmpty()) {
            // A scan or a settle that is already planned takes the look; else plan one.
            if (!main.hasCallbacks(scanRunnable) && !main.hasCallbacks(settleRunnable))
                scheduleScan(maxOf(captureWait(), lastPeekAt + PEEK_GAP_MS - SystemClock.uptimeMillis(), ScrollTracker.IDLE_MS + 20), "refresh")
        }
        else scheduleWatch(reason, changed)
    }

    private fun startScan() {
        syncPrefs()
        if (FlavorHooks.scanPaused) return   // a report screen is open (collector)
        if (excluded || !overlay.isAttached || modesty == null) {
            if (!excluded && overlay.isAttached && modesty == null &&
                !modelsLoading && SystemClock.uptimeMillis() - lastModelLoadAttemptAt > 10_000L
            ) {
                Log.w(TAG, "models not loaded; retrying")
                loadModels()
            }
            Log.d(TAG, "scan skipped: excluded=$excluded attached=${overlay.isAttached} " +
                "modesty=${modesty != null}")
            overlay.hideVeil(); return
        }
        logDebug { "scan start: reason=$scanReason pkg=$currentPkg veil=${overlay.veilShown}" }
        if (scanInFlight) {
            scanPending = true
            if (scanStuck()) {
                Log.w(TAG, "scan stuck for ${SystemClock.uptimeMillis() - scanStartedAt}ms, veil down")
                Metrics.lastError = "scan stuck"
                overlay.hideVeil()
            }
            return
        }
        scanInFlight = true
        scanStartedAt = SystemClock.uptimeMillis()
        // Also fires when no further event arrives to notice a stuck scan.
        main.removeCallbacks(stuckWatchdog)
        main.postDelayed(stuckWatchdog, SCAN_STUCK_MS + 50)
        val gen = generation
        val reason = scanReason
        val trigger = if (quiet(reason)) reason else lastMotionKind
        val scanStart = SystemClock.uptimeMillis()
        val motionAt = if (reason == WATCH) scanStart else lastMotionAt   // no motion to measure the latency from
        lastScanStartAt = scanStart
        main.removeCallbacks(scrollLook)
        lookedY = scroll.path.offset(scanStart.toDouble())

        val all = windows
        noteKeyboard(all)
        val window = windowToScan(all)
        // First-enable HyperOS bug: `windows` is completely empty (not even SystemUI).
        // Re-apply flags, and keep scanning via rootInActiveWindow / event windowId or
        // display capture so the user does not have to toggle the service off and on.
        val noList = all.isEmpty()
        if (noList && scanStart - lastReapplyAt > 2000L) {
            lastReapplyAt = scanStart
            Log.w(TAG, "window list empty: re-applying service flags")
            reapplyServiceInfo()
        }
        val root = if (noList || currentPkg.isEmpty()) runCatching { rootInActiveWindow }.getOrNull() else null
        if (!noList) {
            if (currentPkg.isEmpty()) {
                root?.packageName?.toString()?.let { if (!isNoApp(it)) onAppChanged(it) }
                if (excluded) { scanInFlight = false; return }
            }
            if (currentPkg.isEmpty() || window == null) return nothingToScan()
        } else {
            val rootPkg = root?.packageName?.toString()
            val decision = EmptyWindowFallback.decide(
                currentPkg = currentPkg,
                rootPkg = rootPkg,
                rootWindowId = root?.windowId ?: NO_WINDOW_ID,
                lastAppWindowId = lastAppWindowId,
                keyguardLocked = isKeyguardLocked(),
                nowMs = scanStart,
                windowFallbackBlockedUntilMs = windowCaptureFallbackUntil,
                isNoApp = ::isNoApp,
                isHomeOrSystem = ::isHomeOrSystemPackage,
                isExcluded = ::isExcluded,
            )
            when (decision) {
                EmptyWindowFallback.Decision.NothingToScan -> {
                    if (rootPkg != null && rootPkg != currentPkg && !isNoApp(rootPkg) && isExcluded(rootPkg)) {
                        onAppChanged(rootPkg)
                        scanInFlight = false
                        return
                    }
                    return nothingToScan()
                }
                is EmptyWindowFallback.Decision.CaptureWindow -> {
                    if (decision.appPkg != currentPkg) {
                        onAppChanged(decision.appPkg)
                        if (excluded) { scanInFlight = false; return }
                    }
                    appHidden = false
                    if (usesDisplayCapture()) {
                        // A display capture shows whatever is in front: only when the active window says it is this app.
                        if (!decision.allowDisplayOnFailure) return nothingToScan()
                        startDisplayCapture(gen, reason, trigger, motionAt, scanStart)
                        return
                    }
                    val bounds = if (decision.useRootBounds && root != null) {
                        Rect().also { root.getBoundsInScreen(it) }.takeIf { !it.isEmpty } ?: displayBounds()
                    } else displayBounds()
                    captureWindow(decision.windowId) { bmp, err ->
                        if (bmp == null && err != "throttled" && err != "secure") {
                            windowCaptureFallbackUntil = SystemClock.uptimeMillis() + WINDOW_FALLBACK_RETRY_MS
                            if (decision.allowDisplayOnFailure) {
                                Log.w(TAG, "fallback window capture failed ($err): using display capture")
                                startDisplayCapture(gen, reason, trigger, motionAt, scanStart)
                            } else {
                                Log.w(TAG, "fallback window capture failed ($err) without active root match: skipping display fallback")
                                nothingToScan()
                            }
                        } else {
                            onCaptured(bmp, err, bounds, "window", overlay.veilShown, null, gen, reason, trigger, motionAt, scanStart, frameTime(), windowId = decision.windowId)
                        }
                    }
                    return
                }
                is EmptyWindowFallback.Decision.CaptureDisplay -> {
                    if (decision.appPkg != currentPkg) {
                        onAppChanged(decision.appPkg)
                        if (excluded) { scanInFlight = false; return }
                    }
                    appHidden = false
                    if (!usesDisplayCapture() && scanStart >= windowCaptureFallbackUntil) {
                        Log.w(TAG, "window list empty: falling back to display capture for verified active root")
                    }
                    windowCaptureFallbackUntil = scanStart + WINDOW_FALLBACK_RETRY_MS
                    startDisplayCapture(gen, reason, trigger, motionAt, scanStart)
                    return
                }
            }
        }
        appHidden = false

        if (!usesDisplayCapture()) {
            windowCaptureFallbackUntil = 0L
            // Window capture excludes our own overlays: the veil stays up, nothing is exposed.
            val bounds = Rect().also { window!!.getBoundsInScreen(it) }
            captureWindow(window.id) { bmp, err ->
                onCaptured(bmp, err, bounds, "window", overlay.veilShown, null, gen, reason, trigger, motionAt, scanStart, frameTime(), windowId = window.id)
            }
        } else {
            startDisplayCapture(gen, reason, trigger, motionAt, scanStart)
        }
    }

    /**
     * Only SystemUI / notification shade / lock screen is visible (no TYPE_APPLICATION window), or a window we never capture
     * ([windowToScan]): the covers go, and [onWindowsChanged] looks again. Never fall back to captureDisplay() here, which
     * scanned the clock & shade and drew covers over system UI (phone, 5 Dec 2026).
     */
    private fun nothingToScan() {
        scanInFlight = false
        held = null
        lastSig = null   // the covers are gone: the same picture of the app needs them again
        appHidden = true
        under = null
        overlay.clearRects()
        overlay.hideVeil(immediate = true)
    }

    private fun startDisplayCapture(gen: Int, reason: String, trigger: String, motionAt: Long, scanStart: Long) {
        // Display capture (API 30-33, DISPLAY_ONLY, or empty-windows fallback): would photograph
        // the veil, so it has to come down first (no fade).
        val veilWasUp = overlay.veilShown
        overlay.hideVeil(immediate = true)
        val exposedAt = SystemClock.uptimeMillis()
        val tracked = tracksInDisplay()
        if (!tracked || overlay.drawn().isEmpty()) peekWhy = null
        val peek = tracked && mayPeek(reason)
        if (peek) {
            Log.d(TAG, "covers off for one capture: $peekWhy")
            peekWhy = null
            lastPeekAt = exposedAt
            Metrics.peeks++
            overlay.setPeek(true)
            main.postDelayed({ overlay.setPeek(false) }, PEEK_MAX_MS)   // a capture that never answers must not uncover for long
        }
        main.postDelayed({
            if (!started || excluded || gen != generation || instance !== this) {
                overlay.setPeek(false)
                scanInFlight = false
                return@postDelayed
            }
            val before = if (tracked && !peek) overlay.drawn().map { it.first to ints(it.second) } else emptyList()
            captureDisplay { bmp, err ->
                overlay.setPeek(false)
                if (peek && err == "throttled") peekWhy = "refused"   // Android 11 allows one capture a second: later
                val at = frameTime()
                onCaptured(bmp, err, null, "display", false, if (veilWasUp) exposedAt else null,
                    gen, reason, trigger, motionAt, scanStart, at, if (tracked && !peek) ownInFrame(before, anchorAt(at), at) else null)
            }
        }, if (veilWasUp || peek) VEIL_DOWN_SETTLE_MS else 0)
    }

    /**
     * The moment that the frame which just arrived shows (uptimeMillis). A screenshot is of what was on the screen when it was asked for, not when it arrived 50-100 ms later:
     * taking the offset at arrival put the covers of a scan 40 px off while scrolling (phone logs, 26 Dec 2026).
     */
    private fun frameTime(): Double = (lastCaptureAt - frameLag).toDouble()
    private val frameLag = Exp.int("frame", FRAME_LAG_MS)

    /** The content's scroll offset at [time], as far as the events until now tell. */
    private fun anchorAt(time: Double): Float = scroll.path.offset(time, SystemClock.uptimeMillis().toDouble())

    /** Our covers in the frame that just arrived; [before]: where they were drawn when it was asked for. Null = none. */
    private fun ownInFrame(before: List<Pair<CoverRect, IntArray>>, anchorY: Float, frameAt: Double): OwnInFrame? {
        val now = overlay.drawn()
        if (now.isEmpty() && before.isEmpty()) return null
        val m = Overlay.dp(this, MASK_MARGIN_DP)
        val at = now.map { it.first to ints(it.second) }
        val masks = OwnCovers.unionMasks(before, at, m) { a, b ->
            a === b || (a.print != null && b.print != null && RevealedPhotos.sameScene(a.print, b.print))
        }
        val shifted = now.map { (c, _) ->
            val box = overlay.coverAt(c, anchorY, frameAt)
            c.copy(rect = Rect(box[0], box[1], box[2], box[3]))
        }
        return OwnInFrame(shifted, masks)
    }

    private fun isKeyguardLocked(): Boolean =
        getSystemService(KeyguardManager::class.java)?.isKeyguardLocked == true

    private fun onCaptured(
        bmp: Bitmap?, err: String?, windowBounds: Rect?, kind: String, veilAtCapture: Boolean,
        exposedAt: Long?, gen: Int, reason: String, trigger: String, motionAt: Long, scanStart: Long,
        frameAt: Double, own: OwnInFrame? = null, windowId: Int = NO_WINDOW_ID,
    ) {
        val capturedAt = SystemClock.uptimeMillis()
        val anchorY = anchorAt(frameAt)
        val anchorX = scroll.x.toInt()   // like anchorY: where a carousel stands in this frame, roughly
        if (bmp == null) {
            scanInFlight = false
            if (err == "throttled") {
                Metrics.throttled++
                DailyMetrics.onThrottled(this)
                planScan(THROTTLE_RETRY_MS)
            } else if (err == "secure") {
                held = null
                logDebug { "capture refused: protected screen ${secureKindKey()}" }
                onRefused(gen)
            } else {
                Log.w(TAG, "capture failed ($kind): $err")
                Metrics.lastError = err
                releaseHeld("capture failed")   // no second look: the first one decides
                doubtGen = -1
                // No other event may come (and `play` has no watch): try again, but not for ever.
                if (captureFailures < ScanPlan.MAX_CAPTURE_RETRIES && !main.hasCallbacks(scanRunnable)) {
                    captureFailures++
                    scheduleScan(max(captureWait(), THROTTLE_RETRY_MS), reason)
                } else scheduleWatch(reason, changed = false)   // a video goes on; bounded, since a failure counts as a still look
                overlay.hideVeil()
            }
            return
        }
        captureFailures = 0
        // A window capture worked: the screen is not protected (any more).
        if (kind == "window") {
            // One lucky capture is not enough: while the avatar popup turns into the photo viewer, a
            // capture of the chat list behind it worked and the answer was forgotten (phone, 15 Dec
            // 2026). Leave the protected kind only on another kind of screen or two good captures.
            when (secureState.onWindowCaptureSucceeded(secureKindKey(), secureGate.key, secureGate.isShown)) {
                SecureScreenState.ClearStep.CLEARED -> secureGate.hide()
                SecureScreenState.ClearStep.RESCAN_TO_CONFIRM ->
                    if (!main.hasCallbacks(scanRunnable)) scheduleScan(captureWait(), "window")
                SecureScreenState.ClearStep.NONE -> Unit
            }
        } else if (secureGate.isShown) {
            // A display capture shows our own question window: nothing to classify, and it is not
            // a sign the screen changed (window events end the question on this path).
            bmp.recycle()
            scanInFlight = false
            return
        } else if (mayShowSecureScreens(currentPkg) && isBlackFrame(bmp, contentRect(displayBounds()))) {
            // API 30-33: a protected screen captures as pure black, with no error (spec 4.3.6).
            logDebug { "black display frame: protected screen ${secureKindKey()}" }
            bmp.recycle()
            scanInFlight = false
            onRefused(gen)
            return
        }
        if (kind != "window") secureState.onDisplayCaptureSucceeded()
        val display = displayBounds()
        val content = contentRect(display)
        // Snapshot app identity on the main thread so a mid-scan app switch never pollutes PhotoMemory or FrameSig.
        val scanPkg = currentPkg
        val scanWindowCls = currentWindowCls
        // This capture is the second look at the covers the last scan held back.
        val second = held?.takeIf { it.gen == gen }
        // ... or at covers the last look found clean but kept.
        val confirm = doubtGen == gen
        val coveredNow = overlay.currentRects.isNotEmpty() && own == null   // under a cover in the frame nothing can be found clean
        val tracked = kind == "display" && tracksInDisplay()
        // The list of windows may be late: no event told of this window before its picture.
        if (kind == "window" && windowId != coversWindow && gen == generation) noteUnder(windowId)
        val behind = under?.takeIf { kind == "window" && it.window != windowId }?.covers.orEmpty()
        onWorker(bmp, reason) {
            val t0 = SystemClock.uptimeMillis()
            // Same pixels as the last applied scan, nothing cleared or moved since (same generation, same scroll):
            // its covers are still right, so skip regions, cell map and classifier (most touch / settle / content
            // scans on a static screen).
            val sig = frameSig(bmp, content, windowBounds, gen, anchorY, scanPkg)
            val prev = lastSig
            val sameLayout = sig != null && prev != null && !veilAtCapture && prev.pkg == sig.pkg && prev.gen == sig.gen &&
                prev.anchorY == sig.anchorY && prev.w == sig.w && prev.h == sig.h
            // Our own covers in the frame are not a change of the app's screen.
            val ownMask = if (sig == null || prev == null || own == null) null else ContentChange.masked(SIG_W, SIG_H, sig.area, own.masks)
            val curPx = if (sig == null || prev == null || ownMask == null) sig?.px ?: IntArray(0)
                else ContentChange.ignoring(prev.px, sig.px, ownMask)
            if (sameLayout && sig != null && prev != null && !confirm &&
                // Tiny tints (YouTube ambient mode) are not changes; for a second look they are (the end of a fade-in).
                ContentChange.changedCount(prev.px, curPx, if (second != null) SECOND_LOOK_TOL else ContentChange.TOLERANCE) == 0
            ) {
                bmp.recycle()
                main.post {
                    scanInFlight = false
                    Metrics.unchanged++
                    if (reason == "content") contentGapMs = ScanPlan.longerGap(contentGapMs)
                    if (second != null && held === second) releaseHeld("same screen")   // the first look was of the settled screen
                    coverTimer.latency(motionAt, SystemClock.uptimeMillis(), quiet(reason), newCover = false, waits = false)
                    overlay.confirm()
                    Log.d(TAG, "scan: screen unchanged ($reason), ${SystemClock.uptimeMillis() - t0}ms")
                    afterScan(reason, changed = false)
                }
                return@onWorker
            }
            // The service's own look: the same scene of a video, classified a moment ago, does not need the model again.
            if (reason == WATCH && sameLayout && sig != null && prev != null && second == null && !confirm) {
                val share = ContentChange.changedShare(prev.px, curPx, SIG_W, SIG_H, sig.area,
                    lastRegions.orEmpty().map { intArrayOf(it.left, it.top, it.right, it.bottom) }, masked = ownMask)
                if (!VideoWatch.worthModel(share, t0 - lastModelAt, coveredNow)) {
                    bmp.recycle()
                    main.post {
                        scanInFlight = false
                        Metrics.watchSkipped++
                        Log.d(TAG, "watch: same scene, %.2f changed, no model".format(java.util.Locale.US, share))
                        afterScan(reason, changed = true)
                    }
                    return@onWorker
                }
            }
            // Only pixels inside the last scan's regions changed (a playing video, an animated photo): the layout
            // is the same, so reuse those regions (no cell map / finder) and let the score cache skip the photos
            // that did not change. The next content scan then waits CONTENT_VIDEO_GAP_MS (battery, 18 Dec 2026).
            val prevRegions = lastRegions
            val confined = sameLayout && sig != null && prev != null && prevRegions != null &&
                ContentChange.confinedToRegions(prev.px, curPx, SIG_W, SIG_H, sig.area,
                    prevRegions.map { intArrayOf(it.left, it.top, it.right, it.bottom) },
                    Overlay.dp(this, CONTENT_REGION_MARGIN_DP))
            val regionOnly = quiet(reason) && second == null && confined
            // Display capture: the screen around our covers became another one (a tab, a page that loaded), without a scroll.
            val replaced = own != null && sameLayout && sig != null && prev != null && !confined &&
                ContentChange.changedShare(prev.px, curPx, SIG_W, SIG_H, sig.area, emptyList(), masked = ownMask) >= SCREEN_REPLACED
            val dense = mediaDense
            // Only the SMART veil reads it; skip the tree IPC otherwise (scans now run while scrolling).
            if (prefs.veilMode == VeilMode.SMART) refreshMediaDense(display)
            // Window bitmaps are in window coordinates; shift the content area into them.
            val off = windowBounds ?: Rect(0, 0, 0, 0)
            val local = Rect(content).apply {
                offset(-off.left, -off.top)
                if (!intersect(0, 0, bmp.width, bmp.height)) setEmpty()
            }
            val seen: List<Rect>
            val tiles: List<Rect>
            var scanCellMask: BooleanArray? = null
            var scanFinder = ""
            if (regionOnly && prevRegions != null) {
                seen = prevRegions.map { Rect(it) }
                tiles = emptyList()
                Log.d(TAG, "regions: ${seen.size} reused, only their pixels changed ($reason)")
            } else if (prefs.tiling == TilingMode.REGIONS) {
                // WhatsApp exposes clean ImageView nodes in its accessibility tree; using them
                // avoids false regions on the chat doodle wallpaper and gives exact photo bounds.
                // Falls back to PhotoRegions if the tree walk misses its budget or fails.
                val treeRegions = if (isWhatsAppPackage(scanPkg))
                    whatsAppImageRegions(content, off, bmp.width, bmp.height) else null
                val tf = SystemClock.elapsedRealtimeNanos()
                val finder = prefs.regionFinder
                val cm = cellMap
                val opened = treeRegions?.firstOrNull { Screenshot.isOpened(ints(it), ints(local)) }
                val cellMask = if ((treeRegions != null && opened == null) || finder == RegionFinder.RULES || cm == null || local.isEmpty) null
                    else runCatching { cm.mask(bmp, local) }.onFailure { Log.e(TAG, "cellmap", it) }.getOrNull()
                val parts = if (opened == null || cellMask == null) null
                    else Screenshot.parts(ints(opened), PhotoRegions.find(bmp, local, cellMask, false).map { ints(it) }, Overlay.dp(this, AVATAR_MAX_DP))
                if (parts != null) Log.d(TAG, "opened picture is a screenshot: ${parts.size} photos in it")
                val byMap = treeRegions == null || parts != null
                if (FlavorHooks.wantsDump) scanCellMask = if (byMap) cellMask else null
                scanFinder = if (cellMask == null || !byMap) "rules" else finder.name.lowercase()
                seen = when {
                    parts != null -> treeRegions!!.filter { it !== opened && !Rect.intersects(it, opened!!) } + parts.map { Rect(it[0], it[1], it[2], it[3]) }
                    else -> treeRegions ?: PhotoRegions.find(bmp, local, cellMask, finder == RegionFinder.UNION)
                }
                Log.d(TAG, "regions: ${seen.size} in %.1f ms (finder=$scanFinder, cellmap %.1f ms, tree=${treeRegions != null}, cs=${bmp.colorSpace?.name}, cfg=${bmp.config})"
                    .format(java.util.Locale.US, (SystemClock.elapsedRealtimeNanos() - tf) / 1e6, if (cellMask != null) cm!!.lastMs else 0.0))
                tiles = when {
                    seen.isNotEmpty() -> emptyList()      // the regions themselves are classified
                    own != null -> emptyList()            // tiles would be full of our own covers
                    // A full-screen video frame can be too dark/flat to count as a "photo";
                    // in video feeds fall back to the coarse full-screen tiles.
                    VIDEO_FEED_PKGS.any { scanPkg.startsWith(it) } -> tilesFor(local)
                    else -> emptyList()                  // text / UI only: no inference at all
                }
            } else {
                seen = emptyList()
                tiles = tilesFor(local)
            }
            // Photos under our own covers are not in this frame: they keep their covers, the rest is classified.
            val plan = if (own == null) null else OwnCovers.plan(seen.map { ints(it) },
                own.covers.map { OwnCovers.Own(ints(it.rect), it.openTop, it.openBottom) }, own.masks, Overlay.dp(this, AVATAR_MAX_DP))
            val regions = plan?.classify?.map { Rect(it[0], it[1], it[2], it[3]) } ?: seen
            val carried = own?.covers.orEmpty().mapIndexedNotNull { i, c ->
                val r = plan?.grown?.get(i)?.let { Rect(it[0], it[1], it[2], it[3]) } ?: Rect(c.rect)
                val edge = Overlay.dp(this, OPEN_EDGE_DP)
                if (!Rect.intersects(r, local)) null   // scrolled away; page memory covers it again if it comes back
                else if (r == c.rect) c
                else c.copy(rect = r, openTop = c.openTop && r.top <= local.top + edge, openBottom = c.openBottom && r.bottom >= local.bottom - edge)
            }
            if (own != null) Log.d(TAG, "own covers in the frame: ${own.covers.size}, carried ${carried.size}, grown ${plan?.grown?.size}, " +
                "regions ${seen.size} -> ${regions.size}, drift=${plan?.drift} replaced=$replaced")
            val t1 = SystemClock.uptimeMillis()
            if (prefs.tiling == TilingMode.REGIONS) {
                val area = regions.sumOf { it.width().toLong() * it.height() }
                regionsDense = regions.size >= 2 || area * 4 > local.width().toLong() * local.height()
            }
            // Short-video player (Shorts, Reels, TikTok). Since 10 Dec 2026 (user) its regions are
            // classified and covered like any other screen: the same rect for the classifier and
            // the cover, no longer the whole content area (that also hid the app's buttons and
            // caption). Still used for auto-skip and to keep page memory out of video frames.
            val fullScreenVideo = !local.isEmpty && isShortVideoScreen(seen, local)
            shortVideo = fullScreenVideo
            val classifyAreas = regions.ifEmpty { tiles }
            // Debug dump lives exclusively in src/spike (no-op in play).
            val dump = if (FlavorHooks.wantsDump) FlavorHooks.beginDump(this, bmp) else null
            // Exposure classifier on every photo region, largest first. Past [MAX_CLASSIFY] regions
            // or [CLASSIFY_BUDGET_MS], the rest are left uncovered (user, 16 Dec 2026: never cover
            // content blindly without a classification score) until the next scan, which follows at once.
            val level = prefs.modestyLevel
            // A model without a nudity output (v1) cannot do level 1 on its own: level 1 then
            // falls back to the "revealing" output (recall first: also covers swimwear).
            val nudeByReveal = modesty?.hasNude == false
            val mod = modesty
            val th = mod?.thresholds(prefs.sensitivity) ?: ModestyThresholds()
            // The rule is ModestyThresholds.coverKind (three levels, women and nudity only; user, 23 Dec 2026). What it
            // answers is also what the user is told the model saw (cover caption, skip notice).
            // Small regions (long side <= SMALL_STRONG_DP, e.g. WhatsApp chat-list avatars just above the avatar skip)
            // need a stricter strong score (user, 19 Dec 2026): little detail makes the student over-score dressed women
            // (half the field FP reports). The sidecar holds that score (t_strong_small); STRICT has none.
            val smallLim = Overlay.dp(this, SMALL_STRONG_DP)
            fun why(s: Modesty.Scores, r: Rect): Pair<Int, Float>? {
                val hit = th.coverKind(level, s, small = maxOf(r.width(), r.height()) <= smallLim)
                    ?: if (nudeByReveal && s.reveal >= th.reveal) CoverKind.REVEAL to s.reveal else return null
                return when (hit.first) {
                    CoverKind.NUDE -> R.string.why_nude
                    CoverKind.REVEAL -> R.string.why_reveal
                    CoverKind.CASUAL -> R.string.why_casual
                } to hit.second
            }
            val modScores = ArrayList<Pair<Rect, Modesty.Scores>>()
            // Strips at the side edge (the next photo of a carousel), by identity: covered only for nudity until more of them shows.
            val strips = ArrayList<Rect>()
            // For the developer build's scan log, by identity: where a stored score came from, and the two answers behind a mean.
            val sources = if (FlavorHooks.wantsCovers) java.util.IdentityHashMap<Rect, String>() else null
            val views = if (FlavorHooks.wantsCovers) java.util.IdentityHashMap<Rect, Pair<Modesty.Scores, Modesty.Scores>>() else null
            fun covers(s: Modesty.Scores, r: Rect): Pair<Int, Float>? =
                why(s, r)?.takeIf { strips.none { it === r } || (level >= 1 && th.nudeHit(level, s)) }
            val unclassified = ArrayList<Rect>()
            var skippedSmall = 0
            var newlyCovered = 0   // classified fresh in this scan and covered: the home screen's "covered today"
            var newRegions = 0     // regions no cache or page memory knew: 0 = the scan found nothing new
            // Finer split of the "inferMs" bucket (18 Dec 2026, scroll-cost measurement): logged as "scan breakdown".
            fun coverOf(r: Rect, s: Modesty.Scores): CoverRect? {
                val (whyRes, score) = covers(s, r) ?: return null
                return CoverRect(Rect(r).apply { offset(off.left, off.top) },
                    "modesty w%.2f c%.2f r%.2f m%.2f n%.2f s%.2f".format(java.util.Locale.US, s.woman, s.casual, s.reveal, s.manPartial, s.nude, s.strong),
                    why = getString(whyRes), score = score, sure = s.nude >= th.nudeSure,
                    clear = nudeByReveal || th.isClear(level, s, small = maxOf(r.width(), r.height()) <= smallLim),
                    print = photoPrinter.print(bmp, r), judged = s,
                    openTop = r.top <= local.top + Overlay.dp(this, OPEN_EDGE_DP), openBottom = r.bottom >= local.bottom - Overlay.dp(this, OPEN_EDGE_DP))
            }
            fun inFrame(r: IntArray) = intArrayOf(r[0] - off.left, r[1] - off.top, r[2] - off.left, r[3] - off.top)
            // What is judged already is covered now, before the rest of the scan (user, 1 Jan 2027: the large photos first). The end of the scan puts all covers in place as always.
            // Only where the picture shows the app without our covers, and never a cover that waits for a second look.
            val early = ArrayList<Pair<IntArray, Long>>()     // main thread: what was covered so, and when
            val mayBeEarly = firstOn && kind == "window" && own == null && second == null && behind.isEmpty() && !veilAtCapture && !fullScreenVideo
            val sent = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Rect, Boolean>())
            fun coverEarly() {
                if (!mayBeEarly) return
                val now = modScores.filter { (r, _) -> sent.add(r) }.mapNotNull { (r, s) -> coverOf(r, s) }.filter { it.clear || !CoverHold.mayHold(reason, false, false) }
                if (now.isEmpty()) return
                val dressed = runCatching {
                    val f = CoverLook.Frame(PhotoRegions.readPixels(bmp), bmp.width, bmp.height)
                    val page = CoverLook.page(f, ints(local), regions.map { ints(it) })
                    now.map { it.copy(skin = CoverSkin(CoverLook.of(f, inFrame(ints(it.rect)), page, it.openTop, it.openBottom))) }
                }.getOrDefault(now)
                main.post {
                    if (gen != generation) return@post
                    val at = SystemClock.uptimeMillis()
                    val new = overlay.add(dressed, anchorAt(frameAt), scroll.path.wobble(frameAt, at.toDouble()), frameAt)
                    for (c in new) early += ints(c.rect) to at
                    if (new.isNotEmpty()) Log.d(TAG, "early covers: ${new.size}, ${at - motionAt}ms after the motion, ${at - scanStart}ms after the scan began")
                }
            }
            var readPxNs = 0L; var memNs = 0L; var memVisNs = 0L; var classifyMsAll = 0L
            if (mod != null) {
                val classifyStart = SystemClock.uptimeMillis()
                fun budgetLeft() = SystemClock.uptimeMillis() - classifyStart <= CLASSIFY_BUDGET_MS
                // Pass 1: every region whole, largest first. A cache hit (same photo after a short
                // scroll) costs no inference and does not count against MAX_CLASSIFY.
                val fresh = ArrayList<Pair<Rect, ByteArray>>()   // classified now: cached below
                var invoked = 0
                var looks = 0
                var thumbNs = 0L
                mod.resetTimes()
                val todo = ArrayList<Pair<Rect, ByteArray>>()
                // Page memory (PhotoMemory): a region inside a photo already classified at this page position, with
                // the same pixels, reuses its scores (slices of a photo leaving the screen are never classified alone).
                val rule = level to prefs.sensitivity
                if (rule != scoredFor) {
                    scoreCache.clear(); photoMemory.clear()
                    if (scoredFor != null) overlay.opened.clear()   // another level: what was opened under the old one is asked again
                    scoredFor = rule
                }
                val epoch = memoryEpoch
                // A second look must not reuse the scores of the first (its pixel match lets the end of a fade-in pass).
                if (epoch != memoryEpochSeen || !canTrack() || second != null) { photoMemory.clear(); memoryEpochSeen = epoch }
                val tRaw = System.nanoTime()
                val raw = PhotoRegions.readPixels(bmp)
                readPxNs = System.nanoTime() - tRaw
                val pageDy = off.top + anchorY.toInt()
                fun pageRect(r: Rect) = Rect(r).apply { offset(off.left, pageDy) }
                // A remembered photo is covered by its remembered box (clipped to the screen), not by this scan's
                // region: the cover stays on the photo while it scrolls even when the finder cuts or merges it.
                fun onScreen(page: Rect) = Rect(page).apply { offset(-off.left, -pageDy); if (!intersect(local)) setEmpty() }
                val usedPages = HashSet<Rect>()
                var memoryHits = 0
                var grownHits = 0
                // Photos classified whole that are on screen now, also where a carousel or a late scroll event moved them. Not in a full-screen video
                // (frames look alike), nor where our own covers are in the frame.
                val tPlace = System.nanoTime()
                val placed = if (fullScreenVideo || own != null) emptyList()
                    else photoMemory.placed(scanPkg, bmp, raw, local, -off.left, -pageDy, anchorX)
                val placedBoxes = placed.map { ints(it.box) }
                val placedUsed = HashSet<Int>()
                var explainedHits = 0
                memNs += System.nanoTime() - tPlace
                fun usePlaced(k: Int) { if (placedUsed.add(k)) { usedPages += placed[k].page; modScores += placed[k].box to placed[k].scores; sources?.put(placed[k].box, "placed") } }
                fun noteStrip(r: Rect) { if (PhotoPlace.isSideStrip(ints(r), ints(local))) strips += r }
                for (r in classifyAreas.sortedByDescending { it.width() * it.height() }) {
                    if (isAvatarSized(r)) { skippedSmall++; continue }
                    val tMem = System.nanoTime()
                    val remembered = photoMemory.get(scanPkg, bmp, raw, r, pageRect(r), pageRect(local))
                    memNs += System.nanoTime() - tMem
                    if (remembered != null) {
                        memoryHits++
                        if (usedPages.add(remembered.page)) onScreen(remembered.page).takeIf { !it.isEmpty }
                            ?.let { modScores += it to remembered.scores; sources?.put(it, "memory"); if (remembered.strip) strips += it }
                        continue
                    }
                    // Whole photos known from before fill this region: the finder glued or cut them another way. They answer for it.
                    // One photo alone that was judged with less of it in sight does not: the whole of it is judged now.
                    val explain = PhotoPlace.explained(ints(r), placedBoxes).let { e ->
                        val one = e.singleOrNull()?.let { placed[it] }
                        if (one != null && !one.moved && PhotoPlace.showsMore(ints(one.box), one.atOneSide, ints(r), ints(local))) emptyList() else e
                    }
                    if (explain.isNotEmpty()) { explainedHits++; explain.forEach { usePlaced(it) }; continue }
                    val tGrow = System.nanoTime()
                    val grown = photoMemory.getGrown(scanPkg, bmp, raw, r, pageRect(r), pageRect(local))
                    memNs += System.nanoTime() - tGrow
                    if (grown != null) {
                        // The same photo, a little more of it showing: keep its scores, remember the larger box.
                        grownHits++
                        if (memoryEpoch == epoch) photoMemory.put(scanPkg, bmp, raw, r, pageRect(r), pageRect(local), anchorX, grown.scores, grown.baseArea)
                        usedPages += pageRect(r)
                        modScores += r to grown.scores; sources?.put(r, "grown")
                        continue
                    }
                    usedPages += pageRect(r)
                    noteStrip(r)
                    val tt = System.nanoTime()
                    val thumb = scoreCache.thumb(bmp, r)
                    thumbNs += System.nanoTime() - tt
                    // A verification scan (second != null) must re-run the model instead of reusing the first look's cached thumbnail score.
                    val cached = if (second != null) null else scoreCache.get(r, thumb)
                    if (cached != null && memoryEpoch == epoch) photoMemory.put(scanPkg, bmp, raw, r, pageRect(r), pageRect(local), anchorX, cached)
                    when {
                        cached != null -> { modScores += r to cached; sources?.put(r, "cache") }
                        todo.size >= MAX_CLASSIFY -> unclassified += r
                        else -> todo += r to thumb
                    }
                }
                newRegions = todo.size + unclassified.size
                // Regions whose second inset view was skipped because the time budget expired: do not cache permanently.
                val incompleteSecondView = java.util.Collections.newSetFromMap(java.util.IdentityHashMap<Rect, Boolean>())
                // Then the misses, largest first, a GPU batch at a time (4 images ~88 ms vs 4 x 32, Large):
                // the budget is checked before each call, so it can be overrun by at most one call.
                coverEarly()
                // A photo twice as large as any other goes first, alone: a batch of 4 takes almost three times as long as one. Equal ones (a grid) go together.
                val one = mayBeEarly && todo.size >= 3 && todo[0].first.let { it.width() * it.height() } >= 2 * todo[1].first.let { it.width() * it.height() }
                var i = 0
                while (i < todo.size) {
                    if (!budgetLeft()) { todo.subList(i, todo.size).forEach { unclassified += it.first }; break }
                    val part = todo.subList(i, i + if (one && i == 0) 1 else mod.chunk(todo.size - i))
                    val scores = mod.classify(bmp, part.map { it.first }).toMutableList()
                    // Too close to call: one more view of the same photo, a bit nearer, and the mean of the two decides.
                    val open = part.indices.filter { k -> part[k].first.let { r -> th.isOpen(level, scores[k], small = maxOf(r.width(), r.height()) <= smallLim) } }
                    var j = 0
                    while (j < open.size && budgetLeft()) {
                        val again = open.subList(j, j + mod.chunk(open.size - j))
                        val nearer = again.map { k -> Rect(part[k].first).apply { inset((width() * th.lookInset).toInt(), (height() * th.lookInset).toInt()) } }
                        mod.classify(bmp, nearer).forEachIndexed { n, s ->
                            views?.put(part[again[n]].first, scores[again[n]] to s)
                            scores[again[n]] = scores[again[n]].mean(s)
                        }
                        looks += again.size; j += again.size
                    }
                    if (j < open.size) {
                        for (k in open.subList(j, open.size)) incompleteSecondView.add(part[k].first)
                    }
                    for ((k, rt) in part.withIndex()) {
                        modScores += rt.first to scores[k]; fresh += rt
                        val rr = rt.first
                        logDebug { "classified: ${rr.width()}x${rr.height()} at ${rr.left},${rr.top} cut=" +
                            (if (rr.top <= local.top + 2) "T" else "") + (if (rr.bottom >= local.bottom - 2) "B" else "") +
                            " ahash=%016x".format(scoreCache.ahash(rt.second)) + " woman=%.2f".format(java.util.Locale.US, scores[k].woman) }
                    }
                    invoked += part.size; i += part.size
                    coverEarly()
                }
                // No corner sub-tiles (removed 6 Dec 2026): on app-like regions they raised false covers
                // (student v6z: non-nude over the nude threshold 3% -> 11%) with no recall gain (ml/RESULTS.md).
                if (memoryEpoch == epoch) {
                    for ((r, thumb) in fresh) {
                        if (r in incompleteSecondView) continue
                        val sc = modScores.first { it.first === r }.second
                        scoreCache.put(r, thumb, sc)
                        photoMemory.put(scanPkg, bmp, raw, r, pageRect(r), pageRect(local), anchorX, sc)
                    }
                }
                newlyCovered = fresh.count { (r, _) ->
                    covers(modScores.first { it.first === r }.second, r) != null &&
                        second?.waiting?.any { CoverHold.samePhoto(ints(it), intArrayOf(r.left + off.left, r.top + off.top, r.right + off.left, r.bottom + off.top)) } != true
                }
                // Remembered photos still on screen (same pixels) that this scan's finder missed or cut differently.
                var kept = 0
                val tVis = System.nanoTime()
                val visibleHits = if (fullScreenVideo) emptyList() else photoMemory.visible(scanPkg, bmp, raw, pageRect(local), -off.left, -pageDy, usedPages) { sc -> covers(sc, local) != null }
                memVisNs = System.nanoTime() - tVis
                for (h in visibleHits) {
                    val sr = onScreen(h.page)
                    // Inside a region that was judged: that score stands, unless this photo was judged whole and the region is wider
                    // (a neighbour glued to it) and stays uncovered.
                    if (sr.isEmpty || modScores.any { Rect.intersects(it.first, sr) && it.first.contains(sr) &&
                            !(h.whole && it.first.width() > sr.width() * PhotoMemory.WIDER && covers(it.second, it.first) == null) }) continue
                    if (own != null && OwnCovers.share(ints(sr), own.masks) > OwnCovers.TOUCHED) continue
                    modScores += sr to h.scores; kept++; sources?.put(sr, "kept")
                    if (h.strip) strips += sr
                }
                // The same for photos found away from their place: the finder missed them, or saw them inside a wider region.
                for ((k, p) in placed.withIndex()) {
                    if (!p.moved || k in placedUsed || covers(p.scores, p.box) == null) continue
                    if (modScores.any { covers(it.second, it.first) != null && it.first.contains(p.box) || CoverHold.samePhoto(ints(it.first), ints(p.box)) &&
                            it.first.width() <= p.box.width() * PhotoMemory.WIDER }) continue
                    usePlaced(k); kept++
                }
                classifyMsAll = SystemClock.uptimeMillis() - classifyStart
                if (explainedHits > 0 || strips.isNotEmpty()) Log.d(TAG, "page memory: $explainedHits regions explained by " +
                    "${placedUsed.size} whole photos (${placedUsed.count { placed[it].moved }} away from their place), ${strips.size} side strips")
                if (memoryHits > 0 || grownHits > 0 || skippedSmall > 0 || kept > 0)
                    Log.d(TAG, "page memory: $memoryHits regions reused, $grownHits grown, $kept kept from memory, $skippedSmall avatar-sized skipped")
                Log.d(TAG, "classify: $invoked invoked, $looks looked at twice, cache ${scoreCache.hits}/${scoreCache.hits + scoreCache.misses} hits, " +
                    "${SystemClock.uptimeMillis() - classifyStart}ms (thumb %.1f, draw %.1f, pixels %.1f, fill %.1f, run %.1f ms)".format(
                        java.util.Locale.US, thumbNs / 1e6, mod.stageNs[0] / 1e6, mod.stageNs[1] / 1e6, mod.stageNs[2] / 1e6, mod.stageNs[3] / 1e6))
                if (unclassified.isNotEmpty()) Log.d(TAG, "unclassified: ${unclassified.size} of " +
                    "${unclassified.size + modScores.size} regions skipped without a score")
            }
            val modCovers = modScores.mapNotNull { (r, s) -> coverOf(r, s) }
            if (modScores.isNotEmpty()) logDebug { "modesty: " + modScores.joinToString { (r, s) ->
                "[${r.left},${r.top} ${r.width()}x${r.height()}] w%.2f c%.2f r%.2f m%.2f n%.2f s%.2f".format(
                    java.util.Locale.US, s.woman, s.casual, s.reveal, s.manPartial, s.nude, s.strong) } + " (${mod?.lastInvokeMs}ms)" }
            Stats.markActive(this)
            Stats.addCovered(this, newlyCovered)
            DailyMetrics.markActive(this)
            DailyMetrics.onCovers(this, scanPkg, newlyCovered, 0)
            val t2 = SystemClock.uptimeMillis()
            val screenRegions = regions.map { Rect(it).apply { offset(off.left, off.top) } }
            val plainRects = modCovers
            // How each cover looks, from this same frame ([CoverLook]). Whatever goes wrong here, the photo is covered.
            val tLook = System.nanoTime()
            var bars: ScreenBars.Seen? = null
            val rects = if (plainRects.isEmpty()) plainRects else runCatching {
                val f = CoverLook.Frame(PhotoRegions.readPixels(bmp), bmp.width, bmp.height)
                val photos = regions.map { ints(it) }
                // Not in a display capture: there the status bar's own icons are in the frame, and our covers.
                if (kind == "window") bars = ScreenBars.look(f, local.top..local.bottom, off.top, photos)
                val page = CoverLook.page(f, ints(local), photos + plainRects.map { inFrame(ints(it.rect)) } + own?.masks.orEmpty().map { inFrame(it) })
                plainRects.map { it.copy(skin = CoverSkin(CoverLook.of(f, inFrame(ints(it.rect)), page, it.openTop, it.openBottom))) }
            }.onFailure { Log.e(TAG, "cover look", it) }.getOrDefault(plainRects)
            val lookMs = (System.nanoTime() - tLook) / 1e6
            // The curtain is only ever shown through shouldVeil(), which is false with the veil off (the default).
            val frame = if (prefs.blurCovers && prefs.veilMode != VeilMode.OFF)
                Blur.of(bmp, local, getColor(R.color.curtain), Blur.SCREEN_CELLS) else null
            val frameRect = Rect(local).apply { offset(off.left, off.top) }
            // inferTotal = t2 - t1 = readPx + memory lookups + thumbs + classify stages + memory.visible + the rest (covers, rules).
            Log.d(TAG, "scan breakdown: find=${t1 - t0} inferTotal=${t2 - t1} classifyBlock=$classifyMsAll " +
                "readPx=%.1f memGet=%.1f memVisible=%.1f look=%.1f covers=${rects.size} new=$newRegions".format(
                    java.util.Locale.US, readPxNs / 1e6, memNs / 1e6, memVisNs / 1e6, lookMs))
            if (FlavorHooks.wantsFrames) runCatching {
                // Collector: the frame as the user saw it, for an error report. Boxes in bitmap coordinates.
                val coverBoxes = plainRects.map { Rect(it.rect).apply { offset(-off.left, -off.top) } }
                fun covered(r: Rect) = coverBoxes.any { it.contains(r.centerX(), r.centerY()) }
                val known = modScores.map { (r, s) -> FrameRegion(Rect(r), s, covered(r), cause = covers(s, r) != null) } +
                    unclassified.map { FrameRegion(Rect(it), null, false) }
                val rest = regions.filter { r -> known.none { Rect.intersects(it.rect, r) } }
                    .map { FrameRegion(Rect(it), null, covered(it)) }
                // Suspected nudity in a developer report: never a looser gate than the balanced one, whatever the sensitivity.
                FlavorHooks.onFrame(this, bmp, Rect(off), scanPkg, known + rest, level,
                    min(th.nudeL2, mod?.thresholds(Sensitivity.BALANCED)?.nudeL2 ?: th.nudeL2))
            }.onFailure { Log.e(TAG, "report frame", it) }
            val coverScan = if (!FlavorHooks.wantsCovers) null else CoverScan(
                scanPkg, scanWindowCls, reason, trigger, level, prefs.sensitivity.name, th,
                min(th.nudeL2, mod?.thresholds(Sensitivity.BALANCED)?.nudeL2 ?: th.nudeL2),
                modScores.map { (r, s) -> Rect(r).apply { offset(off.left, off.top) } to s }, plainRects.map { it.rect },
                frameRect, anchorY, motionToFrameMs = capturedAt - motionAt, captureMs = capturedAt - scanStart,
                notes = modScores.map { (r, _) -> RegionNote(sources?.get(r) ?: "new", strips.any { it === r }, maxOf(r.width(), r.height()) <= smallLim, views?.get(r)) },
                unclassified = unclassified.map { Rect(it).apply { offset(off.left, off.top) } }, skippedSmall = skippedSmall,
                secondLook = second != null, findMs = t1 - t0, inferMs = t2 - t1)
            val coverPixels = coverScan?.let { FlavorHooks.coverPixels(this, bmp, off, it) }
            // What this window leaves in sight of the screen behind it stays covered. The picture of a window with a shadow has a margin for it that its bounds do not have.
            val parts = if (behind.isEmpty()) null else Behind.around(behind.map { ints(it.rect) }, Behind.Picture(PhotoRegions.readPixels(bmp), bmp.width, bmp.height,
                off.left - max(0, bmp.width - off.width()) / 2, off.top - max(0, bmp.height - off.height()) / 2), ints(display))
            val around = parts.orEmpty().flatMapIndexed { i, p -> strips(behind[i], p) }
            if (behind.isNotEmpty()) Log.d(TAG, "behind this window: " + if (parts == null) "nothing is seen" else "${around.size} parts of ${behind.size} covers stay")
            // Covered photos nobody asked about yet: their faces are looked at once the covers are on the screen.
            val askFaces = if (smallChild == null || mod == null || fullScreenVideo) emptyList()
                else modScores.filter { (r, s) -> s.face < 0 && s !in asking && s.nude < ModestyThresholds.FACE_NUDE_SURE && !r.isEmpty && covers(s, r) != null }
                    .distinctBy { System.identityHashCode(it.second) }.take(max(0, MAX_FACE_CHECKS - asking.size))
                    .mapNotNull { (r, s) -> runCatching { s to Bitmap.createBitmap(bmp, r.left, r.top, r.width(), r.height()) }.getOrNull() }
            bmp.recycle()
            if (dump != null) {
                FlavorHooks.finishDump(dump, scanPkg, off, local, scanFinder, scanCellMask, cellMap?.threshold, screenRegions, tiles, modScores, rects)
            }

            val workerEnd = SystemClock.uptimeMillis()
            main.post {
                scanInFlight = false
                // The face check answered while this scan ran: its covers were made for the old scores.
                val rects = freed.without(rects) { it.judged }
                val carried = freed.without(carried) { it.judged }
                if (gen != generation) {
                    Log.d(TAG, "scan discarded: motion during scan")
                    Metrics.discarded++
                    DailyMetrics.onDiscarded(this)
                    if (coverScan != null) FlavorHooks.onScanDiscarded(this, coverScan)
                } else {
                    endKeyboardHold()
                    // The scroll events that came since the capture tell more exactly where the content was in its frame.
                    val anchor = anchorAt(frameAt)
                    val wobble = scroll.path.wobble(frameAt, SystemClock.uptimeMillis().toDouble())
                    // Borderline covers new to the screen wait for a second look (CoverHold).
                    val covered = overlay.coversAt(anchor, frameAt)
                    val waiting = if (!CoverHold.mayHold(reason, second != null, overlay.veilShown)) emptyList()
                        else rects.filter { CoverHold.hold(ints(it.rect), it.clear, covered) }
                    val shown = if (waiting.isEmpty()) rects else rects.filter { c -> waiting.none { it === c } }
                    held = null
                    // A playing video: one clean frame does not uncover it, the next look has to agree.
                    val onScreen = overlay.currentRects
                    val kept = if (!watchOn || kind != "window" || windowId != coversWindow || !quiet(reason) || confirm) emptyList()
                        else VideoWatch.doubtful(covered, rects.map { ints(it.rect) },
                            regions.map { ints(Rect(it).apply { offset(off.left, off.top) }) })
                            .filterNot { i -> onScreen[i].behind }
                            .map { i -> onScreen[i].copy(rect = Rect(covered[i][0], covered[i][1], covered[i][2], covered[i][3])) }
                    doubtGen = if (kept.isEmpty()) -1 else gen
                    if (kept.isNotEmpty()) Log.d(TAG, "watch: ${kept.size} covers look clean, one more look decides")
                    if (kind == "display" && !tracked && (quiet(reason) || reason == REST || second != null)) {
                        // Self-capture guard (spec 3.3.8): with no motion since the last scan the
                        // rects are still up, and a display capture sees them as plain matte
                        // boxes. Such a scan may add rects (deduplicated by photo box) but never remove them.
                        if (waiting.isNotEmpty()) held = Held(gen, frameAt, anchor, wobble, OwnCovers.mergeAddOnly(overlay.currentRects, rects) { ints(it.rect) }, waiting.map { it.rect }, content, fullScreenVideo)
                        overlay.setRects(OwnCovers.mergeAddOnly(overlay.currentRects, shown) { ints(it.rect) })
                    } else {
                        if (parts == null) under = null     // another screen, or the menu closed
                        if (waiting.isNotEmpty()) held = Held(gen, frameAt, anchor, wobble, rects + kept + carried + around, waiting.map { it.rect }, content, fullScreenVideo)
                        overlay.setRects(shown + kept + carried + around, anchor, wobble, bars, frameAt)
                        coversWindow = windowId
                        if (replaced) doubtCovers("screen replaced")
                        else if (plan?.drift == true && reason != "scrolling") doubtCovers("cover off its photo")
                    }
                    if (waiting.isNotEmpty()) {
                        Metrics.heldScans++
                        logDebug { "second look: ${waiting.size} of ${rects.size} covers wait ($reason): " + waiting.joinToString { it.reason } }
                    } else if (second != null) {
                        val confirmed = second.waiting.count { w -> rects.any { CoverHold.samePhoto(ints(it.rect), ints(w)) } }
                        Log.d(TAG, "second look: $confirmed of ${second.waiting.size} waiting covers confirmed")
                    }
                    if (coverScan != null) FlavorHooks.onCovers(this, coverScan, coverPixels,
                        overlay.coversAt(anchor, frameAt).filterIndexed { i, _ -> !overlay.currentRects[i].behind }, waiting.map { ints(it.rect) })
                    // Photos past the limits of one scan get the next one, so this screen does not count as done.
                    lastSig = if (unclassified.isEmpty()) sig?.at(anchor) else null
                    restGen = if (ScanPlan.scanRest(unclassified.size, scored = newRegions - unclassified.size, restScans)) gen else -1
                    lastRegions = seen.map { Rect(it) }
                    lastModelAt = SystemClock.uptimeMillis()
                    contentGapMs = if (regionOnly) CONTENT_VIDEO_GAP_MS else CONTENT_MIN_GAP_MS
                    if (regionOnly) Metrics.regionOnly++
                    maybeSkip(shown, content, fullScreenVideo)
                    overlay.setDebugBoxes(regions.map { Rect(it).apply { offset(off.left, off.top) } })
                    overlay.hideVeil()
                    if (frame != null && (kind == "window" || reason != "content")) {
                        overlay.setVeilFrame(frame, frameRect)
                        appFrames[currentPkg] = frame to frameRect
                    }
                    val shownAt = SystemClock.uptimeMillis()
                    if (rects.isNotEmpty()) lastDetectionAt = shownAt
                    // Where the motion -> cover latency goes (sums to latencyMs): sched = motion until the scan starts (the
                    // screenshot interval, debounce), pre = capture callback until the worker starts, tail = the covers' looks etc.
                    Log.d(TAG, "latency parts: sched=${scanStart - motionAt} capture=${capturedAt - scanStart} " +
                        "pre=${t0 - capturedAt} find=${t1 - t0} infer=${t2 - t1} tail=${workerEnd - t2} main=${shownAt - workerEnd} " +
                        "total=${shownAt - motionAt} trigger=$trigger")
                    Metrics.add(ScanRecord(
                        trigger = trigger, pkg = currentPkg, captureKind = kind,
                        veilAtCapture = veilAtCapture,
                        captureMs = capturedAt - scanStart, convertMs = t1 - t0, inferMs = t2 - t1,
                        latencyMs = shownAt - motionAt,
                        peekMs = when {
                            veilAtCapture -> 0
                            exposedAt != null -> shownAt - exposedAt
                            else -> shownAt - motionAt
                        },
                        rects = rects.size, mediaDense = dense,
                        regions = regions.size, tiles = tiles.size, newRegions = newRegions,
                    ))
                    // A new photo was covered early, or only now: the last one counts.
                    val times = shown.mapNotNull { c ->
                        early.firstOrNull { CoverHold.samePhoto(ints(c.rect), it.first) }?.second ?: shownAt.takeIf { covered.none { CoverHold.samePhoto(ints(c.rect), it) } }
                    }
                    val timed = coverTimer.latency(motionAt, times.maxOrNull() ?: shownAt, quiet(reason), times.isNotEmpty(), waits = waiting.isNotEmpty())
                    DailyMetrics.onScan(this, currentPkg, timed, t2 - t1, newRegions)
                    DailyMetrics.send(this)
                }
                afterScan(reason, changed = true)
            }
            if (askFaces.isNotEmpty()) checkFaces(askFaces, ModestyThresholds.FACE_CHILD)
        }
    }

    /**
     * Photos that were just covered: when every face in one is a small child's, its scores say so from now on, and a new scan takes the cover off
     * (user, 31 Dec 2026). The covers are on the screen before this starts. Finding faces took 300 ms on the scan worker and the next scan waited for it
     * (Redmi 13), so it has a thread of its own; the age is read there too.
     */
    private fun checkFaces(photos: List<Pair<Modesty.Scores, Bitmap>>, limit: Float) {
        photos.forEach { asking += it.first }
        main.post { lookAtFaces(photos, limit) }
    }

    /**
     * Not while the content scrolls: the scans beside a face check took 65-110 ms longer, just when new photos come in (Redmi 13, 1 Jan 2027). Until then the photos stay covered.
     * `exp.txt` `facewait=0`: at once.
     */
    private fun lookAtFaces(photos: List<Pair<Modesty.Scores, Bitmap>>, limit: Float) {
        if (faceWait && started && scroll.path.moving(SystemClock.uptimeMillis().toDouble())) {
            main.postDelayed({ lookAtFaces(photos, limit) }, FACE_WAIT_MS)
            return
        }
        for ((s, photo) in photos) {
            runCatching { faceWorker.execute {
                val sc = smallChild
                val p = runCatching { sc?.score(photo) }.onFailure { Log.e(TAG, "face check", it) }.getOrNull() ?: 0f
                photo.recycle()
                Log.d(TAG, "face check: faces=${sc?.lastFaces ?: 0} child=%.2f find=%.1f age=%.1f ms".format(java.util.Locale.US, p, sc?.lastMs ?: 0.0, sc?.lastAgeMs ?: 0.0))
                runCatching { worker.execute { onFaces(s, p, limit) } }
            } }.onFailure { photo.recycle() }
        }
    }

    /** Worker thread. */
    private fun onFaces(s: Modesty.Scores, p: Float, limit: Float) {
        asking -= s
        val now = s.copy(face = p)
        scoreCache.replace(s, now); photoMemory.replace(s, now)
        if (p >= limit) main.post {
            if (usesDisplayCapture()) { freed.add(s); overlay.keepOnly(freed.without(overlay.currentRects) { it.judged }) }
            lastSig = null
            scheduleScan(captureWait(), "content")
        }
    }

    /**
     * Runs a scan's work on the worker. An exception there ends that scan, never the process: HyperOS did not start a killed
     * service again.
     */
    private fun onWorker(bmp: Bitmap, reason: String, work: () -> Unit) {
        val job = Runnable {
            try { work() } catch (e: Throwable) {
                bmp.recycle()
                Log.e(TAG, "scan failed", e)
                Metrics.lastError = "scan failed: $e"
                val gpu = e is Modesty.GpuError
                if (gpu) useCpu()
                main.post { onScanFailed(reason, again = gpu) }
            }
        }
        // A capture that comes after onDestroy finds the worker closed.
        runCatching { worker.execute(job) }.onFailure { bmp.recycle() }
    }

    /** The covers stay as they are. [again]: the model changed over to the CPU, look now; else the next event brings the next try. */
    private fun onScanFailed(reason: String, again: Boolean) {
        scanInFlight = false
        releaseHeld("scan failed")
        doubtGen = -1; restGen = -1
        lastSig = null
        overlay.hideVeil()
        if (again && !main.hasCallbacks(scanRunnable)) scheduleScan(captureWait(), reason) else afterScan(reason, changed = false)
    }

    private fun ints(r: Rect) = intArrayOf(r.left, r.top, r.right, r.bottom)

    /** For log lines with an app's name, a window's title or a score: `play` does not write what the user looks at. */
    private inline fun logDebug(line: () -> String) { if (BuildConfig.DEBUG_TOOLS) Log.d(TAG, line()) }

    /** Shows the covers that waited for a second look, when that look cannot change the answer or will not come. Main thread. */
    private fun releaseHeld(why: String) {
        val h = held ?: return
        held = null
        if (h.gen != generation) return
        Log.d(TAG, "second look: ${h.waiting.size} waiting covers shown ($why)")
        overlay.setRects(freed.without(h.covers) { it.judged }, h.anchorY, h.wobble, frameAt = h.frameAt)
        FlavorHooks.onCoversReleased(why)
        maybeSkip(h.covers, h.content, h.fullScreenVideo)
    }

    /**
     * A coarse sample of the content area (24 x 48 pixels, ~1 ms): two captures with equal samples show the same
     * screen. Null when the content area is empty. Read before the bitmap is recycled.
     */
    private fun frameSig(bmp: Bitmap, content: Rect, windowBounds: Rect?, gen: Int, anchorY: Float, pkg: String): FrameSig? {
        val off = windowBounds ?: Rect(0, 0, 0, 0)
        val r = Rect(content).apply { offset(-off.left, -off.top) }
        if (!r.intersect(0, 0, bmp.width, bmp.height) || r.width() < SIG_W || r.height() < SIG_H) return null
        val px = IntArray(SIG_W * SIG_H)
        for (j in 0 until SIG_H) for (i in 0 until SIG_W)
            px[j * SIG_W + i] = bmp.getPixel(r.left + (2 * i + 1) * r.width() / (2 * SIG_W), r.top + (2 * j + 1) * r.height() / (2 * SIG_H))
        return FrameSig(pkg, gen, anchorY, bmp.width, bmp.height, px, intArrayOf(r.left, r.top, r.right, r.bottom))
    }

    /** Splits the content area into 2 tiles overlapping by ~16% (spec 3.3.3). */
    private fun tilesFor(c: Rect): List<Rect> {
        if (c.isEmpty) return emptyList()
        if (c.height() <= c.width() * 1.2f) return listOf(c)   // landscape / short: one tile
        val tileH = (c.height() * (1 + TILE_OVERLAP) / 2).toInt()
        return listOf(
            Rect(c.left, c.top, c.right, c.top + tileH),
            Rect(c.left, c.bottom - tileH, c.right, c.bottom),
        )
    }

    // ---- auto-skip in short-video feeds --------------------------------------------------

    private var lastSkipAt = 0L
    private var skipStreak = 0
    private var streakNotified = false

    /**
     * Reels / TikTok / Shorts: when the covers hide most of the screen, move on to the next
     * video instead of leaving a full-screen cover (user, 4 Dec 2026). Opt-out in settings, so
     * it never fights the user (spec 1.2.3). Main thread, right after the covers are shown.
     *
     * First choice is ACTION_SCROLL_FORWARD on the largest scrollable node: no extra service
     * capability (Play, spec 8.4.2). A swipe gesture is the fallback, only where the service
     * may perform gestures (the spike flavor's config). A runaway loop stops after
     * [SKIP_MAX_STREAK] skips in a row until a video that is not covered shows up.
     */
    private fun maybeSkip(rects: List<CoverRect>, content: Rect, fullScreenVideo: Boolean) {
        if (!prefs.autoSkip || !fullScreenVideo || SHORT_VIDEO_PKGS.none { currentPkg.startsWith(it) }) return
        val frac = coveredFraction(rects.filterNot { it.behind }, content)
        Log.d(TAG, "auto-skip check: covered=%.2f streak=$skipStreak gap=${SystemClock.uptimeMillis() - lastSkipAt}".format(java.util.Locale.US, frac))
        if (frac < SKIP_COVER_FRAC) {
            skipStreak = 0; streakNotified = false; return
        }
        val now = SystemClock.uptimeMillis()
        if (now - lastSkipAt < SKIP_MIN_GAP_MS) return
        if (skipStreak >= SKIP_MAX_STREAK) {
            if (!streakNotified) {
                streakNotified = true
                Log.i(TAG, "auto-skip: stopped after $skipStreak in a row")
                overlay.showNotice(getString(R.string.skip_streak_stop))
            }
            return
        }
        // The largest cover is what filled the screen; its reason is what we tell the user.
        val main0 = rects.maxBy { it.rect.width().toLong() * it.rect.height() }
        val why = if (main0.score > 0f) getString(R.string.why_with_score, main0.why, (main0.score * 100).toInt())
                  else main0.why
        lastSkipAt = now
        skipStreak++
        val pkg = currentPkg
        treeWorker.execute {
            val t0 = SystemClock.uptimeMillis()
            val scrolled = runCatching { scrollForward() }
                .onFailure { Log.w(TAG, "auto-skip: scroll failed", it) }.getOrDefault(false)
            Log.d(TAG, "auto-skip: tree ${SystemClock.uptimeMillis() - t0}ms scrolled=$scrolled")
            main.post {
                if (pkg != currentPkg) { logDebug { "auto-skip: app changed ($pkg -> $currentPkg)" }; return@post }
                val done = scrolled || swipeToNext(content)
                logDebug { "auto-skip: scrolled=$scrolled done=$done why=$why streak=$skipStreak" }
                overlay.showNotice(getString(if (done) R.string.skip_done else R.string.skip_failed, why))
            }
        }
    }

    /**
     * A full-screen short-video player in a short-video app: requires an actual full-width,
     * full-screen-tall photo/video (not an empty/loading screen and not a normal 4:5 feed card on
     * Facebook/Instagram, which previously triggered full-screen cover + auto-skip into the side
     * drawer, phone, 5 Dec 2026). Worker thread ([currentPkg] is only read).
     */
    /**
     * Profile pictures and icons (WhatsApp chat list avatars are ~184 x 209 regions): the cell map finds them, and the
     * classifier on a face this small scored at random (phone, 7 Dec 2026: 51 WhatsApp avatars, 8 covered for nothing).
     * Misses on tiny avatars are acceptable (user, 7 Dec 2026). Both sides must be small: a strip of a large photo is not.
     */
    private fun isAvatarSized(r: Rect): Boolean {
        val lim = Overlay.dp(this, AVATAR_MAX_DP)
        return r.width() <= lim && r.height() <= lim
    }

    private fun isShortVideoScreen(regions: List<Rect>, content: Rect): Boolean =
        isShortVideoLayout(currentPkg, regions.map { intArrayOf(it.width(), it.height()) }, content.width(), content.height())

    /** Share of the content area under any cover, sampled on a coarse grid. */
    private fun coveredFraction(rects: List<CoverRect>, content: Rect): Float {
        if (rects.isEmpty() || content.isEmpty) return 0f
        var hit = 0
        for (i in 0 until 16) for (j in 0 until 32) {
            val x = content.left + (i + 0.5f) * content.width() / 16
            val y = content.top + (j + 0.5f) * content.height() / 32
            if (rects.any { it.rect.contains(x.toInt(), y.toInt()) }) hit++
        }
        return hit / 512f
    }

    /** Tree walk (IPC): treeWorker only. Scrolls the largest scrollable node at least half the screen. */
    private fun scrollForward(): Boolean {
        val root = rootInActiveWindow ?: return false
        val display = displayBounds()
        val minArea = display.width().toLong() * display.height() / 2
        val deadline = SystemClock.uptimeMillis() + SKIP_TREE_BUDGET_MS
        var best: AccessibilityNodeInfo? = null
        var bestArea = 0L
        val queue = ArrayDeque<AccessibilityNodeInfo>().apply { add(root) }
        val r = Rect()
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_NODES && SystemClock.uptimeMillis() < deadline) {
            val n = queue.removeFirst(); visited++
            val cls = n.className?.toString() ?: ""
            // Never auto-skip a horizontal pager/scroll view (swiped Facebook feed into its side drawer).
            if (!isHorizontalScroller(cls) && n.isScrollable && n.actionList.any { it.id == AccessibilityNodeInfo.ACTION_SCROLL_FORWARD }) {
                n.getBoundsInScreen(r)
                val a = r.width().toLong() * r.height()
                if (a >= minArea && a > bestArea) { best = n; bestArea = a }
            }
            for (i in 0 until n.childCount) n.getChild(i)?.let(queue::add)
        }
        return best?.performAction(AccessibilityNodeInfo.ACTION_SCROLL_FORWARD) == true
    }

    /** Swipe up over the middle of the screen; false where the service may not perform gestures. */
    private fun swipeToNext(content: Rect): Boolean {
        val caps = serviceInfo?.capabilities ?: 0
        if (caps and android.accessibilityservice.AccessibilityServiceInfo.CAPABILITY_CAN_PERFORM_GESTURES == 0) return false
        val x = content.exactCenterX()
        val path = android.graphics.Path().apply {
            moveTo(x, content.top + content.height() * 0.75f)
            lineTo(x, content.top + content.height() * 0.25f)
        }
        val g = android.accessibilityservice.GestureDescription.Builder()
            .addStroke(android.accessibilityservice.GestureDescription.StrokeDescription(path, 0, SKIP_SWIPE_MS))
            .build()
        return dispatchGesture(g, null, null)
    }

    // ---- capture ----------------------------------------------------------------------

    /**
     * The current screen refused a capture (FLAG_SECURE): nothing on it can be classified. Cover it
     * whole and ask (user, 15 Dec 2026), unless the user already answered for good ([secureAnswerKey]):
     * "show" lets it through, "back" leaves it at once. Self-control: the user can always choose to
     * see it (spec 1.2.3). Main thread.
     */
    private fun onSecureScreen() {
        val kind = secureKindKey()
        val now = SystemClock.uptimeMillis()
        val answer = prefs.secureAnswer(secureAnswerKey(kind), ::secureAnswerKey)
        val action = secureState.onRefused(
            kind = kind,
            nowMs = now,
            gateKey = secureGate.key,
            isHomeOrSystem = isHomeOrSystemPackage(currentPkg),
            mayShowSecure = mayShowSecureScreens(currentPkg),
            rememberedAnswer = answer,
        )
        when (action) {
            is SecureScreenState.Action.Ignore -> {
                logDebug { "protected screen ignored (clear=${action.clearCovers}): $currentPkg" }
                if (action.clearCovers) {
                    overlay.clearRects()
                    lastSig = null
                }
                overlay.hideVeil()
            }
            SecureScreenState.Action.AlreadyHandled -> overlay.hideVeil()
            is SecureScreenState.Action.WaitGrace -> {
                logDebug { "protected screen $kind: waiting ${action.delayMs}ms before asking" }
                planScan(action.delayMs)
            }
            SecureScreenState.Action.AllowRemembered -> {
                overlay.clearRects()
                lastSig = null
                overlay.hideVeil(immediate = true)
                secureGate.hide()
                logDebug { "protected screen: kind=$kind answer=true" }
            }
            is SecureScreenState.Action.Ask -> {
                overlay.clearRects()
                lastSig = null
                overlay.hideVeil(immediate = true)
                val name = secureKindName(kind)
                secureGate.show(kind, name) { show, remember -> onSecureAnswer(kind, show, remember) }
                if (action.autoBack) {
                    leaveSecureScreen(kind)
                    overlay.showNotice(getString(R.string.secure_went_back), SECURE_NOTICE_MS)
                }
                logDebug { "protected screen: kind=$kind answer=$answer autoBack=${action.autoBack}" }
            }
        }
    }

    /** A refusal that comes late belongs to the screen before: it must not ask over the lock screen, or push away the scan of the next app. */
    private fun onRefused(gen: Int) {
        if (gen == generation) { under = null; return onSecureScreen() }
        if (scanPending) { scanPending = false; scheduleScan(captureWait(), "pending") }
    }

    /**
     * Goes back from a protected screen. The cover stays until a capture works again (the next screen) or the app changes.
     * A display capture only shows our own question, so there it goes by itself after a moment and the screen is scanned again.
     */
    private fun leaveSecureScreen(kind: String) {
        performGlobalAction(GLOBAL_ACTION_BACK)
        if (usesDisplayCapture()) main.postDelayed({
            // The next frame must not show the question any more: it would pass for a good capture of the page behind it.
            if (secureGate.key == kind) { secureGate.hide(); scheduleScan(max(captureWait(), VEIL_DOWN_SETTLE_MS), "window") }
        }, SECURE_BACK_MS)
    }

    private fun onHomeScreen() = homePkgs.getOrPut(currentPkg) { isHomeOrSystemPackage(currentPkg) }

    /** True for the home-screen app(s) (any CATEGORY_HOME handler, e.g. com.miui.home) and SystemUI overlays. */
    private fun isHomeOrSystemPackage(pkg: String): Boolean {
        if (pkg in OVERLAY_PKGS) return true
        return runCatching {
            packageManager.queryIntentActivities(
                Intent(Intent.ACTION_MAIN).addCategory(Intent.CATEGORY_HOME), 0,
            ).any { it.activityInfo?.packageName == pkg }
        }.getOrDefault(false)
    }

    private fun usesDisplayCapture() = !(Build.VERSION.SDK_INT >= 34 && prefs.captureMode == CaptureMode.AUTO)

    private fun onSecureAnswer(kind: String, show: Boolean, remember: Boolean) {
        if (remember) prefs.setSecureAnswer(secureAnswerKey(kind), show)
        logDebug { "protected screen answer: kind=$kind show=$show remember=$remember" }
        secureState.onUserAnswer(kind, show, SystemClock.uptimeMillis())
        if (show) {
            secureGate.hide()
        } else leaveSecureScreen(kind)
    }

    /**
     * The kind of protected screen, the unit one question is about. Whole-app DRM players
     * and browsers (incognito) are one kind per app; elsewhere the app's screen class, so
     * WhatsApp's profile photo viewer and its view-once viewer are asked about separately.
     * What "don't ask again" is kept for: [secureAnswerKey].
     */
    private fun secureKindKey(): String = when {
        SECURE_APP_PKGS.any { currentPkg.startsWith(it) } || BROWSER_PKGS.any { currentPkg.startsWith(it) } -> currentPkg
        // The avatar popup and the full profile photo viewer show the same photo: one question.
        isWhatsAppPackage(currentPkg) && isWaProfileScreen(currentWindowCls) -> "$currentPkg/$WA_PROFILE"
        else -> "$currentPkg/$currentWindowCls"
    }

    /** The human name of a kind of protected screen, for the question ("a WhatsApp profile photo"). */
    private fun secureKindName(kind: String): String {
        val pkg = kind.substringBefore('/')
        val cls = kind.substringAfter('/', "")
        return when {
            isWhatsAppPackage(pkg) && isWaProfileScreen(cls) -> getString(R.string.secure_kind_wa_profile)
            isWhatsAppPackage(pkg) -> getString(R.string.secure_kind_wa_media)
            BROWSER_PKGS.any { pkg.startsWith(it) } -> getString(R.string.secure_kind_incognito)
            else -> {
                val label = runCatching {
                    packageManager.getApplicationLabel(packageManager.getApplicationInfo(pkg, 0)).toString()
                }.getOrNull()
                if (label.isNullOrBlank()) getString(R.string.secure_kind_unknown)
                else getString(R.string.secure_kind_app, android.text.BidiFormatter.getInstance().unicodeWrap(label))
            }
        }
    }

    private fun captureDisplay(done: (Bitmap?, String?) -> Unit) {
        lastCaptureAt = SystemClock.uptimeMillis()
        takeScreenshot(Display.DEFAULT_DISPLAY, captureWorker, screenshotCallback(done))
    }

    private fun captureWindow(windowId: Int, done: (Bitmap?, String?) -> Unit) {
        if (Build.VERSION.SDK_INT < 34) return done(null, "API < 34")
        lastCaptureAt = SystemClock.uptimeMillis()
        takeScreenshotOfWindow(windowId, captureWorker, screenshotCallback(done))
    }

    /** Runs on [captureWorker]; [done] is posted back to the main thread (it touches overlay and scan state). */
    private fun screenshotCallback(done: (Bitmap?, String?) -> Unit) = object : TakeScreenshotCallback {
        override fun onSuccess(result: ScreenshotResult) {
            val hb = result.hardwareBuffer
            // HARDWARE bitmaps can't be read on the CPU; the copy is part of the measured cost.
            val bmp = runCatching {
                Bitmap.wrapHardwareBuffer(hb, result.colorSpace)
                    ?.let { hw -> hw.copy(Bitmap.Config.ARGB_8888, false).also { hw.recycle() } }
            }.getOrNull()
            hb.close()
            main.post {
                if (!started || instance !== this@FilterService) {
                    bmp?.recycle()
                    return@post
                }
                done(bmp, if (bmp == null) "wrapHardwareBuffer failed" else null)
            }
        }

        override fun onFailure(errorCode: Int) {
            main.post {
                if (!started || instance !== this@FilterService) return@post
                done(null, when (errorCode) {
                    ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT -> "throttled"
                    ERROR_TAKE_SCREENSHOT_SECURE_WINDOW -> "secure"
                    else -> "screenshot error $errorCode"
                })
            }
        }
    }

    private fun pickAppWindow(all: List<AccessibilityWindowInfo>): AccessibilityWindowInfo? {
        val pick = all.filter { it.type == AccessibilityWindowInfo.TYPE_APPLICATION }
            .let { apps -> apps.firstOrNull { it.isActive } ?: apps.firstOrNull() }
        if (pick == null) logDebug { "no app window in ${all.map { "${it.type}/${it.title}/active=${it.isActive}" }}" }
        return pick
    }

    /**
     * The app window to scan, if there is one that may be captured. Not one that is known to belong to an app that is never
     * filtered: the last event may have named another app (a keyboard, a system dialog over a bank), and right after leaving a
     * bank the list may still have its window. A picture of the whole display must not have a bank in it at all (split screen).
     */
    private fun windowToScan(all: List<AccessibilityWindowInfo>): AccessibilityWindowInfo? {
        val pick = pickAppWindow(all) ?: return null
        fun ownerIs(w: AccessibilityWindowInfo, never: (String) -> Boolean) = windowPkgs[w.id]?.let { never(it) } == true
        if (ownerIs(pick) { isExcluded(it) }) return null
        val bankSeen = usesDisplayCapture() &&
            all.any { w -> w.type == AccessibilityWindowInfo.TYPE_APPLICATION && ownerIs(w) { isExcludedPackage(it) } }
        return if (bankSeen) null else pick
    }

    // ---- screen geometry and context ----------------------------------------------------

    private fun displayBounds(): Rect =
        getSystemService(WindowManager::class.java).maximumWindowMetrics.bounds

    /** Display minus status and navigation bars. */
    private fun contentRect(display: Rect): Rect {
        val insets = runCatching {
            getSystemService(WindowManager::class.java).maximumWindowMetrics.windowInsets
                .getInsetsIgnoringVisibility(WindowInsets.Type.systemBars())
        }.getOrNull()
        return if (insets != null && (insets.top > 0 || insets.bottom > 0)) {
            Rect(display.left + insets.left, display.top + insets.top,
                display.right - insets.right, display.bottom - insets.bottom)
        } else Overlay.contentRectFallback(this, display)
    }

    /**
     * Cheap "is this screen full of media?" signal from the accessibility tree (not the DOM):
     * counts large image nodes. Drives the SMART veil.
     */
    /** Updates [mediaDense] in the background; the result drives the next motion's veil. */
    private fun refreshMediaDense(display: Rect) {
        if (treeBusy) return
        treeBusy = true
        treeWorker.execute {
            val dense = runCatching { countMediaDense(display) }.getOrDefault(false)
            main.post { mediaDense = dense; treeBusy = false }
        }
    }

    private fun countMediaDense(display: Rect): Boolean {
        val deadline = SystemClock.uptimeMillis() + TREE_BUDGET_MS
        val root = rootInActiveWindow ?: return false
        val screenArea = display.width().toLong() * display.height()
        var count = 0
        var area = 0L
        var visited = 0
        val queue = ArrayDeque<AccessibilityNodeInfo>().apply { add(root) }
        val r = Rect()
        while (queue.isNotEmpty() && visited < MAX_NODES && SystemClock.uptimeMillis() < deadline) {
            val n = queue.removeFirst(); visited++
            val cls = n.className?.toString() ?: ""
            if (cls.contains("Image") || cls.contains("Video") || cls.contains("Surface")) {
                n.getBoundsInScreen(r)
                val a = r.width().toLong() * r.height()
                if (a > screenArea / 50) { count++; area += a }
            }
            for (i in 0 until n.childCount) n.getChild(i)?.let(queue::add)
        }
        return count >= 2 || area > screenArea / 4
    }

    /**
     * Exact photo regions from WhatsApp's accessibility tree (called on worker thread).
     * Never reads text or contentDescription — only className and bounds. Which images count: [WhatsAppPhotos].
     * Returns null to fall back to [PhotoRegions] if the tree is unavailable, exceeds budget or is too big to read whole.
     */
    private fun whatsAppImageRegions(content: Rect, off: Rect, bmpW: Int, bmpH: Int): List<Rect>? = runCatching {
        val root = rootInActiveWindow ?: return null
        val t0 = SystemClock.uptimeMillis()
        val deadline = t0 + WA_TREE_BUDGET_MS
        val queue = ArrayDeque<Pair<AccessibilityNodeInfo, Boolean>>().apply { add(root to false) }
        val r = Rect()
        val found = ArrayList<WhatsAppPhotos.Found>()
        val lists = ArrayList<IntArray>()
        var hasInput = false
        var visited = 0
        while (queue.isNotEmpty() && visited < MAX_NODES) {
            if (SystemClock.uptimeMillis() >= deadline) {
                Log.d(TAG, "wa tree: timeout after ${SystemClock.uptimeMillis() - t0}ms ($visited nodes)")
                return null   // budget exceeded: fall back to PhotoRegions
            }
            val (n, inList) = queue.removeFirst(); visited++
            val cls = n.className?.toString() ?: ""
            val isList = cls.contains("ListView") || cls.contains("RecyclerView")
            if (isList) {
                n.getBoundsInScreen(r)
                if (r.intersect(content)) lists += ints(r.apply { offset(-off.left, -off.top) })
            }
            if (cls.contains("EditText")) hasInput = true
            val childInList = inList || isList
            if (isTreeImageClass(cls)) {
                n.getBoundsInScreen(r)
                if (r.intersect(content)) {
                    r.offset(-off.left, -off.top)
                    if (r.intersect(0, 0, bmpW, bmpH) && r.width() >= WA_MIN_IMG_PX && r.height() >= WA_MIN_IMG_PX) {
                        found += WhatsAppPhotos.Found(ints(r), childInList)
                    }
                }
            }
            for (i in 0 until n.childCount) n.getChild(i)?.let { queue.add(it to childInList) }
        }
        if (queue.isNotEmpty()) {
            Log.d(TAG, "wa tree: more than $MAX_NODES nodes")
            return null   // photos may be among the rest: fall back to PhotoRegions
        }
        val screen = ints(Rect(content).apply { offset(-off.left, -off.top) })
        val res = WhatsAppPhotos.pick(found, lists, screen, hasInput, WA_VIEWER_MIN_PX)?.map { Rect(it[0], it[1], it[2], it[3]) }
        Log.d(TAG, "wa tree: ${SystemClock.uptimeMillis() - t0}ms, $visited nodes, lists=${lists.size} input=$hasInput images=${found.size} -> ${res?.size ?: "fallback"}")
        res
    }.getOrNull()

    /** The fixed bank/government list (spec 3.2.4) or the user's own list of unfiltered apps (spec 3.2.4.1). */
    /** Ours, the system's and the keyboard's windows. Most keyboards do not have it in their name (Samsung's, SwiftKey): one that opened over a bank ended its exclusion. */
    private fun isNoApp(pkg: String): Boolean = pkg == packageName || pkg in OVERLAY_PKGS || pkg.contains("inputmethod") ||
        pkg == keyboardPackage(Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD))

    private fun isExcluded(pkg: String): Boolean = isExcludedPackage(pkg) || pkg in prefs.excludedApps

    companion object {
        /** How long after the guide opened Settings an enable still brings the setup screen back. */
        private const val SETUP_RETURN_WINDOW_MS = 10 * 60_000L
        internal fun isWhatsAppPackage(pkg: String): Boolean =
            pkg == "com.whatsapp" || pkg == "com.whatsapp.w4b"

        /**
         * The only apps whose protected screens are asked about: messages, private tabs and films, where photos are likely (user, 26 Dec 2026).
         * On a display capture (Android 11-13) also the only ones where a black frame means a protected screen, not a dark video or theme.
         */
        internal fun mayShowSecureScreens(pkg: String): Boolean = isWhatsAppPackage(pkg) ||
            BROWSER_PKGS.any { pkg.startsWith(it) } || SECURE_APP_PKGS.any { pkg.startsWith(it) }

        internal fun isTreeImageClass(className: String): Boolean =
            className.endsWith("ImageView") ||
                className.contains("PhotoView") || className.contains("Thumbnail")
        /**
         * What "don't ask again" is kept for. The question names the app, so the answer holds for all its screens; only in
         * WhatsApp does it name a kind of screen (a profile photo, a protected photo). Never the window's class: the same question
         * came back under another class name although the user had ticked "don't ask again" (user, 28 Dec 2026).
         */
        internal fun secureAnswerKey(kind: String): String {
            val pkg = kind.substringBefore('/')
            if (!isWhatsAppPackage(pkg)) return pkg
            return if (isWaProfileScreen(kind.substringAfter('/', ""))) "$pkg/$WA_PROFILE" else "$pkg/$WA_MEDIA"
        }

        /** The avatar popup and the profile photo viewer, whatever package WhatsApp keeps them in; also [WA_PROFILE] itself. */
        internal fun isWaProfileScreen(cls: String): Boolean =
            cls.contains("profile", ignoreCase = true) || cls.contains("QuickContact")

        /**
         * The class of the screen after a window event. In WhatsApp a menu, dialog or sheet (android.widget.FrameLayout, an
         * obfuscated X.…) does not replace the screen it opened over: a profile photo stays a profile photo.
         */
        internal fun screenClass(pkg: String, eventCls: String, before: String): String =
            if (isWhatsAppPackage(pkg) && !eventCls.startsWith("com.whatsapp")) before else eventCls

        /** The package of the default keyboard, from the setting's "package/.Service" form. */
        internal fun keyboardPackage(defaultInputMethod: String?): String? =
            defaultInputMethod?.substringBefore('/')?.takeIf { it.isNotEmpty() }

        /** Without regard to case: the lists are in lower case, but some real ids are not (com.MizrahiTefahot.nh). */
        internal fun isExcludedPackage(pkg: String): Boolean =
            pkg.lowercase().let { it in EXCLUDE_PACKAGES || matchesExcludeBrand(it) }

        /**
         * A bank/HMO/government brand as a whole dot-separated segment of the (lower case) package name (or, for brands of
         * 6+ letters, the start of one, so "isracardmobile" matches "isracard"), never in the middle of a word: a
         * plain substring match would exclude any app that merely contains "fibi" or "otsar".
         */
        internal fun matchesExcludeBrand(pkg: String): Boolean {
            if (pkg.startsWith("il.gov.") || pkg.endsWith(".gov.il") || pkg.contains(".gov.il.")) return true
            val segments = pkg.split('.')
            return segments.any { seg ->
                EXCLUDE_KEYWORDS.any { k -> seg == k || (k.length >= 6 && seg.startsWith(k)) }
            }
        }

        internal fun isHorizontalScroller(className: String): Boolean =
            className.contains("HorizontalScrollView") || className.contains("ViewPager")

        /**
         * Pure layout check for full-screen short-video players (Reels / TikTok / Shorts):
         * requires ONE full-width, full-screen-tall region; never triggers on empty/loading screens
         * or on multiple separate feed posts. `regionSizes` holds [width, height] pairs.
         */
        internal fun isShortVideoLayout(pkg: String, regionSizes: List<IntArray>, contentW: Int, contentH: Int): Boolean {
            if (SHORT_VIDEO_PKGS.none { pkg.startsWith(it) } || regionSizes.isEmpty() || contentW <= 0 || contentH <= 0) return false
            val big = regionSizes.maxBy { it[0].toLong() * it[1] }
            return big[0] >= 0.90f * contentW && big[1] >= 0.72f * contentH
        }
        private const val TAG = "FilterSpike"
        @Volatile var instance: FilterService? = null

        const val SCROLL_DEBOUNCE_MS = 140L
        /** Android's minimum interval between accessibility screenshots (ERROR_TAKE_SCREENSHOT_INTERVAL_TIME_SHORT). */
        const val CAPTURE_GAP_MS = 340L
        /** A screenshot shows the content as it was about this long before it was asked for: the frame that was on the screen then (phone logs, 26 Dec 2026). */
        /** A scan in motion compared with one of the still screen (log tag `Anchor`, Redmi 13, 29 Dec 2026): 29 ms in Chrome, 43 in YouTube, 18 in Facebook. */
        const val FRAME_LAG_MS = 28
        /** No touch/window/content event for this long = the screen settled: the settle scan runs. */
        const val SETTLE_QUIET_MS = 100L
        /** A burst that never goes quiet (a playing video sends content events) still gets its settle scan. */
        const val SETTLE_MAX_MS = 600L
        /** Touch scans wait this long: a scroll's first accessibility event (throttled to 100 ms, ~130 ms after finger
         *  down on the phone, 16 Dec 2026) replaces them; 80 ms took the capture from 13 of 15 scrolls. */
        const val TOUCH_QUICK_MS = 160L
        /** A second look counts as the same screen only within this per colour channel (a fade-in's last frames are not). */
        const val SECOND_LOOK_TOL = 4
        private const val SIG_W = 24
        private const val SIG_H = 48
        const val TOUCH_DEBOUNCE_MS = 220L
        /** Rescans while scrolling: at most this often (window screenshots are throttled at ~333ms). */
        const val SCROLL_SCAN_GAP_MS = 350L
        /** How long a face check waits for the scroll to end before it asks again. */
        const val FACE_WAIT_MS = 150L
        /** Faster than this (a fling) nothing is readable: skip mid-scroll scans until it slows. */
        const val FAST_SCROLL_DP_S = 2500
        // Cover thresholds live with the model: ModestyThresholds (assets/modesty_320.json).
        /** Inferences per scan for whole regions; a 3x3 grid fits (user budget: 9 thumbnails < 1 s). Cache hits are free. */
        /** Regions at most this size on both sides (dp) are avatars / icons: not classified, not covered. 92 dp = 253 px on the Redmi 13. */
        const val AVATAR_MAX_DP = 92
        const val MAX_CLASSIFY = 12
        /** Covered photos whose faces are being looked at, at most ([checkFaces]). */
        private const val MAX_FACE_CHECKS = 3
        /** Regions whose long side is at most this (dp) use [ModestyThresholds.strongSmall] for level 2's strong rule. 110 dp = 302 px on the Redmi 13. */
        const val SMALL_STRONG_DP = 110
        /** Stop classifying after this long; the remaining regions wait for the next scan ([ScanPlan.scanRest]). */
        const val CLASSIFY_BUDGET_MS = 800L
        const val WINDOW_DEBOUNCE_MS = 150L
        const val CONTENT_DEBOUNCE_MS = 250L
        const val CONTENT_QUIET_MS = 400L
        const val CONTENT_MIN_GAP_MS = 800L
        /** Content-scan gap while only known regions change (a playing video): about half the scans of before. */
        const val CONTENT_VIDEO_GAP_MS = 2000L
        /** Display capture ([OwnCovers]): at least this long between two captures with the covers off, and the longest they stay off. */
        const val PEEK_GAP_MS = 2000L
        const val PEEK_MAX_MS = 400L
        /** Added around our covers in a display capture: their shadow, and one frame of motion. */
        const val MASK_MARGIN_DP = 14
        /** A cover this close to the content's edge belongs to a photo that may go on beyond it. */
        const val OPEN_EDGE_DP = 12
        /** This much of the screen around the covers changed in place: another screen. */
        const val SCREEN_REPLACED = 0.4f
        /** Scan reason: no event, the service looks by itself ([VideoWatch]). */
        const val WATCH = "watch"
        /** Scan reason: go on with the photos the last scan left without a score ([ScanPlan.scanRest]). */
        const val REST = "rest"
        /** A changed sample this close to a known region still counts as inside it (progress bar, caption). */
        const val CONTENT_REGION_MARGIN_DP = 24
        const val THROTTLE_RETRY_MS = 120L
        const val WINDOW_FALLBACK_RETRY_MS = 3_000L
        const val NO_WINDOW_ID = -1
        const val SCAN_STUCK_MS = 3000L
        const val VEIL_DOWN_SETTLE_MS = 34L     // ~2 frames for the veil to leave the screen
        const val RECENT_DETECTION_MS = 5000L
        const val TILE_OVERLAP = 0.16f
        const val MAX_NODES = 300
        const val TREE_BUDGET_MS = 40L
        const val WA_TREE_BUDGET_MS = 25L
        const val WA_MIN_IMG_PX = 120
        const val WA_VIEWER_MIN_PX = 180

        /** Windows drawn over the current app by the system: their events are ignored. */
        /** The two kinds of protected WhatsApp screens in a kind key, see [secureAnswerKey]. */
        private const val WA_PROFILE = "profile"
        private const val WA_MEDIA = "media"

        /**
         * A protected screen in a display capture: at least [BLACK_FRAC] of the sampled content
         * pixels are exactly black (secure layers are filled with 0,0,0; dark themes use greys).
         */
        internal fun isBlackFrame(bmp: Bitmap, content: Rect): Boolean {
            val r = Rect(content)
            if (!r.intersect(0, 0, bmp.width, bmp.height) || r.isEmpty) return false
            val row = IntArray(r.width())
            var black = 0; var total = 0
            var y = r.top
            while (y < r.bottom) {
                bmp.getPixels(row, 0, r.width(), r.left, y, r.width(), 1)
                var x = 0
                while (x < row.size) {
                    total++
                    if (row[x] and 0xFFFFFF == 0) black++
                    x += BLACK_STEP
                }
                y += BLACK_STEP
            }
            return total > 0 && black >= total * BLACK_FRAC
        }
        /** A protected screen must stay protected this long before the question shows (TikTok's splash is secure). */
        const val SECURE_GRACE_MS = 1500L
        /** After "back": the app has shown the screen before by then (display capture only). */
        const val SECURE_BACK_MS = 400L
        /** The same kind of screen again within this time: a remembered "back" is not pressed a second time. */
        const val SECURE_LEAVE_AGAIN_MS = 3000L
        /** The notice after a remembered "back" lies under the question for its first moments. */
        const val SECURE_NOTICE_MS = 5000L
        private const val BLACK_STEP = 12
        private const val BLACK_FRAC = 0.99

        /** Apps whose every screen is protected (DRM video): one "don't ask again" per app. */
        val SECURE_APP_PKGS = listOf(
            "com.netflix.", "com.disney.disneyplus", "com.amazon.avod", "com.hbo.", "com.apple.atve",
        )
        /** Browsers: their protected screens are incognito tabs. */
        val BROWSER_PKGS = listOf(
            "com.android.chrome", "com.chrome.", "com.sec.android.app.sbrowser", "org.mozilla.",
            "com.microsoft.emmx", "com.brave.browser", "com.opera.", "com.mi.globalbrowser", "com.android.browser",
        )
        val OVERLAY_PKGS = setOf(
            "com.android.systemui", "miui.systemui.plugin", "com.miui.freeform",
            "com.google.android.gms", "com.samsung.android.honeyboard", "com.touchtype.swiftkey",
        )

        /** Full-screen video player: the largest photo is this wide (share of the screen)... */
        const val VIDEO_MIN_WIDTH_FRAC = 0.85f
        /** ...at least this tall relative to its width (16:9 cards are 0.56)... */
        const val VIDEO_MIN_ASPECT = 0.75f
        /** ...and all photo pieces together span this share of the screen. */
        const val VIDEO_SPAN_FRAC = 0.6

        /** Auto-skip: covers must hide this share of the content area. */
        const val SKIP_COVER_FRAC = 0.5f   // 0.7 while video covers filled the whole content area (until 10 Dec 2026)
        const val SKIP_MIN_GAP_MS = 1500L
        const val SKIP_MAX_STREAK = 8
        const val SKIP_TREE_BUDGET_MS = 300L
        const val SKIP_SWIPE_MS = 220L

        /** Vertical short-video feeds where a full-screen cover means "skip this one". */
        val SHORT_VIDEO_PKGS = listOf(
            "com.instagram.android", "com.zhiliaoapp.musically", "com.ss.android.ugc",
            "com.google.android.youtube", "com.facebook.katana", "com.snapchat.android",
        )

        val VIDEO_FEED_PKGS = listOf(
            "com.instagram.android", "com.zhiliaoapp.musically", "com.ss.android.ugc",
            "com.google.android.youtube", "com.facebook.katana", "com.twitter.android",
            "com.snapchat.android", "com.reddit.frontpage",
        )

        /**
         * Banks, payments, HMOs and government: no overlay at all (tapjacking protection).
         * Kept specific (no generic "discount"/"wallet"/"payment") so shopping/coupon apps are not
         * accidentally excluded; exact Israeli packages live in [EXCLUDE_PACKAGES] below.
         */
        val EXCLUDE_KEYWORDS = listOf(
            "hapoalim", "leumi", "mizrahi", "tefahot", "discountbank", "fibi", "otsar",
            "bnhp", "paybox", "maccabi", "clalit", "meuhedet", "leumit",
            "isracard", "leumicard", "creditcard", "bankyahav", "bankmassad", "mercantile",
            "israelpost", "assuta", "ichilov", "hadassah", "rambam",
        )

        /** System screens and exact Israeli banking/credit/HMO/government/security apps: no overlay at all. Lower case only. */
        val EXCLUDE_PACKAGES = setOf(
            // System / Play / permissions
            "com.android.settings", "com.android.vending", "com.google.android.packageinstaller",
            "com.android.packageinstaller", "com.android.permissioncontroller",
            "com.google.android.permissioncontroller",
            // Israeli banks & digital banks
            "com.ideomobile.hapoalim", "com.bankhapoalim.bit", "com.leumi.leumiwallet",
            "il.co.leumi.mobile", "com.mizrahi.tefahot", "il.co.mizrahi.tefahot",
            "com.ideomobile.discount", "il.co.discountbank.mobile", "com.fibi.mobile",
            "il.co.fibi.mobile", "com.otsar.mobile", "com.pepper.bank", "com.pepper.pay", "il.co.onezero.mobile",
            "com.bankyahav.mobile", "il.co.bankmassad.mobile", "il.co.mercantile.mobile",
            "il.co.ubi.mobile", "com.unionbank.il", "com.israelpost.bank", "il.co.israelpost.mobile",
            // Seen on the store pages (25 Dec 2026), not covered by a brand above: Pepper, ONE ZERO, esh, Yahav, Massad, Pagi,
            // U-Bank, Jerusalem, Hapoalim's trading app, Discount for businesses.
            "com.pepper.ldb", "il.co.firstdigitalbank", "com.esh.bank_il", "il.co.yahav.mobbanking", "com.masad.nativeapp",
            "com.pagi.nativeapp", "com.ubank.nativeapp", "com.bankjerusalem", "com.ideomobile.hmarket", "com.ideomobile.discountbusiness",
            // Credit cards, wallets, investments & insurance
            "com.payboxapp", "com.isracard.mobile", "com.cal.mobile", "com.max.mobile", "il.co.max.app",
            "com.leumicard.mobile", "com.isracard.hatavot", "com.bnhp.payments.paymentsapp",
            "com.google.android.apps.walletnfcrel", "com.samsung.android.spay",
            "com.onoapps.cal4u", "com.americanexpress.android", "com.paypal.android.p2pmobile", "com.paypal.merchant.client",
            "com.revolut.revolut", "com.transferwise.android", "com.payoneer.android", "com.remitly.androidapp",
            "il.co.ibi.trade", "il.co.meitav.trade", "il.co.altshuler.app", "com.harel.mobile",
            "il.co.fnx.mobile", "il.co.migdal.mobile", "il.co.menoramivt.mobile", "il.co.clalbit.mobile",
            "io.riseup.app", "com.ravkavonline.app", "com.hopon.ravpass",
            // HMOs, hospitals, emergency & government
            "com.maccabi.health", "il.co.maccabi4u", "com.clalit.mobile", "il.co.clalit.app",
            "com.meuhedet.mobile", "il.co.meuhedet", "com.leumit.mobile", "il.co.leumit",
            "il.co.sheba.app", "il.co.sheba.shebaconnect", "com.mda.mdais", "com.alert.meserhadash",
            "il.gov.mygov", "il.gov.btl", "com.govil.mygov", "com.police.civilapp", "com.myjourney",
            // Password managers & 2FA authenticators
            "com.google.android.apps.authenticator2", "com.azure.authenticator", "com.authy.authy",
            "com.1password.android", "com.x8bit.bitwarden", "com.kunzisoft.keepass.free",
            "com.dashlane", "com.lastpass.lpandroid",
        )
    }
}
