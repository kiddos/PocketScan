package app.kiddos.pocketscan.service

import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Binder
import android.os.Build
import android.os.IBinder
import android.os.SystemClock
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import androidx.core.content.ContextCompat
import app.kiddos.pocketscan.MainActivity
import app.kiddos.pocketscan.R
import app.kiddos.pocketscan.engine.DepthModelType
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.ScanArchivePackager
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanProgress
import app.kiddos.pocketscan.engine.VoxelQualityPreset
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Same-process Foreground/Bound Service that owns [NativeReconstructionEngine] and executes
 * all heavy reconstruction lifecycle operations off the Main thread so UI display stays smooth
 * and export/reprocess jobs survive Fragment/Activity lifecycle changes.
 */
class ReconstructionService : Service() {

    inner class LocalBinder : Binder() {
        fun getService(): ReconstructionService = this@ReconstructionService
    }

    private val binder = LocalBinder()

    private val engineExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "PocketScanEngineOps").apply {
            priority = (Thread.NORM_PRIORITY - 1).coerceAtLeast(Thread.MIN_PRIORITY)
        }
    }
    private val engineDispatcher = engineExecutor.asCoroutineDispatcher()
    private val serviceScope = CoroutineScope(SupervisorJob() + engineDispatcher)

    val engine: NativeReconstructionEngine = NativeReconstructionEngine()

    private val _engineState = MutableStateFlow(EngineLifecycleState.UNINITIALIZED)
    val engineState: StateFlow<EngineLifecycleState> = _engineState.asStateFlow()

    private val _scanProgress = MutableStateFlow(
        ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
    )
    val scanProgress: StateFlow<ScanProgress> = _scanProgress.asStateFlow()

    private val _jobState = MutableStateFlow<ReconstructionJobState>(ReconstructionJobState.Idle)
    val jobState: StateFlow<ReconstructionJobState> = _jobState.asStateFlow()

    private val _isScanning = MutableStateFlow(false)
    val isScanning: StateFlow<Boolean> = _isScanning.asStateFlow()

    @Volatile
    var appliedModel: DepthModelType = DepthModelType.DEPTH_ANYTHING_V2_SMALL
        private set

    @Volatile
    var appliedPreset: VoxelQualityPreset = VoxelQualityPreset.BALANCED
        private set

    @Volatile
    var isHardwareArSessionActive: Boolean = false
        private set

    @Volatile
    private var isAppInForeground: Boolean = true

    @Volatile
    private var isForegroundPromoted: Boolean = false

    @Volatile
    private var lastRecordAllKeyframes: Boolean = false

    private var boundClientCount: Int = 0
    private val isDestroyed = AtomicBoolean(false)
    private val progressThrottle = ProgressThrottle()

    override fun onCreate() {
        super.onCreate()
        createNotificationChannels()
        Log.i(TAG, "ReconstructionService created")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        // Ensure foreground promotion happens promptly when started via startForegroundService.
        val currentJob = _jobState.value
        if (currentJob is ReconstructionJobState.Running && !isForegroundPromoted) {
            promoteToForeground(currentJob.statusText)
        } else if (intent?.action == ACTION_START_FOREGROUND && !isForegroundPromoted) {
            val statusText = intent.getStringExtra(EXTRA_STATUS_TEXT) ?: "Reconstructing 3D Mesh..."
            promoteToForeground(statusText)
        }
        return START_NOT_STICKY
    }

    override fun onBind(intent: Intent?): IBinder {
        boundClientCount++
        Log.d(TAG, "Service bound (clients=$boundClientCount)")
        return binder
    }

    override fun onRebind(intent: Intent?) {
        boundClientCount++
        Log.d(TAG, "Service rebound (clients=$boundClientCount)")
        super.onRebind(intent)
    }

    override fun onUnbind(intent: Intent?): Boolean {
        boundClientCount = (boundClientCount - 1).coerceAtLeast(0)
        Log.d(TAG, "Service unbound (clients=$boundClientCount, job=${_jobState.value::class.simpleName})")
        maybeStopSelfIfIdle()
        return true
    }

    override fun onDestroy() {
        if (isDestroyed.compareAndSet(false, true)) {
            Log.i(TAG, "ReconstructionService destroying")
            demoteFromForeground()
            serviceScope.cancel()
            // Destroy native engine off the Main thread so teardown never stalls UI.
            val engineToDestroy = engine
            Thread({
                runCatching { engineToDestroy.destroy() }
                    .onFailure { Log.e(TAG, "Error destroying native engine", it) }
                engineExecutor.shutdown()
            }, "PocketScanEngineDestroy").start()
        }
        super.onDestroy()
    }

    fun setAppInForeground(inForeground: Boolean) {
        isAppInForeground = inForeground
    }

    fun isJobRunning(): Boolean = _jobState.value is ReconstructionJobState.Running

    /**
     * Called from the GL thread on each frame. Throttles updates to ~10 Hz (plus discrete
     * state transitions) before updating [scanProgress].
     */
    fun publishScanProgress(progress: ScanProgress) {
        if (progressThrottle.shouldPublish(progress, SystemClock.elapsedRealtime())) {
            _scanProgress.value = progress
        }
    }

    fun ensureInitialized(config: ScanConfig) {
        val currentState = _engineState.value
        if (currentState == EngineLifecycleState.INITIALIZING ||
            currentState == EngineLifecycleState.RECONFIGURING ||
            currentState == EngineLifecycleState.READY && engine.isInitialized
        ) {
            return
        }
        if (isJobRunning()) return

        _engineState.value = EngineLifecycleState.INITIALIZING
        serviceScope.launch {
            val ok = initEngineInternal(config)
            if (ok) {
                appliedModel = config.depthModel
                appliedPreset = config.qualityPreset
                _engineState.value = EngineLifecycleState.READY
            } else {
                _engineState.value = EngineLifecycleState.ERROR
            }
        }
    }

    fun reconfigure(config: ScanConfig, onComplete: ((Boolean) -> Unit)? = null) {
        if (isJobRunning()) {
            onComplete?.let { cb ->
                serviceScope.launch { withContext(Dispatchers.Main) { cb(false) } }
            }
            return
        }

        _isScanning.value = false
        progressThrottle.reset()
        _scanProgress.value = ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
        _engineState.value = EngineLifecycleState.RECONFIGURING

        serviceScope.launch {
            val ok = if (engine.isInitialized) {
                prepareActiveRecordingSession(config)
                val reconfigured = engine.reconfigure(
                    assetManager = applicationContext.assets,
                    cacheDir = applicationContext.cacheDir.absolutePath,
                    config = config
                )
                if (reconfigured) {
                    applyAllEngineSettings(config, captureEnabled = false)
                }
                reconfigured
            } else {
                initEngineInternal(config)
            }

            if (ok) {
                appliedModel = config.depthModel
                appliedPreset = config.qualityPreset
                _engineState.value = EngineLifecycleState.READY
            } else {
                _engineState.value = if (engine.isInitialized) {
                    EngineLifecycleState.READY
                } else {
                    EngineLifecycleState.ERROR
                }
            }
            withContext(Dispatchers.Main) {
                onComplete?.invoke(ok)
            }
        }
    }

    fun applyLiveConfig(config: ScanConfig) {
        serviceScope.launch {
            if (!engine.isInitialized) return@launch
            applyAllEngineSettings(config, captureEnabled = _isScanning.value && !isJobRunning())
        }
    }

    fun setMeshPreviewEnabled(enabled: Boolean) {
        serviceScope.launch {
            if (engine.isInitialized) {
                engine.setMeshPreviewEnabled(enabled)
            }
        }
    }

    fun setScanning(enabled: Boolean) {
        val effective = enabled && !isJobRunning()
        _isScanning.value = effective
        engine.setCaptureEnabled(effective)
    }

    fun resetVolume(onComplete: (() -> Unit)? = null) {
        _isScanning.value = false
        engine.setCaptureEnabled(false)
        progressThrottle.reset()
        _scanProgress.value = ScanProgress(
            0, 0f, 1f, 0, _scanProgress.value.trackingState
        )

        serviceScope.launch {
            if (engine.isInitialized) {
                engine.resetVolume()
                resetActiveRecordingFiles(lastRecordAllKeyframes)
                engine.setKeyframeRecordingConfig(
                    lastRecordAllKeyframes,
                    activeKeyframesDir().absolutePath
                )
                engine.setCaptureEnabled(false)
            }
            withContext(Dispatchers.Main) {
                onComplete?.invoke()
            }
        }
    }

    fun resumeArSession(activity: Activity): Boolean {
        if (!engine.isInitialized || isJobRunning()) {
            return isHardwareArSessionActive
        }
        val active = engine.onResume(applicationContext, activity)
        isHardwareArSessionActive = active
        engine.setCaptureEnabled(_isScanning.value && !isJobRunning())
        return active
    }

    fun pauseArSession() {
        engine.onPause()
    }

    fun startFinalReconstruction(
        configSnapshot: ScanConfig,
        exportOptions: MeshExportOptions,
        keyframeCountHint: Int
    ) {
        if (isJobRunning()) {
            Log.w(TAG, "startFinalReconstruction ignored: job already running")
            return
        }

        val jobId = "job_" + UUID.randomUUID().toString().take(8)
        val scanId = "scan_" + UUID.randomUUID().toString().take(8)
        val statusText = statusTextForExportMode(exportOptions.mode, isReprocess = false)

        _isScanning.value = false
        engine.setCaptureEnabled(false)
        engine.setExportOptions(exportOptions)
        engine.onPause()

        _jobState.value = ReconstructionJobState.Running(
            jobId = jobId,
            isReprocess = false,
            statusText = statusText,
            startedAtMs = System.currentTimeMillis()
        )
        startSelfAsForeground(statusText)

        val scanDir = File(applicationContext.filesDir, "scans/$scanId").apply { mkdirs() }
        val glbFile = File(scanDir, "model.glb")
        val objFile = File(scanDir, "model.obj")
        val rawMeshFile = File(scanDir, "raw_mesh.bin")

        serviceScope.launch {
            val tStart = System.nanoTime()
            Log.i(
                TAG,
                "Final reconstruction start: jobId=$jobId, scanId=$scanId, mode=${exportOptions.mode}, " +
                    "smooth=${configSnapshot.meshSmoothingMode}, kfs=$keyframeCountHint, dir=${scanDir.absolutePath}"
            )
            engine.stopDepthInferenceForReconstruction()
            val summary: MeshExportSummary = engine.extractAndExportMeshWithCache(
                outputGlbPath = glbFile.absolutePath,
                outputObjPath = objFile.absolutePath,
                rawMeshCachePath = rawMeshFile.absolutePath
            )
            val elapsedMs = (System.nanoTime() - tStart) / 1_000_000.0
            val glbExists = glbFile.exists()
            val succeeded = summary.success && glbExists

            if (succeeded) {
                NativeReconstructionEngine.flushLogFile()
                val recordedCount = engine.getRecordedKeyframeCount()
                finalizeScanArtifacts(
                    scanId = scanId,
                    scanDir = scanDir,
                    configSnapshot = configSnapshot,
                    exportOptions = exportOptions,
                    summary = summary,
                    elapsedMs = elapsedMs,
                    keyframeCountHint = keyframeCountHint,
                    recordedKeyframeCount = recordedCount
                )
                Log.i(
                    TAG,
                    "Final reconstruction done in %.1fms: jobId=$jobId, scanId=$scanId, glb=${glbFile.length()}B, " +
                        "verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, " +
                        "recordedKfs=$recordedCount".format(elapsedMs)
                )
                _jobState.value = ReconstructionJobState.Completed(
                    jobId = jobId,
                    isReprocess = false,
                    scanId = scanId,
                    summary = summary,
                    rawMeshPath = rawMeshFile.absolutePath,
                    exportOptions = exportOptions,
                    smoothingMode = configSnapshot.meshSmoothingMode,
                    consumed = false
                )
                if (!isAppInForeground) {
                    postResultNotification(
                        title = "3D Mesh Ready",
                        content = "${summary.triangleCount} triangles exported. Tap to view."
                    )
                }
            } else {
                val errMsg = summary.errorMessage.ifEmpty {
                    "Capture more keyframes before reconstructing"
                }
                Log.e(
                    TAG,
                    "Final reconstruction failed in %.1fms: jobId=$jobId, success=${summary.success}, " +
                        "glbExists=$glbExists, err=\"$errMsg\"".format(elapsedMs)
                )
                // Full engine reset so the user can start fresh after a failed export.
                val resetOk = initEngineInternal(configSnapshot)
                Log.w(TAG, "Recovery engine.init after failure: resetOk=$resetOk")
                _engineState.value = if (resetOk) EngineLifecycleState.READY else EngineLifecycleState.ERROR
                if (resetOk) {
                    appliedModel = configSnapshot.depthModel
                    appliedPreset = configSnapshot.qualityPreset
                }
                progressThrottle.reset()
                _scanProgress.value = ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
                _jobState.value = ReconstructionJobState.Failed(
                    jobId = jobId,
                    isReprocess = false,
                    errorMessage = errMsg,
                    consumed = false
                )
                if (!isAppInForeground) {
                    postResultNotification(
                        title = "Reconstruction Failed",
                        content = errMsg
                    )
                }
            }

            demoteFromForeground()
            maybeStopSelfIfIdle()
        }
    }

    fun startMeshReprocess(
        scanId: String,
        rawMeshPath: String,
        glbPath: String,
        objPath: String,
        smoothingMode: MeshSmoothingMode,
        options: MeshExportOptions
    ) {
        if (isJobRunning()) {
            Log.w(TAG, "startMeshReprocess ignored: job already running")
            return
        }

        val jobId = "reproc_" + UUID.randomUUID().toString().take(8)
        val statusText = statusTextForExportMode(options.mode, isReprocess = true)

        _jobState.value = ReconstructionJobState.Running(
            jobId = jobId,
            isReprocess = true,
            statusText = statusText,
            startedAtMs = System.currentTimeMillis()
        )
        startSelfAsForeground(statusText)

        serviceScope.launch {
            val tStart = System.nanoTime()
            Log.i(TAG, "Mesh reprocess start: jobId=$jobId, scanId=$scanId, raw=$rawMeshPath, mode=${options.mode}")
            val summary = NativeReconstructionEngine.reprocessMesh(
                rawMeshPath = rawMeshPath,
                outputGlbPath = glbPath,
                outputObjPath = objPath,
                smoothingMode = smoothingMode,
                options = options
            )
            val elapsedMs = (System.nanoTime() - tStart) / 1_000_000.0
            val glbExists = File(glbPath).exists()

            if (summary.success && glbExists) {
                Log.i(
                    TAG,
                    "Mesh reprocess done in %.1fms: jobId=$jobId, verts=${summary.vertexCount}, " +
                        "tris=${summary.triangleCount}".format(elapsedMs)
                )
                _jobState.value = ReconstructionJobState.Completed(
                    jobId = jobId,
                    isReprocess = true,
                    scanId = scanId,
                    summary = summary,
                    rawMeshPath = rawMeshPath,
                    exportOptions = options,
                    smoothingMode = smoothingMode,
                    consumed = false
                )
                if (!isAppInForeground) {
                    postResultNotification(
                        title = "Mesh Rebuild Complete",
                        content = "${summary.triangleCount} triangles ready. Tap to view."
                    )
                }
            } else {
                val errMsg = summary.errorMessage.ifEmpty { "Rebuild failed" }
                Log.w(TAG, "Mesh reprocess failed in %.1fms: jobId=$jobId, err=\"$errMsg\"".format(elapsedMs))
                _jobState.value = ReconstructionJobState.Failed(
                    jobId = jobId,
                    isReprocess = true,
                    errorMessage = errMsg,
                    consumed = false
                )
                if (!isAppInForeground) {
                    postResultNotification(
                        title = "Mesh Rebuild Failed",
                        content = errMsg
                    )
                }
            }

            demoteFromForeground()
            maybeStopSelfIfIdle()
        }
    }

    fun markJobResultConsumed(jobId: String) {
        val updated = _jobState.value.markConsumed(jobId)
        if (updated != _jobState.value) {
            _jobState.value = updated
        }
    }

    private fun initEngineInternal(config: ScanConfig): Boolean {
        prepareActiveRecordingSession(config)
        val initialized = engine.init(
            assetManager = applicationContext.assets,
            cacheDir = applicationContext.cacheDir.absolutePath,
            config = config
        )
        if (initialized) {
            applyAllEngineSettings(config, captureEnabled = false)
        } else {
            Log.e(TAG, "Failed to initialize native reconstruction engine")
        }
        return initialized
    }

    private fun applyAllEngineSettings(config: ScanConfig, captureEnabled: Boolean) {
        lastRecordAllKeyframes = config.recordAllKeyframes
        if (config.recordAllKeyframes) {
            activeKeyframesDir().mkdirs()
        }
        engine.setMaxDepthMeters(config.maxDepthMeters)
        engine.setMinDepthMeters(config.minDepthMeters)
        engine.setMaxCachedKeyframesForReintegration(config.maxCachedKeyframesForReintegration)
        engine.setPreviewMeshConfig(
            config.previewMeshMaxTriangles,
            config.previewMeshKeyframeInterval,
            config.previewMeshMinIntervalMs
        )
        engine.setMaxSpatialRefBankSize(config.maxSpatialRefBankSize)
        engine.setBaConfig(config.baSettings)
        engine.setSequentialIcpConfig(config.sequentialIcpSettings)
        engine.setExportMultiViewRefinementConfig(config.exportMultiViewRefinement)
        engine.setDepthRefinementMode(config.depthRefinementMode)
        engine.setMeshSmoothingMode(config.meshSmoothingMode)
        engine.setExportOptions(config.exportOptions)
        engine.setMeshPreviewEnabled(config.showMeshPreview)
        engine.setKeyframeRecordingConfig(
            config.recordAllKeyframes,
            activeKeyframesDir().absolutePath
        )
        engine.setCaptureEnabled(captureEnabled)
    }

    private fun activeRecordingDir(): File =
        File(applicationContext.filesDir, "scans/$ACTIVE_RECORDING_DIR_NAME")

    private fun activeKeyframesDir(): File =
        File(activeRecordingDir(), "keyframes")

    private fun activeNativeLogFile(): File =
        File(activeRecordingDir(), "native.log")

    private fun prepareActiveRecordingSession(config: ScanConfig) {
        lastRecordAllKeyframes = config.recordAllKeyframes
        resetActiveRecordingFiles(config.recordAllKeyframes)
    }

    private fun resetActiveRecordingFiles(recordKeyframes: Boolean) {
        NativeReconstructionEngine.setLogFilePath("")
        val activeDir = activeRecordingDir()
        runCatching {
            if (activeDir.exists()) {
                activeDir.deleteRecursively()
            }
            activeDir.mkdirs()
            if (recordKeyframes) {
                activeKeyframesDir().mkdirs()
            }
        }.onFailure { err ->
            Log.w(TAG, "Failed to reset active recording dir: ${err.message}")
        }
        NativeReconstructionEngine.setLogFilePath(activeNativeLogFile().absolutePath)
    }

    private fun finalizeScanArtifacts(
        scanId: String,
        scanDir: File,
        configSnapshot: ScanConfig,
        exportOptions: MeshExportOptions,
        summary: MeshExportSummary,
        elapsedMs: Double,
        keyframeCountHint: Int,
        recordedKeyframeCount: Int
    ) {
        runCatching {
            val logsDir = File(scanDir, "logs").apply { mkdirs() }
            val nativeLog = activeNativeLogFile()
            if (nativeLog.exists()) {
                nativeLog.copyTo(File(logsDir, "native.log"), overwrite = true)
            }
            ScanArchivePackager.captureLogcatSnapshot(File(logsDir, "logcat.txt"))
            ScanArchivePackager.writeScanConfigJson(
                File(logsDir, "scan_config.json"),
                configSnapshot,
                exportOptions
            )
            ScanArchivePackager.writeExportSummaryJson(
                File(logsDir, "export_summary.json"),
                scanId,
                summary,
                elapsedMs,
                keyframeCountHint,
                recordedKeyframeCount
            )

            val stagedKfs = activeKeyframesDir()
            if (stagedKfs.exists() && stagedKfs.listFiles()?.isNotEmpty() == true) {
                val destKfs = File(scanDir, "keyframes")
                if (destKfs.exists()) {
                    destKfs.deleteRecursively()
                }
                val moved = stagedKfs.renameTo(destKfs)
                if (!moved) {
                    stagedKfs.copyRecursively(destKfs, overwrite = true)
                    stagedKfs.deleteRecursively()
                }
            }

            ScanArchivePackager.pruneOldScanDirectories(
                scansRoot = File(applicationContext.filesDir, "scans"),
                keepDirNames = setOf(scanId, ACTIVE_RECORDING_DIR_NAME)
            )
        }.onFailure { err ->
            Log.w(TAG, "finalizeScanArtifacts encountered error: ${err.message}")
        }
    }

    private fun startSelfAsForeground(statusText: String) {
        val startIntent = Intent(applicationContext, ReconstructionService::class.java).apply {
            action = ACTION_START_FOREGROUND
            putExtra(EXTRA_STATUS_TEXT, statusText)
        }
        runCatching {
            ContextCompat.startForegroundService(applicationContext, startIntent)
        }.onFailure {
            Log.w(TAG, "startForegroundService failed; promoting directly", it)
        }
        promoteToForeground(statusText)
    }

    private fun promoteToForeground(statusText: String) {
        val notification = buildProgressNotification(statusText)
        runCatching {
            ServiceCompat.startForeground(
                this,
                NOTIFICATION_ID_PROGRESS,
                notification,
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
                } else {
                    0
                }
            )
            isForegroundPromoted = true
        }.onFailure {
            Log.e(TAG, "Failed to promote ReconstructionService to foreground", it)
        }
    }

    private fun demoteFromForeground() {
        if (!isForegroundPromoted) return
        isForegroundPromoted = false
        runCatching {
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        }.onFailure {
            Log.w(TAG, "Failed to stopForeground", it)
        }
    }

    private fun maybeStopSelfIfIdle() {
        if (boundClientCount <= 0 && !isJobRunning()) {
            Log.i(TAG, "Service idle and unbound; calling stopSelf()")
            stopSelf()
        }
    }

    private fun buildProgressNotification(statusText: String): Notification {
        val tapIntent = Intent(applicationContext, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val pendingIntent = PendingIntent.getActivity(
            applicationContext,
            0,
            tapIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID_PROGRESS)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle("PocketScan 3D Reconstruction")
            .setContentText(statusText)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setProgress(0, 0, true)
            .setContentIntent(pendingIntent)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .build()
    }

    private fun postResultNotification(title: String, content: String) {
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return
        val tapIntent = Intent(applicationContext, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
            putExtra(EXTRA_OPEN_COMPLETED_SCAN, true)
        }
        val pendingIntent = PendingIntent.getActivity(
            applicationContext,
            1,
            tapIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val notification = NotificationCompat.Builder(this, CHANNEL_ID_RESULT)
            .setSmallIcon(R.mipmap.ic_launcher)
            .setContentTitle(title)
            .setContentText(content)
            .setAutoCancel(true)
            .setContentIntent(pendingIntent)
            .build()

        runCatching {
            manager.notify(NOTIFICATION_ID_RESULT, notification)
        }.onFailure {
            Log.w(TAG, "Unable to post completion notification", it)
        }
    }

    private fun createNotificationChannels() {
        val manager = getSystemService(Context.NOTIFICATION_SERVICE) as? NotificationManager ?: return

        val progressChannel = NotificationChannel(
            CHANNEL_ID_PROGRESS,
            "3D Reconstruction Progress",
            NotificationManager.IMPORTANCE_LOW
        ).apply {
            description = "Shows ongoing progress while reconstructing or rebuilding a 3D mesh."
            setShowBadge(false)
        }
        manager.createNotificationChannel(progressChannel)

        val resultChannel = NotificationChannel(
            CHANNEL_ID_RESULT,
            "3D Reconstruction Results",
            NotificationManager.IMPORTANCE_DEFAULT
        ).apply {
            description = "Notifies when a background 3D mesh reconstruction completes."
        }
        manager.createNotificationChannel(resultChannel)
    }

    private fun statusTextForExportMode(mode: MeshExportMode, isReprocess: Boolean): String {
        return when (mode) {
            MeshExportMode.CUTAWAY_SOLID -> "Building Cutaway Solid Mesh..."
            MeshExportMode.SOLIDIFIED_SHELL -> "Building Solidified Shell Mesh..."
            MeshExportMode.TABLETOP_SOLID -> "Building Tabletop Solid Mesh..."
            MeshExportMode.STANDARD_TSDF -> {
                if (isReprocess) "Rebuilding Standard TSDF Mesh..."
                else "Stopping Depth & Reconstructing 3D Mesh..."
            }
        }
    }

    companion object {
        private const val TAG = "ReconstructionService"
        private const val CHANNEL_ID_PROGRESS = "pocketscan_reconstruction"
        private const val CHANNEL_ID_RESULT = "pocketscan_reconstruction_result"
        private const val NOTIFICATION_ID_PROGRESS = 2001
        private const val NOTIFICATION_ID_RESULT = 2002
        private const val ACTION_START_FOREGROUND = "app.kiddos.pocketscan.action.START_FOREGROUND"
        private const val EXTRA_STATUS_TEXT = "extra_status_text"
        private const val ACTIVE_RECORDING_DIR_NAME = "active_recording"
        const val EXTRA_OPEN_COMPLETED_SCAN = "extra_open_completed_scan"
    }
}
