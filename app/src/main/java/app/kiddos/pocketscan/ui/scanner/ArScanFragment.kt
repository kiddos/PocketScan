package app.kiddos.pocketscan.ui.scanner

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.LayoutInflater
import android.view.Surface
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import app.kiddos.pocketscan.MainActivity
import app.kiddos.pocketscan.databinding.FragmentArScanBinding
import app.kiddos.pocketscan.engine.DepthModelType
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanConfigRepository
import app.kiddos.pocketscan.engine.ScanProgress
import app.kiddos.pocketscan.service.EngineLifecycleState
import app.kiddos.pocketscan.service.ReconstructionJobState
import app.kiddos.pocketscan.service.ReconstructionService
import app.kiddos.pocketscan.ui.common.ExportMeshOptionsSheet
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import java.util.Locale

/**
 * Phase 5.3.2: Live 60 FPS AR 3D Scanner Fragment.
 *
 * Responsibilities:
 *  - Requests runtime `CAMERA` permission.
 *  - Binds to [ReconstructionService] (via [MainActivity]) which owns the native
 *    reconstruction engine, background initialization, reconfiguration, and foreground
 *    mesh reconstruction/export.
 *  - Drives [ScanOverlayRenderer] and renders throttled (~10 Hz) HUD telemetry.
 *  - Shows a non-blocking reconstruction status banner during export so the user can
 *    still open Settings or background the app safely.
 */
class ArScanFragment : Fragment() {

    private var _binding: FragmentArScanBinding? = null
    private val binding get() = _binding!!

    private var service: ReconstructionService? = null
    private var serviceObserversJob: Job? = null
    private lateinit var configRepository: ScanConfigRepository
    private var scanConfig = ScanConfig()
    private var overlayRenderer: ScanOverlayRenderer? = null
    private var isHardwareArSessionActive = false
    private var suppressToggleCallback = false
    private var isScanning = false
    private var isReconstructing = false
    private var latestKeyframeCount = 0
    private var memoryBudgetWarningShown = false
    private var scanDotAnimator: ObjectAnimator? = null
    private var hasCameraPermissionOrFallback = false

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (!granted) {
            Toast.makeText(
                requireContext(),
                "Camera permission denied — running in simulated 3D scan mode",
                Toast.LENGTH_SHORT
            ).show()
        }
        hasCameraPermissionOrFallback = true
        maybeResumeEngineAndGlView()
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentArScanBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        configRepository = ScanConfigRepository.getInstance(requireContext())
        scanConfig = configRepository.config.value

        setupGlSurfaceView()
        setupDisplayToggles()
        setupScannerHints()
        setupActionButtons()
        updateScanningUi()
        observeReconstructionService()
    }

    override fun onResume() {
        super.onResume()
        if (isReconstructing || isHidden) {
            return
        }
        val ctx = context ?: return
        if (ContextCompat.checkSelfPermission(ctx, Manifest.permission.CAMERA) ==
            PackageManager.PERMISSION_GRANTED
        ) {
            hasCameraPermissionOrFallback = true
            maybeResumeEngineAndGlView()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onPause() {
        binding.glSurfaceView.onPause()
        service?.pauseArSession()
        super.onPause()
    }

    override fun onHiddenChanged(hidden: Boolean) {
        super.onHiddenChanged(hidden)
        if (_binding == null) return

        val svc = service
        if (hidden) {
            svc?.engine?.setCaptureEnabled(false)
            binding.glSurfaceView.onPause()
            binding.glSurfaceView.visibility = View.INVISIBLE
        } else {
            val newConfig = configRepository.config.value
            val needsReconfigure = svc != null &&
                (newConfig.depthModel != svc.appliedModel ||
                    newConfig.qualityPreset != svc.appliedPreset)
            scanConfig = newConfig
            syncDisplayToggles(newConfig)

            binding.glSurfaceView.visibility = View.VISIBLE
            if (!isReconstructing) {
                binding.glSurfaceView.onResume()
            }

            if (svc == null) return

            if (needsReconfigure && !isReconstructing) {
                isScanning = false
                latestKeyframeCount = 0
                memoryBudgetWarningShown = false
                updateScanningUi()
                svc.reconfigure(newConfig) { ok ->
                    if (!ok && context != null) {
                        Toast.makeText(
                            requireContext(),
                            "Failed to switch depth estimation model",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    overlayRenderer?.setHardwareArActive(svc.isHardwareArSessionActive)
                }
            } else if (!isReconstructing) {
                svc.applyLiveConfig(newConfig)
                svc.engine.setCaptureEnabled(isScanning)
            }
        }
    }

    override fun onDestroyView() {
        scanDotAnimator?.cancel()
        scanDotAnimator = null
        serviceObserversJob?.cancel()
        serviceObserversJob = null
        overlayRenderer?.attachEngine(null)
        overlayRenderer = null
        service = null
        _binding = null
        super.onDestroyView()
    }

    private fun observeReconstructionService() {
        val mainActivity = activity as? MainActivity ?: return
        viewLifecycleOwner.lifecycleScope.launch {
            mainActivity.reconstructionServiceFlow.collectLatest { boundService ->
                serviceObserversJob?.cancel()
                service = boundService
                overlayRenderer?.attachEngine(boundService?.engine)
                if (boundService == null) return@collectLatest

                // Initialize the engine asynchronously on the Service's background thread.
                if (!boundService.isJobRunning()) {
                    val currentConfig = configRepository.config.value
                    scanConfig = currentConfig
                    if (boundService.engineState.value == EngineLifecycleState.UNINITIALIZED ||
                        boundService.engineState.value == EngineLifecycleState.ERROR
                    ) {
                        boundService.ensureInitialized(currentConfig)
                    } else if (boundService.engineState.value == EngineLifecycleState.READY) {
                        boundService.applyLiveConfig(currentConfig)
                    }
                }

                serviceObserversJob = viewLifecycleOwner.lifecycleScope.launch {
                    launch {
                        boundService.engineState.collect { state ->
                            if (_binding == null) return@collect
                            when (state) {
                                EngineLifecycleState.INITIALIZING,
                                EngineLifecycleState.RECONFIGURING -> {
                                    binding.tvTrackingBanner.text =
                                        if (state == EngineLifecycleState.INITIALIZING) {
                                            "Initializing 3D reconstruction engine..."
                                        } else {
                                            "Switching depth model / quality preset..."
                                        }
                                    binding.tvTrackingBanner.setTextColor(Color.parseColor("#93C5FD"))
                                    updateScanningUi()
                                }
                                EngineLifecycleState.READY -> {
                                    if (!isReconstructing && isResumed && !isHidden) {
                                        maybeResumeEngineAndGlView()
                                    }
                                    updateScanningUi()
                                }
                                EngineLifecycleState.ERROR -> {
                                    binding.tvTrackingBanner.text =
                                        "Failed to initialize reconstruction engine"
                                    binding.tvTrackingBanner.setTextColor(Color.parseColor("#F87171"))
                                    Toast.makeText(
                                        requireContext(),
                                        "Failed to initialize native reconstruction engine",
                                        Toast.LENGTH_LONG
                                    ).show()
                                    updateScanningUi()
                                }
                                EngineLifecycleState.UNINITIALIZED -> Unit
                            }
                        }
                    }

                    launch {
                        boundService.isScanning.collect { scanning ->
                            isScanning = scanning
                            updateScanningUi()
                        }
                    }

                    launch {
                        boundService.scanProgress.collect { progress ->
                            if (_binding != null) {
                                updateHudTelemetry(progress)
                            }
                        }
                    }

                    launch {
                        boundService.jobState.collect { job ->
                            if (_binding == null) return@collect
                            handleJobState(boundService, job)
                        }
                    }
                }
            }
        }
    }

    private fun handleJobState(svc: ReconstructionService, job: ReconstructionJobState) {
        when (job) {
            is ReconstructionJobState.Running -> {
                if (!job.isReprocess) {
                    isReconstructing = true
                    binding.glSurfaceView.onPause()
                    binding.reconstructionStatusBanner.visibility = View.VISIBLE
                    binding.tvProgressStatus.text = job.statusText
                    binding.btnStartResetScan.isEnabled = false
                    binding.btnFinishReconstruct.isEnabled = false
                    binding.btnFinishReconstruct.alpha = 0.5f
                    updateScanningUi()
                }
            }
            is ReconstructionJobState.Completed -> {
                if (!job.isReprocess && !job.consumed) {
                    isReconstructing = false
                    svc.markJobResultConsumed(job.jobId)
                    binding.reconstructionStatusBanner.visibility = View.GONE
                    binding.btnStartResetScan.isEnabled = true
                    updateScanningUi()
                    (activity as? MainActivity)?.navigateToModelViewer(
                        scanId = job.scanId,
                        summary = job.summary,
                        rawMeshPath = job.rawMeshPath,
                        exportOptions = job.exportOptions,
                        smoothingMode = job.smoothingMode
                    )
                } else if (!job.isReprocess) {
                    isReconstructing = false
                    binding.reconstructionStatusBanner.visibility = View.GONE
                    binding.btnStartResetScan.isEnabled = true
                    updateScanningUi()
                }
            }
            is ReconstructionJobState.Failed -> {
                if (!job.isReprocess && !job.consumed) {
                    isReconstructing = false
                    svc.markJobResultConsumed(job.jobId)
                    binding.reconstructionStatusBanner.visibility = View.GONE
                    binding.btnStartResetScan.isEnabled = true
                    latestKeyframeCount = 0
                    memoryBudgetWarningShown = false
                    updateScanningUi()
                    maybeResumeEngineAndGlView()
                    Toast.makeText(
                        requireContext(),
                        "Reconstruction failed: ${job.errorMessage}",
                        Toast.LENGTH_LONG
                    ).show()
                } else if (!job.isReprocess) {
                    isReconstructing = false
                    binding.reconstructionStatusBanner.visibility = View.GONE
                    binding.btnStartResetScan.isEnabled = true
                    updateScanningUi()
                }
            }
            ReconstructionJobState.Idle -> {
                isReconstructing = false
                binding.reconstructionStatusBanner.visibility = View.GONE
                binding.btnStartResetScan.isEnabled = true
                updateScanningUi()
            }
        }
    }

    private fun maybeResumeEngineAndGlView() {
        val svc = service ?: return
        val act = activity ?: return
        if (!hasCameraPermissionOrFallback || isReconstructing || isHidden) return
        if (svc.engineState.value != EngineLifecycleState.READY) {
            binding.glSurfaceView.onResume()
            return
        }
        isHardwareArSessionActive = svc.resumeArSession(act)
        overlayRenderer?.setHardwareArActive(isHardwareArSessionActive)
        binding.glSurfaceView.onResume()
    }

    private fun setupGlSurfaceView() {
        val renderer = ScanOverlayRenderer(
            engine = service?.engine,
            displayRotationProvider = {
                activity?.display?.rotation ?: Surface.ROTATION_0
            },
            onProgressUpdated = { progress ->
                service?.publishScanProgress(progress)
            }
        )
        renderer.setShowDepthPip(scanConfig.showDepthPip)
        renderer.setShowMeshPreview(scanConfig.showMeshPreview)
        overlayRenderer = renderer

        binding.glSurfaceView.apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(3)
            setEGLConfigChooser(8, 8, 8, 8, 16, 0)
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
    }

    private fun setupDisplayToggles() {
        syncDisplayToggles(scanConfig)

        binding.cbShowDepthPip.setOnCheckedChangeListener { _, isChecked ->
            if (suppressToggleCallback) return@setOnCheckedChangeListener
            scanConfig = configRepository.update { it.copy(showDepthPip = isChecked) }
            overlayRenderer?.setShowDepthPip(isChecked)
        }

        binding.cbShowMeshPreview.setOnCheckedChangeListener { _, isChecked ->
            if (suppressToggleCallback) return@setOnCheckedChangeListener
            scanConfig = configRepository.update { it.copy(showMeshPreview = isChecked) }
            overlayRenderer?.setShowMeshPreview(isChecked)
            service?.setMeshPreviewEnabled(isChecked)
        }

        binding.cbRecordKeyframes.setOnCheckedChangeListener { _, isChecked ->
            if (suppressToggleCallback) return@setOnCheckedChangeListener
            scanConfig = configRepository.update { it.copy(recordAllKeyframes = isChecked) }
            service?.applyLiveConfig(scanConfig)
        }
    }

    private fun syncDisplayToggles(config: ScanConfig) {
        suppressToggleCallback = true
        binding.cbShowDepthPip.isChecked = config.showDepthPip
        binding.cbShowMeshPreview.isChecked = config.showMeshPreview
        binding.cbRecordKeyframes.isChecked = config.recordAllKeyframes
        overlayRenderer?.setShowDepthPip(config.showDepthPip)
        overlayRenderer?.setShowMeshPreview(config.showMeshPreview)
        suppressToggleCallback = false
    }

    private fun setupScannerHints() {
        val ctx = context ?: return
        bindHintButtons(
            ctx,
            listOf(
                binding.btnHintMeshPreview to ParameterHints.showMeshPreview,
                binding.btnHintDepthPip to ParameterHints.showDepthPip,
                binding.btnHintRecordKeyframes to ParameterHints.recordAllKeyframes
            )
        )
    }

    private fun bindHintButtons(ctx: android.content.Context, pairs: List<Pair<View, ParameterHint>>) {
        for ((button, hint) in pairs) {
            button.setOnClickListener {
                ParameterHints.showDialog(ctx, hint)
            }
        }
    }

    private fun setupActionButtons() {
        binding.btnStartResetScan.setOnClickListener {
            val svc = service ?: return@setOnClickListener
            if (isReconstructing || svc.engineState.value != EngineLifecycleState.READY) {
                return@setOnClickListener
            }
            if (!isScanning) {
                svc.setScanning(true)
            } else {
                latestKeyframeCount = 0
                memoryBudgetWarningShown = false
                svc.resetVolume {
                    if (_binding != null) {
                        binding.tvTrackingBanner.text =
                            "Scan Reset — Tap Start Scan when ready"
                        Toast.makeText(
                            requireContext(),
                            "TSDF Volume Reset — Tap Start Scan when ready",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            }
        }

        binding.btnFinishReconstruct.setOnClickListener {
            val svc = service ?: return@setOnClickListener
            if (isReconstructing || latestKeyframeCount <= 0) return@setOnClickListener
            val wasScanning = isScanning
            svc.engine.setCaptureEnabled(false)
            val latestOptions = configRepository.config.value.exportOptions
            ExportMeshOptionsSheet.show(
                context = requireContext(),
                initialOptions = latestOptions,
                title = "Export 3D Mesh",
                confirmLabel = "Reconstruct & Export",
                onCancel = {
                    if (!isReconstructing && wasScanning && isScanning) {
                        svc.engine.setCaptureEnabled(true)
                    }
                }
            ) { selectedOptions ->
                scanConfig = configRepository.update { it.copy(exportOptions = selectedOptions) }
                (activity as? MainActivity)?.requestNotificationPermissionIfNeeded()
                finishAndReconstructMesh(selectedOptions)
            }
        }

        binding.btnSettings.setOnClickListener {
            (activity as? MainActivity)?.navigateToSettings(
                hasActiveKeyframes = latestKeyframeCount > 0
            )
        }
    }

    private fun updateScanningUi() {
        if (_binding == null) return
        val engineReady = service?.engineState?.value == EngineLifecycleState.READY

        if (isScanning) {
            binding.btnStartResetScan.text = "Reset Scan"
            binding.btnStartResetScan.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#DC2626"))

            binding.layoutScanStatusBadge.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#065F46"))
            binding.viewScanStatusDot.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#34D399"))
            binding.tvScanStatusBadge.text = "SCANNING"
            binding.tvScanStatusBadge.setTextColor(Color.parseColor("#ECFDF5"))

            if (scanDotAnimator == null) {
                scanDotAnimator = ObjectAnimator.ofFloat(
                    binding.viewScanStatusDot,
                    View.ALPHA,
                    1.0f,
                    0.25f
                ).apply {
                    duration = 600L
                    repeatMode = ValueAnimator.REVERSE
                    repeatCount = ValueAnimator.INFINITE
                    start()
                }
            }
        } else {
            scanDotAnimator?.cancel()
            scanDotAnimator = null
            binding.viewScanStatusDot.alpha = 1.0f

            binding.btnStartResetScan.text = "Start Scan"
            binding.btnStartResetScan.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#2563EB"))

            binding.layoutScanStatusBadge.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#374151"))
            binding.viewScanStatusDot.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#9CA3AF"))
            binding.tvScanStatusBadge.text = if (isReconstructing) "BUILDING" else "READY"
            binding.tvScanStatusBadge.setTextColor(Color.parseColor("#E5E7EB"))
        }

        binding.btnStartResetScan.isEnabled = engineReady && !isReconstructing
        binding.btnStartResetScan.alpha = if (binding.btnStartResetScan.isEnabled) 1.0f else 0.5f

        val canReconstruct = engineReady && !isReconstructing && latestKeyframeCount > 0
        binding.btnFinishReconstruct.isEnabled = canReconstruct
        binding.btnFinishReconstruct.alpha = if (canReconstruct) 1.0f else 0.5f
    }

    private fun finishAndReconstructMesh(exportOptions: MeshExportOptions = scanConfig.exportOptions) {
        val svc = service ?: return
        if (isReconstructing || latestKeyframeCount <= 0) return
        binding.glSurfaceView.onPause()
        svc.startFinalReconstruction(
            configSnapshot = scanConfig,
            exportOptions = exportOptions,
            keyframeCountHint = latestKeyframeCount
        )
    }

    private fun updateHudTelemetry(progress: ScanProgress) {
        latestKeyframeCount = progress.keyframeCount
        val engineReady = service?.engineState?.value == EngineLifecycleState.READY
        if (!isReconstructing) {
            val canReconstruct = engineReady && latestKeyframeCount > 0
            binding.btnFinishReconstruct.isEnabled = canReconstruct
            binding.btnFinishReconstruct.alpha = if (canReconstruct) 1.0f else 0.5f
        }

        binding.tvKeyframeCount.text = String.format(
            Locale.US,
            "Keyframes: %d",
            progress.keyframeCount
        )
        binding.tvDepthLatency.text = String.format(
            Locale.US,
            "Depth: %.1f ms",
            progress.lastInferenceMs
        )
        binding.tvSparsePoints.text = String.format(
            Locale.US,
            "AR: %d | SIFT: %d",
            progress.liveArcorePoints,
            progress.liveSiftPoints
        )
        binding.tvCameraPos.text = String.format(
            Locale.US,
            "Pos: (%.2f, %.2f, %.2f)m",
            progress.posX,
            progress.posY,
            progress.posZ
        )
        binding.tvPosTransition.text = String.format(
            Locale.US,
            "ΔPos: (%.2f, %.2f, %.2f) |Δ|: %.2fm",
            progress.transX,
            progress.transY,
            progress.transZ,
            progress.transDistance
        )
        val scaleStr = if (progress.lastScaleFactor in 0.00001f..0.05f) {
            String.format(Locale.US, "Scale: %.4fx", progress.lastScaleFactor)
        } else {
            String.format(Locale.US, "Scale: %.2fx", progress.lastScaleFactor)
        }
        binding.tvScaleAndConfig.text = String.format(
            Locale.US,
            "%s | %s | %s",
            scaleStr,
            scanConfig.qualityPreset.displayName,
            when (scanConfig.depthModel) {
                DepthModelType.DEPTH_ANYTHING_V2_SMALL -> "Depth Anything V2 (518px)"
                DepthModelType.MOGE_2_VITS -> "MoGe-2 ViT-S (448px)"
                DepthModelType.DEPTH_ANYTHING_3_SMALL -> "Depth Anything 3 (504px)"
                DepthModelType.ARCORE_HARDWARE_DEPTH -> "ARCore Hardware Depth (30 FPS)"
            }
        )

        val rssStr = if (progress.processRssMb >= 1024f) {
            String.format(Locale.US, "%.2f GB", progress.processRssMb / 1024f)
        } else {
            String.format(Locale.US, "%.0f MB", progress.processRssMb)
        }
        val usageRatio = if (progress.tsdfMemoryLimitMb > 0f) {
            binding.tvMemoryUsage.text = String.format(
                Locale.US,
                "TSDF: %.0f/%.0f MB | RSS: %s",
                progress.tsdfMemoryMb,
                progress.tsdfMemoryLimitMb,
                rssStr
            )
            (progress.tsdfMemoryMb / progress.tsdfMemoryLimitMb).coerceIn(0f, 1f)
        } else {
            binding.tvMemoryUsage.text = String.format(
                Locale.US,
                "TSDF: %.0f MB | RSS: %s",
                progress.tsdfMemoryMb,
                rssStr
            )
            0f
        }
        binding.pbTsdfMemory.visibility = View.VISIBLE
        binding.pbTsdfMemory.progress = (usageRatio * 100f).toInt()
        val (barColor, memTextColor) = when {
            progress.tsdfMemoryBudgetReached || usageRatio >= 0.90f -> "#F87171" to "#F87171"
            usageRatio >= 0.75f -> "#FBBF24" to "#FBBF24"
            else -> "#34D399" to "#D1D5DB"
        }
        binding.pbTsdfMemory.progressTintList =
            ColorStateList.valueOf(Color.parseColor(barColor))
        binding.tvMemoryUsage.setTextColor(Color.parseColor(memTextColor))

        if (progress.tsdfMemoryBudgetReached && !memoryBudgetWarningShown) {
            memoryBudgetWarningShown = true
            context?.let { ctx ->
                Toast.makeText(
                    ctx,
                    "TSDF memory cap reached — tap Finish to export or continue refining",
                    Toast.LENGTH_LONG
                ).show()
            }
        }

        if (!engineReady || isReconstructing) return

        val (bannerText, bannerColor) = when {
            isScanning && progress.tsdfMemoryBudgetReached -> {
                "Memory cap reached — Refining existing surfaces; tap Finish to export" to "#F87171"
            }
            !isScanning && progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING -> {
                "Ready — Tracking Active, tap Start Scan" to "#93C5FD"
            }
            !isScanning -> {
                "Ready — Move camera slowly, then tap Start Scan" to "#FBBF24"
            }
            progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING &&
                progress.liveArcorePoints < 4 &&
                progress.liveSiftPoints < 20 &&
                progress.matchedSparsePoints in 1..3 -> {
                "Scanning — Low Texture (< 4 AR / < 20 SIFT), aim at textured surfaces" to "#FBBF24"
            }
            progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING -> {
                val msg = if (isHardwareArSessionActive) {
                    "Scanning — Orbit smoothly around object (>3cm or >5°)"
                } else {
                    "Scanning (Simulated AR Orbit) — Integrating 3D TSDF Volume"
                }
                msg to "#34D399"
            }
            else -> {
                "Scanning Paused — Move camera slowly toward well-lit object" to "#FBBF24"
            }
        }
        binding.tvTrackingBanner.text = bannerText
        binding.tvTrackingBanner.setTextColor(Color.parseColor(bannerColor))
    }
}
