package app.kiddos.pocketscan.ui.scanner

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.util.Log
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
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanConfigRepository
import app.kiddos.pocketscan.engine.ScanProgress
import app.kiddos.pocketscan.engine.VoxelQualityPreset
import app.kiddos.pocketscan.ui.common.ExportMeshOptionsSheet
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.UUID

/**
 * Phase 5.3.2: Live 60 FPS AR 3D Scanner Fragment.
 *
 * Responsibilities:
 *  - Requests runtime `CAMERA` permission.
 *  - Initializes and manages [NativeReconstructionEngine] and [ScanOverlayRenderer].
 *  - Displays real-time HUD telemetry (`Keyframe Count`, `Depth Latency (ms)`,
 *    `Matched Sparse Points`, `Tracking State` guidance banner).
 *  - Provides pinch-to-scale gestures and X/Y/Z sliders to resize the 3D ROI bounding box.
 *  - Provides **Start / Reset Scan** and **Finish & Reconstruct** actions, exporting `.glb`
 *    and `.obj` meshes on `Dispatchers.IO` and transitioning to `ModelViewerFragment`.
 */
class ArScanFragment : Fragment() {

    private var _binding: FragmentArScanBinding? = null
    private val binding get() = _binding!!

    private val engine = NativeReconstructionEngine()
    private lateinit var configRepository: ScanConfigRepository
    private var scanConfig = ScanConfig()
    private var appliedModel: DepthModelType = scanConfig.depthModel
    private var appliedPreset: VoxelQualityPreset = scanConfig.qualityPreset
    private var overlayRenderer: ScanOverlayRenderer? = null
    private var isHardwareArSessionActive = false
    private var suppressToggleCallback = false
    private var isScanning = false
    private var isReconstructing = false
    private var latestKeyframeCount = 0
    private var memoryBudgetWarningShown = false
    private var scanDotAnimator: ObjectAnimator? = null

    private val cameraPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            resumeEngineAndGlView()
        } else {
            // Even if camera permission is denied (or on an emulator without camera),
            // allow simulated/demo scanning so the reconstruction & 3D viewer workflow works.
            Toast.makeText(
                requireContext(),
                "Camera permission denied — running in simulated 3D scan mode",
                Toast.LENGTH_SHORT
            ).show()
            resumeEngineAndGlView()
        }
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
        appliedModel = scanConfig.depthModel
        appliedPreset = scanConfig.qualityPreset

        initializeNativeEngine(scanConfig)
        setupGlSurfaceView()
        setupDisplayToggles()
        setupScannerHints()
        setupActionButtons()
        updateScanningUi()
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
            resumeEngineAndGlView()
        } else {
            cameraPermissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onPause() {
        binding.glSurfaceView.onPause()
        engine.onPause()
        super.onPause()
    }

    override fun onHiddenChanged(hidden: Boolean) {
        super.onHiddenChanged(hidden)
        if (_binding == null) return

        if (hidden) {
            engine.setCaptureEnabled(false)
            binding.glSurfaceView.onPause()
            binding.glSurfaceView.visibility = View.INVISIBLE
        } else {
            val newConfig = configRepository.config.value
            val needsReconfigure =
                newConfig.depthModel != appliedModel || newConfig.qualityPreset != appliedPreset
            scanConfig = newConfig
            syncDisplayToggles(newConfig)

            binding.glSurfaceView.visibility = View.VISIBLE
            if (!isReconstructing) {
                binding.glSurfaceView.onResume()
            }

            if (needsReconfigure) {
                isScanning = false
                latestKeyframeCount = 0
                appliedModel = newConfig.depthModel
                appliedPreset = newConfig.qualityPreset
                engine.setCaptureEnabled(false)
                updateScanningUi()
                reconfigureEngineOnIo()
            } else {
                applyLiveConfig(newConfig)
                engine.setCaptureEnabled(isScanning && !isReconstructing)
            }
        }
    }

    override fun onDestroyView() {
        scanDotAnimator?.cancel()
        scanDotAnimator = null
        engine.destroy()
        overlayRenderer = null
        _binding = null
        super.onDestroyView()
    }

    private fun initializeNativeEngine(config: ScanConfig) {
        memoryBudgetWarningShown = false
        val ctx = requireContext()
        val initialized = engine.init(
            assetManager = ctx.assets,
            cacheDir = ctx.cacheDir.absolutePath,
            config = config
        )
        if (!initialized) {
            Toast.makeText(
                ctx,
                "Failed to initialize native reconstruction engine",
                Toast.LENGTH_LONG
            ).show()
        } else {
            engine.setMeshPreviewEnabled(config.showMeshPreview)
            engine.setCaptureEnabled(isScanning && !isReconstructing)
            engine.setBaConfig(config.baSettings)
            engine.setSequentialIcpConfig(config.sequentialIcpSettings)
            engine.setDepthRefinementMode(config.depthRefinementMode)
            engine.setMeshSmoothingMode(config.meshSmoothingMode)
        }
    }

    private fun resumeEngineAndGlView() {
        val ctx = context ?: return
        val act = activity ?: return
        if (!engine.isInitialized) {
            initializeNativeEngine(scanConfig)
        }
        isHardwareArSessionActive = engine.onResume(ctx.applicationContext, act)
        engine.setCaptureEnabled(isScanning && !isReconstructing)
        overlayRenderer?.setHardwareArActive(isHardwareArSessionActive)
        binding.glSurfaceView.onResume()
    }

    private fun setupGlSurfaceView() {
        val renderer = ScanOverlayRenderer(
            engine = engine,
            displayRotationProvider = {
                activity?.display?.rotation ?: Surface.ROTATION_0
            },
            onProgressUpdated = { progress ->
                activity?.runOnUiThread {
                    if (_binding != null) {
                        updateHudTelemetry(progress)
                    }
                }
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
            engine.setMeshPreviewEnabled(isChecked)
        }
    }

    private fun syncDisplayToggles(config: ScanConfig) {
        suppressToggleCallback = true
        binding.cbShowDepthPip.isChecked = config.showDepthPip
        binding.cbShowMeshPreview.isChecked = config.showMeshPreview
        overlayRenderer?.setShowDepthPip(config.showDepthPip)
        overlayRenderer?.setShowMeshPreview(config.showMeshPreview)
        suppressToggleCallback = false
    }

    private fun applyLiveConfig(config: ScanConfig) {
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
        overlayRenderer?.setShowDepthPip(config.showDepthPip)
        overlayRenderer?.setShowMeshPreview(config.showMeshPreview)
    }

    private fun reconfigureEngineOnIo() {
        memoryBudgetWarningShown = false
        val currentConfig = scanConfig
        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            val ctx = context ?: return@launch
            if (engine.isInitialized) {
                val ok = engine.reconfigure(ctx.assets, ctx.cacheDir.absolutePath, currentConfig)
                if (ok) {
                    engine.setDepthRefinementMode(currentConfig.depthRefinementMode)
                    engine.setMeshSmoothingMode(currentConfig.meshSmoothingMode)
                    engine.setMeshPreviewEnabled(currentConfig.showMeshPreview)
                }
                withContext(Dispatchers.Main) {
                    if (!ok) {
                        Toast.makeText(
                            ctx,
                            "Failed to switch depth estimation model",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    engine.setCaptureEnabled(isScanning && !isReconstructing)
                    overlayRenderer?.setHardwareArActive(isHardwareArSessionActive)
                }
            } else {
                val act = activity ?: return@launch
                initializeNativeEngine(currentConfig)
                val arActive = engine.onResume(ctx.applicationContext, act)
                withContext(Dispatchers.Main) {
                    isHardwareArSessionActive = arActive
                    overlayRenderer?.setHardwareArActive(arActive)
                }
            }
        }
    }

    private fun setupScannerHints() {
        val ctx = context ?: return
        bindHintButtons(
            ctx,
            listOf(
                binding.btnHintMeshPreview to ParameterHints.showMeshPreview,
                binding.btnHintDepthPip to ParameterHints.showDepthPip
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
            if (!isScanning) {
                isScanning = true
                engine.setCaptureEnabled(true)
                updateScanningUi()
            } else {
                isScanning = false
                engine.setCaptureEnabled(false)
                latestKeyframeCount = 0
                memoryBudgetWarningShown = false
                updateScanningUi()
                viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                    engine.resetVolume()
                    engine.setCaptureEnabled(false)
                    withContext(Dispatchers.Main) {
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
        }

        binding.btnFinishReconstruct.setOnClickListener {
            if (isReconstructing || latestKeyframeCount <= 0) return@setOnClickListener
            val wasScanning = isScanning
            engine.setCaptureEnabled(false)
            val latestOptions = configRepository.config.value.exportOptions
            ExportMeshOptionsSheet.show(
                context = requireContext(),
                initialOptions = latestOptions,
                title = "Export 3D Mesh",
                confirmLabel = "Reconstruct & Export",
                onCancel = {
                    if (!isReconstructing && wasScanning && isScanning) {
                        engine.setCaptureEnabled(true)
                    }
                }
            ) { selectedOptions ->
                scanConfig = configRepository.update { it.copy(exportOptions = selectedOptions) }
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
            binding.tvScanStatusBadge.text = "READY"
            binding.tvScanStatusBadge.setTextColor(Color.parseColor("#E5E7EB"))
        }

        val canReconstruct = !isReconstructing && latestKeyframeCount > 0
        binding.btnFinishReconstruct.isEnabled = canReconstruct
        binding.btnFinishReconstruct.alpha = if (canReconstruct) 1.0f else 0.5f
    }

    private fun finishAndReconstructMesh(exportOptions: MeshExportOptions = scanConfig.exportOptions) {
        if (isReconstructing || latestKeyframeCount <= 0) return
        isReconstructing = true
        isScanning = false
        // Immediately stop capturing and pause GL/ARCore so all compute focuses on reconstruction.
        engine.setCaptureEnabled(false)
        engine.setExportOptions(exportOptions)
        binding.glSurfaceView.onPause()
        engine.onPause()
        updateScanningUi()

        binding.progressOverlay.visibility = View.VISIBLE
        binding.tvProgressStatus.text = when (exportOptions.mode) {
            MeshExportMode.CUTAWAY_SOLID -> "Building Cutaway Solid Mesh..."
            MeshExportMode.SOLIDIFIED_SHELL -> "Building Solidified Shell Mesh..."
            MeshExportMode.TABLETOP_SOLID -> "Building Tabletop Solid Mesh..."
            MeshExportMode.STANDARD_TSDF -> "Stopping Depth & Reconstructing 3D Mesh..."
        }
        binding.btnFinishReconstruct.isEnabled = false
        binding.btnStartResetScan.isEnabled = false

        val ctx = requireContext().applicationContext
        val configSnapshot = scanConfig
        val scanId = "scan_" + UUID.randomUUID().toString().take(8)
        val scanDir = File(ctx.filesDir, "scans/$scanId")
        scanDir.mkdirs()
        val glbFile = File(scanDir, "model.glb")
        val objFile = File(scanDir, "model.obj")
        val rawMeshFile = File(scanDir, "raw_mesh.bin")

        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            val tStart = System.nanoTime()
            Log.i("PocketScanUI", "Finish&Reconstruct start: scanId=$scanId, mode=${exportOptions.mode}, smooth=${configSnapshot.meshSmoothingMode}, kfs=$latestKeyframeCount, dir=${scanDir.absolutePath}")
            engine.stopDepthInferenceForReconstruction()
            val summary: MeshExportSummary = engine.extractAndExportMeshWithCache(
                outputGlbPath = glbFile.absolutePath,
                outputObjPath = objFile.absolutePath,
                rawMeshCachePath = rawMeshFile.absolutePath
            )
            val elapsedMs = (System.nanoTime() - tStart) / 1_000_000.0
            val glbExists = glbFile.exists()
            val glbBytes = if (glbExists) glbFile.length() else 0L
            val objBytes = if (objFile.exists()) objFile.length() else 0L
            val rawBytes = if (rawMeshFile.exists()) rawMeshFile.length() else 0L
            val succeeded = summary.success && glbExists
            if (succeeded) {
                Log.i("PocketScanUI", "Finish&Reconstruct done in %.1fms: scanId=$scanId, glb=${glbBytes}B, obj=${objBytes}B, raw=${rawBytes}B, verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, boundary=${summary.boundaryEdgeCount}".format(elapsedMs))
            } else {
                Log.e("PocketScanUI", "Finish&Reconstruct failed in %.1fms: scanId=$scanId, success=${summary.success}, glbExists=$glbExists, glb=${glbBytes}B, obj=${objBytes}B, raw=${rawBytes}B, err=\"${summary.errorMessage}\"".format(elapsedMs))
            }
            if (!succeeded) {
                // Full engine reset so the user can start fresh after a failed export.
                val resetOk = engine.init(
                    assetManager = ctx.assets,
                    cacheDir = ctx.cacheDir.absolutePath,
                    config = configSnapshot
                )
                Log.w("PocketScanUI", "Finish&Reconstruct recovery engine.init: resetOk=$resetOk")
                if (resetOk) {
                    engine.setMeshPreviewEnabled(configSnapshot.showMeshPreview)
                    engine.setCaptureEnabled(false)
                    engine.setBaConfig(configSnapshot.baSettings)
                    engine.setSequentialIcpConfig(configSnapshot.sequentialIcpSettings)
                    engine.setExportMultiViewRefinementConfig(configSnapshot.exportMultiViewRefinement)
                    engine.setDepthRefinementMode(configSnapshot.depthRefinementMode)
                    engine.setMeshSmoothingMode(configSnapshot.meshSmoothingMode)
                }
            }

            withContext(Dispatchers.Main) {
                isReconstructing = false
                if (_binding == null) {
                    return@withContext
                }
                binding.progressOverlay.visibility = View.GONE
                binding.btnStartResetScan.isEnabled = true

                if (succeeded) {
                    updateScanningUi()
                    (activity as? MainActivity)?.navigateToModelViewer(
                        scanId = scanId,
                        summary = summary,
                        rawMeshPath = rawMeshFile.absolutePath,
                        exportOptions = exportOptions,
                        smoothingMode = configSnapshot.meshSmoothingMode
                    )
                } else {
                    latestKeyframeCount = 0
                    updateScanningUi()
                    resumeEngineAndGlView()
                    Toast.makeText(
                        requireContext(),
                        "Reconstruction failed: ${summary.errorMessage.ifEmpty { "Capture more keyframes before reconstructing" }}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    private fun updateHudTelemetry(progress: ScanProgress) {
        latestKeyframeCount = progress.keyframeCount
        if (!isReconstructing) {
            val canReconstruct = latestKeyframeCount > 0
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
                DepthModelType.DISTILL_ANY_DEPTH_SMALL -> "Distill-Any-Depth (518px)"
                DepthModelType.MOGE_2_VITS -> "MoGe-2 ViT-S (448px)"
                DepthModelType.DEPTH_PRO_2_SMALL -> "Depth Pro 2 (512px)"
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
