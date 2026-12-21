package app.kiddos.pocketscan.ui.scanner

import android.Manifest
import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.graphics.Color
import android.opengl.GLSurfaceView
import android.os.Bundle
import android.view.LayoutInflater
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.SeekBar
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.core.content.ContextCompat
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import app.kiddos.pocketscan.MainActivity
import app.kiddos.pocketscan.databinding.BottomSheetBaSettingsBinding
import app.kiddos.pocketscan.databinding.FragmentArScanBinding
import app.kiddos.pocketscan.engine.BaSettings
import app.kiddos.pocketscan.engine.DepthModelType
import com.google.android.material.bottomsheet.BottomSheetDialog
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.RoiBoundingBox
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanProgress
import app.kiddos.pocketscan.engine.VoxelQualityPreset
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
    // Default to Depth Anything V2 Small (336px) for balanced 3D scanning
    private var scanConfig = ScanConfig(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL_336)
    private var overlayRenderer: ScanOverlayRenderer? = null
    private var isHardwareArSessionActive = false
    private var suppressSpinnerCallback = false
    private var isScanning = false
    private var isReconstructing = false
    private var latestKeyframeCount = 0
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

        initializeNativeEngine(scanConfig)
        setupGlSurfaceView()
        setupSpinners()
        setupRoiSlidersAndGestures()
        setupActionButtons()
        updateRoiLabel(scanConfig.roiBox)
        updateScanningUi()
    }

    override fun onResume() {
        super.onResume()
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

    override fun onDestroyView() {
        scanDotAnimator?.cancel()
        scanDotAnimator = null
        engine.destroy()
        overlayRenderer = null
        _binding = null
        super.onDestroyView()
    }

    private fun initializeNativeEngine(config: ScanConfig) {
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
        renderer.updateRoiBoundingBox(scanConfig.roiBox)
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

    private fun setupSpinners() {
        val ctx = requireContext()
        val qualityLabels = VoxelQualityPreset.entries.map { it.displayName }
        val qualityAdapter = ArrayAdapter(
            ctx,
            android.R.layout.simple_spinner_item,
            qualityLabels
        ).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerQualityPreset.adapter = qualityAdapter
        binding.spinnerQualityPreset.setSelection(scanConfig.qualityPreset.ordinal, false)

        val modelLabels = DepthModelType.entries.map { it.displayName }
        val modelAdapter = ArrayAdapter(
            ctx,
            android.R.layout.simple_spinner_item,
            modelLabels
        ).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        binding.spinnerDepthModel.adapter = modelAdapter
        binding.spinnerDepthModel.setSelection(scanConfig.depthModel.ordinal, false)

        val listener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(
                parent: AdapterView<*>?,
                view: View?,
                position: Int,
                id: Long
            ) {
                if (suppressSpinnerCallback) return
                val newPreset = VoxelQualityPreset.fromOrdinal(
                    binding.spinnerQualityPreset.selectedItemPosition
                )
                val newModel = DepthModelType.fromOrdinal(
                    binding.spinnerDepthModel.selectedItemPosition
                )
                if (newPreset != scanConfig.qualityPreset || newModel != scanConfig.depthModel) {
                    scanConfig = scanConfig.copy(
                        qualityPreset = newPreset,
                        depthModel = newModel
                    )
                    reconfigureEngineOnIo()
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }

        binding.spinnerQualityPreset.onItemSelectedListener = listener
        binding.spinnerDepthModel.onItemSelectedListener = listener

        binding.cbShowDepthPip.setOnCheckedChangeListener { _, isChecked ->
            scanConfig = scanConfig.copy(showDepthPip = isChecked)
            overlayRenderer?.setShowDepthPip(isChecked)
        }

        binding.cbShowMeshPreview.isChecked = scanConfig.showMeshPreview
        binding.cbShowMeshPreview.setOnCheckedChangeListener { _, isChecked ->
            scanConfig = scanConfig.copy(showMeshPreview = isChecked)
            overlayRenderer?.setShowMeshPreview(isChecked)
            engine.setMeshPreviewEnabled(isChecked)
        }
    }

    private fun reconfigureEngineOnIo() {
        val currentConfig = scanConfig
        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            val ctx = context ?: return@launch
            if (engine.isInitialized) {
                val ok = engine.reconfigure(ctx.assets, ctx.cacheDir.absolutePath, currentConfig)
                withContext(Dispatchers.Main) {
                    if (!ok) {
                        Toast.makeText(
                            ctx,
                            "Failed to switch depth estimation model",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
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

    @SuppressLint("ClickableViewAccessibility")
    private fun setupRoiSlidersAndGestures() {
        val seekListener = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val hx = progressToHalfExtent(binding.seekRoiX.progress)
                val hy = progressToHalfExtent(binding.seekRoiY.progress)
                val hz = progressToHalfExtent(binding.seekRoiZ.progress)
                applyUpdatedRoiBox(RoiBoundingBox.fromHalfExtents(hx, hy, hz))
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        }

        binding.seekRoiX.setOnSeekBarChangeListener(seekListener)
        binding.seekRoiY.setOnSeekBarChangeListener(seekListener)
        binding.seekRoiZ.setOnSeekBarChangeListener(seekListener)

        // Pinch-to-resize 3D ROI bounding box directly on the GLSurfaceView
        val scaleDetector = ScaleGestureDetector(
            requireContext(),
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val scaledRoi = scanConfig.roiBox.scaledUniformly(detector.scaleFactor)
                    applyUpdatedRoiBox(scaledRoi)
                    binding.seekRoiX.progress = halfExtentToProgress(0.5f * scaledRoi.widthMeters)
                    binding.seekRoiY.progress = halfExtentToProgress(0.5f * scaledRoi.heightMeters)
                    binding.seekRoiZ.progress = halfExtentToProgress(0.5f * scaledRoi.depthMeters)
                    return true
                }
            }
        )

        binding.glSurfaceView.setOnTouchListener { _, event ->
            scaleDetector.onTouchEvent(event)
            true
        }
    }

    private fun applyUpdatedRoiBox(newRoi: RoiBoundingBox) {
        scanConfig = scanConfig.copy(roiBox = newRoi)
        engine.setRoiBoundingBox(newRoi)
        overlayRenderer?.updateRoiBoundingBox(newRoi)
        updateRoiLabel(newRoi)
    }

    private fun updateRoiLabel(roi: RoiBoundingBox) {
        binding.tvRoiDimensions.text = String.format(
            Locale.US,
            "3D ROI Box: %.2fm × %.2fm × %.2fm",
            roi.widthMeters,
            roi.heightMeters,
            roi.depthMeters
        )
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
                updateScanningUi()
                viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                    engine.resetVolume()
                    engine.setCaptureEnabled(false)
                    withContext(Dispatchers.Main) {
                        if (_binding != null) {
                            binding.tvTrackingBanner.text =
                                "Scan Reset — Adjust ROI & tap Start Scan"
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
            finishAndReconstructMesh()
        }

        binding.btnBaSettings.setOnClickListener {
            showBaSettingsBottomSheet()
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

    private fun showBaSettingsBottomSheet() {
        val ctx = context ?: return
        val dialog = BottomSheetDialog(ctx)
        val sheet = BottomSheetBaSettingsBinding.inflate(layoutInflater)
        dialog.setContentView(sheet.root)

        fun bindUi(s: BaSettings) {
            sheet.switchBaEnabled.isChecked = s.enabled
            sheet.switchEnableGlobalBa.isChecked = s.enableGlobalBa
            sheet.switchLockDepthShift.isChecked = s.lockDepthShift
            sheet.seekMaxScaleDev.progress = (s.maxScaleDeviation * 100f).toInt().coerceIn(0, 60)
            sheet.seekSurfaceWeight.progress = ((s.surfaceWeightScale - 0.1f) * 10f).toInt().coerceIn(0, 29)
            sheet.seekVioPrior.progress = ((s.vioPriorScale - 0.2f) * 10f).toInt().coerceIn(0, 48)
            sheet.seekSlidingInterval.progress = s.slidingWindowInterval.coerceIn(0, 30)
            sheet.seekSlidingSize.progress = (s.slidingWindowSize - 4).coerceIn(0, 16)
            sheet.seekGlobalIters.progress = (s.globalIterations - 5).coerceIn(0, 25)

            sheet.tvMaxScaleDevValue.text = String.format(Locale.US, "±%d%%", (s.maxScaleDeviation * 100f).toInt())
            sheet.tvSurfaceWeightValue.text = String.format(Locale.US, "%.1fx", s.surfaceWeightScale)
            sheet.tvVioPriorValue.text = String.format(Locale.US, "%.1fx", s.vioPriorScale)
            sheet.tvSlidingIntervalValue.text =
                if (s.slidingWindowInterval <= 0) "Off" else "Every ${s.slidingWindowInterval} KFs"
            sheet.tvSlidingSizeValue.text = "${s.slidingWindowSize} KFs"
            sheet.tvGlobalItersValue.text = "${s.globalIterations}"
        }

        fun readAndApplyFromUi() {
            val updated = BaSettings(
                enabled = sheet.switchBaEnabled.isChecked,
                enableGlobalBa = sheet.switchEnableGlobalBa.isChecked,
                lockDepthShift = sheet.switchLockDepthShift.isChecked,
                maxScaleDeviation = sheet.seekMaxScaleDev.progress / 100f,
                surfaceWeightScale = 0.1f + sheet.seekSurfaceWeight.progress / 10f,
                vioPriorScale = 0.2f + sheet.seekVioPrior.progress / 10f,
                slidingWindowInterval = sheet.seekSlidingInterval.progress,
                slidingWindowSize = 4 + sheet.seekSlidingSize.progress,
                globalIterations = 5 + sheet.seekGlobalIters.progress
            )
            scanConfig = scanConfig.copy(baSettings = updated)
            engine.setBaConfig(updated)

            sheet.tvMaxScaleDevValue.text = String.format(Locale.US, "±%d%%", sheet.seekMaxScaleDev.progress)
            sheet.tvSurfaceWeightValue.text = String.format(Locale.US, "%.1fx", updated.surfaceWeightScale)
            sheet.tvVioPriorValue.text = String.format(Locale.US, "%.1fx", updated.vioPriorScale)
            sheet.tvSlidingIntervalValue.text =
                if (updated.slidingWindowInterval <= 0) "Off" else "Every ${updated.slidingWindowInterval} KFs"
            sheet.tvSlidingSizeValue.text = "${updated.slidingWindowSize} KFs"
            sheet.tvGlobalItersValue.text = "${updated.globalIterations}"
        }

        bindUi(scanConfig.baSettings)

        val seekListener = object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (fromUser) readAndApplyFromUi()
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        }

        sheet.switchBaEnabled.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.switchEnableGlobalBa.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.switchLockDepthShift.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.seekMaxScaleDev.setOnSeekBarChangeListener(seekListener)
        sheet.seekSurfaceWeight.setOnSeekBarChangeListener(seekListener)
        sheet.seekVioPrior.setOnSeekBarChangeListener(seekListener)
        sheet.seekSlidingInterval.setOnSeekBarChangeListener(seekListener)
        sheet.seekSlidingSize.setOnSeekBarChangeListener(seekListener)
        sheet.seekGlobalIters.setOnSeekBarChangeListener(seekListener)

        sheet.btnResetBaDefaults.setOnClickListener {
            val defaults = BaSettings()
            scanConfig = scanConfig.copy(baSettings = defaults)
            engine.setBaConfig(defaults)
            bindUi(defaults)
        }

        sheet.btnCloseBaSettings.setOnClickListener {
            readAndApplyFromUi()
            dialog.dismiss()
        }

        dialog.show()
    }

    private fun finishAndReconstructMesh() {
        if (isReconstructing || latestKeyframeCount <= 0) return
        isReconstructing = true
        isScanning = false
        // Immediately stop capturing new keyframes and reconstruct from already-captured keyframes.
        engine.setCaptureEnabled(false)
        updateScanningUi()

        binding.progressOverlay.visibility = View.VISIBLE
        binding.tvProgressStatus.text =
            "Stopping Capture & Reconstructing 3D Mesh..."
        binding.btnFinishReconstruct.isEnabled = false
        binding.btnStartResetScan.isEnabled = false

        val ctx = requireContext().applicationContext
        val scanId = "scan_" + UUID.randomUUID().toString().take(8)
        val scanDir = File(ctx.filesDir, "scans/$scanId")
        scanDir.mkdirs()
        val glbFile = File(scanDir, "model.glb")
        val objFile = File(scanDir, "model.obj")

        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            val summary: MeshExportSummary = engine.extractAndExportMesh(
                outputGlbPath = glbFile.absolutePath,
                outputObjPath = objFile.absolutePath
            )

            withContext(Dispatchers.Main) {
                isReconstructing = false
                if (_binding == null) {
                    return@withContext
                }
                binding.progressOverlay.visibility = View.GONE
                binding.btnStartResetScan.isEnabled = true
                updateScanningUi()

                if (summary.success && glbFile.exists()) {
                    (activity as? MainActivity)?.navigateToModelViewer(
                        scanId = scanId,
                        summary = summary
                    )
                } else {
                    Toast.makeText(
                        requireContext(),
                        "Reconstruction failed: ${summary.errorMessage.ifEmpty { "Capture more keyframes inside ROI box" }}",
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
            "Points: %d",
            progress.matchedSparsePoints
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
                DepthModelType.ARCORE_HARDWARE_DEPTH -> "ARCore Hardware Depth (30 FPS)"
                DepthModelType.MIDAS_V21_SMALL -> "MiDaS v2.1 (Real-Time)"
                DepthModelType.DEPTH_ANYTHING_V2_SMALL -> "Depth Anything V2 (518px)"
                DepthModelType.DEPTH_ANYTHING_V2_SMALL_336 -> "Depth Anything V2 (336px)"
                DepthModelType.DEPTH_ANYTHING_V2_SMALL_252 -> "Depth Anything V2 (252px)"
            }
        )

        val (bannerText, bannerColor) = when {
            !isScanning && progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING -> {
                "Ready — Tracking Active, tap Start Scan" to "#93C5FD"
            }
            !isScanning -> {
                "Ready — Move camera slowly, then tap Start Scan" to "#FBBF24"
            }
            progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING &&
                progress.matchedSparsePoints in 1..3 -> {
                "Scanning — Low Texture (< 4 pts), aim at textured surfaces" to "#FBBF24"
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

    private fun progressToHalfExtent(progress: Int): Float {
        // Maps [0..100] -> [0.25 m .. 3.50 m] half-extent
        return 0.25f + (progress.coerceIn(0, 100) / 100.0f) * 3.25f
    }

    private fun halfExtentToProgress(halfExtent: Float): Int {
        return (((halfExtent - 0.25f) / 3.25f) * 100.0f).toInt().coerceIn(0, 100)
    }
}
