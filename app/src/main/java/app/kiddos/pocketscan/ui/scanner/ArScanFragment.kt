package app.kiddos.pocketscan.ui.scanner

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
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
import app.kiddos.pocketscan.databinding.FragmentArScanBinding
import app.kiddos.pocketscan.engine.DepthModelType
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
    // Default to fast real-time model (MiDaS v2.1, ~15-30ms) for responsive 3D scanning
    private var scanConfig = ScanConfig(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL)
    private var overlayRenderer: ScanOverlayRenderer? = null
    private var isHardwareArSessionActive = false
    private var suppressSpinnerCallback = false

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
        }
    }

    private fun resumeEngineAndGlView() {
        val ctx = context ?: return
        val act = activity ?: return
        if (!engine.isInitialized) {
            initializeNativeEngine(scanConfig)
        }
        isHardwareArSessionActive = engine.onResume(ctx.applicationContext, act)
        overlayRenderer?.setHardwareArActive(isHardwareArSessionActive)
        // Enable automatic synthetic keyframe stream when hardware ARCore is unavailable (e.g., emulator)
        engine.setSyntheticScanEnabled(!isHardwareArSessionActive)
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
                    engine.setSyntheticScanEnabled(!isHardwareArSessionActive)
                }
            } else {
                val act = activity ?: return@launch
                initializeNativeEngine(currentConfig)
                val arActive = engine.onResume(ctx.applicationContext, act)
                withContext(Dispatchers.Main) {
                    isHardwareArSessionActive = arActive
                    overlayRenderer?.setHardwareArActive(arActive)
                    engine.setSyntheticScanEnabled(!arActive)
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
            viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
                engine.resetVolume()
                if (!isHardwareArSessionActive) {
                    engine.setSyntheticScanEnabled(true)
                } else {
                    engine.setSyntheticScanEnabled(false)
                }
                withContext(Dispatchers.Main) {
                    if (_binding != null) {
                        binding.tvTrackingBanner.text =
                            "Scan Reset — Orbit slowly around object inside ROI box"
                        Toast.makeText(
                            requireContext(),
                            "TSDF Volume Reset — Starting new 3D scan",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                }
            }
        }

        binding.btnFinishReconstruct.setOnClickListener {
            finishAndReconstructMesh()
        }
    }

    private fun finishAndReconstructMesh() {
        binding.progressOverlay.visibility = View.VISIBLE
        binding.tvProgressStatus.text =
            "Flushing Keyframes & Extracting Marching Cubes 3D Mesh..."
        binding.btnFinishReconstruct.isEnabled = false
        binding.btnStartResetScan.isEnabled = false

        val ctx = requireContext().applicationContext
        val scanId = "scan_" + UUID.randomUUID().toString().take(8)
        val scanDir = File(ctx.filesDir, "scans/$scanId")
        scanDir.mkdirs()
        val glbFile = File(scanDir, "model.glb")
        val objFile = File(scanDir, "model.obj")

        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            // If running in simulated/emulator mode and the user tapped Finish immediately
            // before enough keyframes finished integrating, wait briefly so the TSDF volume
            // contains a multi-view surface.
            if (!isHardwareArSessionActive) {
                engine.setSyntheticScanEnabled(true)
                var waitAttempts = 0
                while (waitAttempts < 25) {
                    val snap = engine.onDrawFrame(overlayRenderer?.cameraTextureId ?: 1)
                    if (snap.keyframeCount >= 3) break
                    delay(120)
                    waitAttempts++
                }
            }

            val summary: MeshExportSummary = engine.extractAndExportMesh(
                outputGlbPath = glbFile.absolutePath,
                outputObjPath = objFile.absolutePath
            )

            withContext(Dispatchers.Main) {
                if (_binding == null) return@withContext
                binding.progressOverlay.visibility = View.GONE
                binding.btnFinishReconstruct.isEnabled = true
                binding.btnStartResetScan.isEnabled = true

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
        binding.tvScaleAndConfig.text = String.format(
            Locale.US,
            "Scale: %.2fx | %s | %s",
            progress.lastScaleFactor,
            scanConfig.qualityPreset.displayName,
            when (scanConfig.depthModel) {
                DepthModelType.ARCORE_HARDWARE_DEPTH -> "ARCore Hardware Depth (30 FPS)"
                DepthModelType.MIDAS_V21_SMALL -> "MiDaS v2.1 (Real-Time)"
                DepthModelType.DEPTH_ANYTHING_V2_SMALL -> "Depth Anything V2 (Slow)"
            }
        )

        val bannerText = when {
            progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING &&
                progress.matchedSparsePoints in 1..11 -> {
                "Low Texture (< 12 pts) — Aim at textured surfaces"
            }
            progress.trackingState == ScanProgress.TRACKING_STATE_TRACKING -> {
                if (isHardwareArSessionActive) {
                    "Tracking Active — Orbit smoothly around object (>5cm or >10°)"
                } else {
                    "Tracking Active (Simulated AR Orbit) — Integrating 3D TSDF Volume"
                }
            }
            else -> {
                "Tracking Paused — Move camera slowly toward well-lit object"
            }
        }
        binding.tvTrackingBanner.text = bannerText
    }

    private fun progressToHalfExtent(progress: Int): Float {
        // Maps [0..100] -> [0.15 m .. 1.35 m] half-extent
        return 0.15f + (progress.coerceIn(0, 100) / 100.0f) * 1.20f
    }

    private fun halfExtentToProgress(halfExtent: Float): Int {
        return (((halfExtent - 0.15f) / 1.20f) * 100.0f).toInt().coerceIn(0, 100)
    }
}
