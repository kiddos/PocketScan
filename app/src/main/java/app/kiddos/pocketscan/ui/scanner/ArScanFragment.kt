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
import app.kiddos.pocketscan.engine.DepthRefinementMode
import com.google.android.material.bottomsheet.BottomSheetDialog
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanProgress
import app.kiddos.pocketscan.engine.SequentialIcpSettings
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
    // Default to Depth Anything V2 Small (336px) for balanced 3D scanning
    private var scanConfig = ScanConfig(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL)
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
        setupMaxDepthSlider()
        setupScannerHints()
        setupActionButtons()
        updateScanningUi()
    }

    override fun onResume() {
        super.onResume()
        if (isReconstructing) {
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

    private fun setupMaxDepthSlider() {
        val initialProgress = ((scanConfig.maxDepthMeters - 1.0f) * 10.0f).toInt().coerceIn(0, 35)
        binding.seekMaxDepth.progress = initialProgress
        updateMaxDepthLabel(scanConfig.maxDepthMeters)

        binding.seekMaxDepth.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                if (!fromUser) return
                val maxDepth = 1.0f + progress * 0.1f
                scanConfig = scanConfig.copy(maxDepthMeters = maxDepth)
                engine.setMaxDepthMeters(maxDepth)
                updateMaxDepthLabel(maxDepth)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
    }

    private fun updateMaxDepthLabel(maxDepthMeters: Float) {
        binding.tvMaxDepth.text = String.format(
            Locale.US,
            "Max Depth: %.1f m",
            maxDepthMeters
        )
    }

    private fun setupScannerHints() {
        val ctx = context ?: return
        bindHintButtons(
            ctx,
            listOf(
                binding.btnHintQualityPreset to ParameterHints.voxelQualityPreset,
                binding.btnHintDepthModel to ParameterHints.depthModel,
                binding.btnHintMaxDepth to ParameterHints.maxIntegrationDepth,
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
            ExportMeshOptionsSheet.show(
                context = requireContext(),
                initialOptions = scanConfig.exportOptions,
                title = "Export 3D Mesh",
                confirmLabel = "Reconstruct & Export",
                onCancel = {
                    if (!isReconstructing && wasScanning && isScanning) {
                        engine.setCaptureEnabled(true)
                    }
                }
            ) { selectedOptions ->
                scanConfig = scanConfig.copy(exportOptions = selectedOptions)
                finishAndReconstructMesh(selectedOptions)
            }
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

        val depthRefinementAdapter = ArrayAdapter(
            ctx,
            android.R.layout.simple_spinner_item,
            DepthRefinementMode.entries.map { it.displayName }
        ).apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        sheet.spinnerDepthRefinementMode.adapter = depthRefinementAdapter

        val meshSmoothingAdapter = ArrayAdapter(
            ctx,
            android.R.layout.simple_spinner_item,
            MeshSmoothingMode.entries.map { it.displayName }
        ).apply { setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item) }
        sheet.spinnerMeshSmoothingMode.adapter = meshSmoothingAdapter

        var isBindingUi = false

        fun bindUi(
            s: BaSettings,
            icp: SequentialIcpSettings,
            depthMode: DepthRefinementMode,
            meshMode: MeshSmoothingMode
        ) {
            isBindingUi = true
            sheet.switchBaEnabled.isChecked = s.enabled
            sheet.switchEnableGlobalBa.isChecked = s.enableGlobalBa
            sheet.switchLockDepthShift.isChecked = s.lockDepthShift
            sheet.switchCovisLocalBa.isChecked = s.useCovisibilityLocalBa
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

            sheet.switchSeqIcpEnabled.isChecked = icp.enabled
            sheet.checkSeqIcpUseGicp.isChecked = icp.usePlaneToPlaneGicp
            sheet.checkSeqIcpRelScale.isChecked = icp.enableRelativeDepthScale
            sheet.checkSeqIcpSiftRansac.isChecked = icp.enableSiftRansac
            sheet.checkSeqIcpLoopSiftRansac.isChecked = icp.enableLoopSiftRansac
            sheet.checkSeqIcpAcRansac.isChecked = icp.useAcRansac
            sheet.seekSeqIcpSiftWeight.progress = (icp.siftReprojWeight * 2f).toInt().coerceIn(0, 12)
            sheet.tvSeqIcpSiftWeightValue.text =
                if (icp.siftReprojWeight <= 0f) "Off" else String.format(Locale.US, "%.1fx", icp.siftReprojWeight)
            sheet.seekSeqIcpMaxDist.progress = ((icp.maxCorrespondenceDistM - 0.01f) * 100f).toInt().coerceIn(0, 14)
            sheet.seekSeqIcpMaxRmse.progress = ((icp.maxRmseM - 0.002f) * 1000f).toInt().coerceIn(0, 28)
            sheet.seekSeqIcpErrorRatio.progress = ((icp.maxSameGateRmseRatio - 0.50f) * 100f).toInt().coerceIn(0, 50)
            sheet.seekSeqIcpMinInliers.progress = ((icp.minInliers - 40) / 10).coerceIn(0, 18)
            sheet.seekSeqIcpMinDofs.progress = (icp.minWellConstrainedDofs - 1).coerceIn(0, 5)
            sheet.seekSeqIcpMaxDeltaT.progress = ((icp.maxDeltaTranslationM - 0.005f) * 1000f).toInt().coerceIn(0, 45)
            sheet.seekSeqIcpMaxDeltaR.progress = ((icp.maxDeltaRotationDeg - 1.0f) * 2f).toInt().coerceIn(0, 18)
            sheet.seekSeqIcpWeight.progress = ((icp.edgeWeight - 0.5f) * 10f).toInt().coerceIn(0, 25)

            sheet.tvSeqIcpMaxDistValue.text = String.format(Locale.US, "%d cm", (icp.maxCorrespondenceDistM * 100f).toInt())
            sheet.tvSeqIcpMaxRmseValue.text = String.format(Locale.US, "%d mm", (icp.maxRmseM * 1000f).toInt())
            sheet.tvSeqIcpErrorRatioValue.text = String.format(Locale.US, "%.2fx", icp.maxSameGateRmseRatio)
            sheet.tvSeqIcpMinInliersValue.text = "${icp.minInliers}"
            sheet.tvSeqIcpMinDofsValue.text = "${icp.minWellConstrainedDofs} / 6"
            sheet.tvSeqIcpMaxDeltaTValue.text = String.format(Locale.US, "%d mm", (icp.maxDeltaTranslationM * 1000f).toInt())
            sheet.tvSeqIcpMaxDeltaRValue.text = String.format(Locale.US, "%.1f°", icp.maxDeltaRotationDeg)
            sheet.tvSeqIcpWeightValue.text = String.format(Locale.US, "%.1fx", icp.edgeWeight)

            sheet.spinnerDepthRefinementMode.setSelection(depthMode.ordinal, false)
            sheet.spinnerMeshSmoothingMode.setSelection(meshMode.ordinal, false)
            isBindingUi = false
        }

        fun readAndApplyFromUi() {
            if (isBindingUi) return
            val updatedBa = BaSettings(
                enabled = sheet.switchBaEnabled.isChecked,
                enableGlobalBa = sheet.switchEnableGlobalBa.isChecked,
                lockDepthShift = sheet.switchLockDepthShift.isChecked,
                useCovisibilityLocalBa = sheet.switchCovisLocalBa.isChecked,
                allowUnverifiedSurfacePoseDrift = scanConfig.baSettings.allowUnverifiedSurfacePoseDrift,
                maxScaleDeviation = sheet.seekMaxScaleDev.progress / 100f,
                surfaceWeightScale = 0.1f + sheet.seekSurfaceWeight.progress / 10f,
                vioPriorScale = 0.2f + sheet.seekVioPrior.progress / 10f,
                slidingWindowInterval = sheet.seekSlidingInterval.progress,
                slidingWindowSize = 4 + sheet.seekSlidingSize.progress,
                globalIterations = 5 + sheet.seekGlobalIters.progress
            )
            val updatedIcp = SequentialIcpSettings(
                enabled = sheet.switchSeqIcpEnabled.isChecked,
                usePlaneToPlaneGicp = sheet.checkSeqIcpUseGicp.isChecked,
                enableRelativeDepthScale = sheet.checkSeqIcpRelScale.isChecked,
                enableSiftRansac = sheet.checkSeqIcpSiftRansac.isChecked,
                enableLoopSiftRansac = sheet.checkSeqIcpLoopSiftRansac.isChecked,
                useAcRansac = sheet.checkSeqIcpAcRansac.isChecked,
                siftReprojWeight = sheet.seekSeqIcpSiftWeight.progress * 0.5f,
                maxCorrespondenceDistM = 0.01f + sheet.seekSeqIcpMaxDist.progress / 100f,
                maxRmseM = 0.002f + sheet.seekSeqIcpMaxRmse.progress / 1000f,
                maxSameGateRmseRatio = 0.50f + sheet.seekSeqIcpErrorRatio.progress / 100f,
                minInliers = 40 + sheet.seekSeqIcpMinInliers.progress * 10,
                minWellConstrainedDofs = 1 + sheet.seekSeqIcpMinDofs.progress,
                maxDeltaTranslationM = 0.005f + sheet.seekSeqIcpMaxDeltaT.progress / 1000f,
                maxDeltaRotationDeg = 1.0f + sheet.seekSeqIcpMaxDeltaR.progress / 2f,
                edgeWeight = 0.5f + sheet.seekSeqIcpWeight.progress / 10f
            )
            val updatedDepthMode = DepthRefinementMode.fromOrdinal(sheet.spinnerDepthRefinementMode.selectedItemPosition)
            val updatedMeshMode = MeshSmoothingMode.fromOrdinal(sheet.spinnerMeshSmoothingMode.selectedItemPosition)
            scanConfig = scanConfig.copy(
                baSettings = updatedBa,
                sequentialIcpSettings = updatedIcp,
                depthRefinementMode = updatedDepthMode,
                meshSmoothingMode = updatedMeshMode
            )
            engine.setBaConfig(updatedBa)
            engine.setSequentialIcpConfig(updatedIcp)
            engine.setDepthRefinementMode(updatedDepthMode)
            engine.setMeshSmoothingMode(updatedMeshMode)

            sheet.tvMaxScaleDevValue.text = String.format(Locale.US, "±%d%%", sheet.seekMaxScaleDev.progress)
            sheet.tvSurfaceWeightValue.text = String.format(Locale.US, "%.1fx", updatedBa.surfaceWeightScale)
            sheet.tvVioPriorValue.text = String.format(Locale.US, "%.1fx", updatedBa.vioPriorScale)
            sheet.tvSlidingIntervalValue.text =
                if (updatedBa.slidingWindowInterval <= 0) "Off" else "Every ${updatedBa.slidingWindowInterval} KFs"
            sheet.tvSlidingSizeValue.text = "${updatedBa.slidingWindowSize} KFs"
            sheet.tvGlobalItersValue.text = "${updatedBa.globalIterations}"

            sheet.tvSeqIcpSiftWeightValue.text =
                if (updatedIcp.siftReprojWeight <= 0f) "Off" else String.format(Locale.US, "%.1fx", updatedIcp.siftReprojWeight)
            sheet.tvSeqIcpMaxDistValue.text = String.format(Locale.US, "%d cm", (updatedIcp.maxCorrespondenceDistM * 100f).toInt())
            sheet.tvSeqIcpMaxRmseValue.text = String.format(Locale.US, "%d mm", (updatedIcp.maxRmseM * 1000f).toInt())
            sheet.tvSeqIcpErrorRatioValue.text = String.format(Locale.US, "%.2fx", updatedIcp.maxSameGateRmseRatio)
            sheet.tvSeqIcpMinInliersValue.text = "${updatedIcp.minInliers}"
            sheet.tvSeqIcpMinDofsValue.text = "${updatedIcp.minWellConstrainedDofs} / 6"
            sheet.tvSeqIcpMaxDeltaTValue.text = String.format(Locale.US, "%d mm", (updatedIcp.maxDeltaTranslationM * 1000f).toInt())
            sheet.tvSeqIcpMaxDeltaRValue.text = String.format(Locale.US, "%.1f°", updatedIcp.maxDeltaRotationDeg)
            sheet.tvSeqIcpWeightValue.text = String.format(Locale.US, "%.1fx", updatedIcp.edgeWeight)
        }

        bindUi(
            scanConfig.baSettings,
            scanConfig.sequentialIcpSettings,
            scanConfig.depthRefinementMode,
            scanConfig.meshSmoothingMode
        )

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
        sheet.switchCovisLocalBa.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.seekMaxScaleDev.setOnSeekBarChangeListener(seekListener)
        sheet.seekSurfaceWeight.setOnSeekBarChangeListener(seekListener)
        sheet.seekVioPrior.setOnSeekBarChangeListener(seekListener)
        sheet.seekSlidingInterval.setOnSeekBarChangeListener(seekListener)
        sheet.seekSlidingSize.setOnSeekBarChangeListener(seekListener)
        sheet.seekGlobalIters.setOnSeekBarChangeListener(seekListener)

        sheet.switchSeqIcpEnabled.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.checkSeqIcpUseGicp.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.checkSeqIcpRelScale.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.checkSeqIcpSiftRansac.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.checkSeqIcpLoopSiftRansac.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        sheet.checkSeqIcpAcRansac.setOnCheckedChangeListener { _, _ -> readAndApplyFromUi() }
        val spinnerListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                readAndApplyFromUi()
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        sheet.spinnerDepthRefinementMode.onItemSelectedListener = spinnerListener
        sheet.spinnerMeshSmoothingMode.onItemSelectedListener = spinnerListener
        sheet.seekSeqIcpSiftWeight.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMaxDist.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMaxRmse.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpErrorRatio.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMinInliers.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMinDofs.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMaxDeltaT.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpMaxDeltaR.setOnSeekBarChangeListener(seekListener)
        sheet.seekSeqIcpWeight.setOnSeekBarChangeListener(seekListener)

        sheet.btnResetBaDefaults.setOnClickListener {
            val defaultBa = BaSettings()
            val defaultIcp = SequentialIcpSettings()
            val defaultDepthMode = DepthRefinementMode.SURFACE_BEND
            val defaultMeshMode = MeshSmoothingMode.BI_LAPLACIAN
            scanConfig = scanConfig.copy(
                baSettings = defaultBa,
                sequentialIcpSettings = defaultIcp,
                depthRefinementMode = defaultDepthMode,
                meshSmoothingMode = defaultMeshMode
            )
            engine.setBaConfig(defaultBa)
            engine.setSequentialIcpConfig(defaultIcp)
            engine.setDepthRefinementMode(defaultDepthMode)
            engine.setMeshSmoothingMode(defaultMeshMode)
            bindUi(defaultBa, defaultIcp, defaultDepthMode, defaultMeshMode)
        }

        sheet.btnCloseBaSettings.setOnClickListener {
            readAndApplyFromUi()
            dialog.dismiss()
        }

        bindHintButtons(
            ctx,
            listOf(
                sheet.btnHintBaEnabled to ParameterHints.baEnabled,
                sheet.btnHintEnableGlobalBa to ParameterHints.enableGlobalBa,
                sheet.btnHintLockDepthShift to ParameterHints.lockDepthShift,
                sheet.btnHintMaxScaleDev to ParameterHints.maxScaleDeviation,
                sheet.btnHintSurfaceWeight to ParameterHints.surfaceWeightScale,
                sheet.btnHintVioPrior to ParameterHints.vioPriorScale,
                sheet.btnHintSlidingInterval to ParameterHints.slidingWindowInterval,
                sheet.btnHintSlidingSize to ParameterHints.slidingWindowSize,
                sheet.btnHintGlobalIters to ParameterHints.globalIterations,
                sheet.btnHintSeqIcpEnabled to ParameterHints.seqIcpEnabled,
                sheet.btnHintSeqIcpUseGicp to ParameterHints.seqIcpUseGicp,
                sheet.btnHintSeqIcpRelScale to ParameterHints.seqIcpRelScale,
                sheet.btnHintSeqIcpSiftRansac to ParameterHints.seqIcpSiftRansac,
                sheet.btnHintSeqIcpSiftWeight to ParameterHints.seqIcpSiftWeight,
                sheet.btnHintSeqIcpMaxDist to ParameterHints.seqIcpMaxDist,
                sheet.btnHintSeqIcpMaxRmse to ParameterHints.seqIcpMaxRmse,
                sheet.btnHintSeqIcpErrorRatio to ParameterHints.seqIcpErrorRatio,
                sheet.btnHintSeqIcpMinInliers to ParameterHints.seqIcpMinInliers,
                sheet.btnHintSeqIcpMinDofs to ParameterHints.seqIcpMinDofs,
                sheet.btnHintSeqIcpMaxDeltaT to ParameterHints.seqIcpMaxDeltaT,
                sheet.btnHintSeqIcpMaxDeltaR to ParameterHints.seqIcpMaxDeltaR,
                sheet.btnHintSeqIcpWeight to ParameterHints.seqIcpWeight
            )
        )

        dialog.show()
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

        val (bannerText, bannerColor) = when {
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
