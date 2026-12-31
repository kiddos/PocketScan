package app.kiddos.pocketscan.ui.settings

import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import androidx.core.os.bundleOf
import androidx.fragment.app.Fragment
import app.kiddos.pocketscan.R
import app.kiddos.pocketscan.databinding.FragmentSettingsBinding
import app.kiddos.pocketscan.databinding.ItemSettingDropdownBinding
import app.kiddos.pocketscan.databinding.ItemSettingSliderBinding
import app.kiddos.pocketscan.databinding.ItemSettingSwitchBinding
import app.kiddos.pocketscan.engine.BaSettings
import app.kiddos.pocketscan.engine.DepthModelType
import app.kiddos.pocketscan.engine.DepthRefinementMode
import app.kiddos.pocketscan.engine.ExportMultiViewRefinementSettings
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExtractionMethod
import app.kiddos.pocketscan.engine.MeshPostProcessSettings
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.PoissonQualityPreset
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanConfigRepository
import app.kiddos.pocketscan.engine.SequentialIcpSettings
import app.kiddos.pocketscan.engine.TsdfVolumeSettings
import app.kiddos.pocketscan.engine.VoxelQualityPreset
import app.kiddos.pocketscan.ui.scanner.ParameterHint
import app.kiddos.pocketscan.ui.scanner.ParameterHints
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Full-screen dedicated Settings page organized into 7 horizontal chip-filtered
 * functional groups, persisted via [ScanConfigRepository].
 */
class SettingsFragment : Fragment() {

    enum class SettingsCategory(
        val label: String,
        val title: String,
        val subtitle: String
    ) {
        DEPTH_SCAN(
            label = "Depth & Scan",
            title = "Depth & Scan",
            subtitle = "Depth estimation model, voxel resolution, range & depth filtering"
        ),
        TSDF_VOLUME(
            label = "TSDF Volume",
            title = "TSDF Volume & Extraction",
            subtitle = "Online multi-view consistency filtering and adaptive extraction weights"
        ),
        DISPLAY(
            label = "Display",
            title = "Display",
            subtitle = "Live AR viewfinder overlays"
        ),
        BUNDLE_ADJUSTMENT(
            label = "Bundle Adj.",
            title = "Bundle Adjustment (g2o)",
            subtitle = "Online sliding-window and export-time global pose & scale optimization"
        ),
        SEQUENTIAL_ICP(
            label = "Seq. ICP",
            title = "Sequential & Loop ICP",
            subtitle = "Pairwise projective ICP / GICP alignment and SIFT RANSAC gates"
        ),
        MULTI_VIEW(
            label = "Multi-View",
            title = "Multi-View Refinement",
            subtitle = "Export-time all-view consistency checks and consensus depth fusion"
        ),
        MESH_EXPORT(
            label = "Mesh & Export",
            title = "Mesh & Export Defaults",
            subtitle = "Smoothing, extraction method, export mode & hole-filling defaults"
        )
    }

    private var _binding: FragmentSettingsBinding? = null
    private val binding get() = _binding!!

    private lateinit var repository: ScanConfigRepository
    private var hasActiveKeyframes: Boolean = false
    private var selectedCategory: SettingsCategory = SettingsCategory.DEPTH_SCAN
    private val chipViews = mutableMapOf<SettingsCategory, TextView>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        hasActiveKeyframes = arguments?.getBoolean(ARG_HAS_ACTIVE_KEYFRAMES, false) ?: false
        savedInstanceState?.getInt(STATE_CATEGORY)?.let { ordinal ->
            selectedCategory = SettingsCategory.entries.getOrElse(ordinal) { SettingsCategory.DEPTH_SCAN }
        }
        repository = ScanConfigRepository.getInstance(requireContext())
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentSettingsBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        binding.btnBack.setOnClickListener {
            parentFragmentManager.popBackStack()
        }

        binding.btnResetAll.setOnClickListener {
            promptResetAll()
        }

        binding.btnResetSection.setOnClickListener {
            handleResetSection()
        }

        buildCategoryChips()
        renderCategory(selectedCategory)
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putInt(STATE_CATEGORY, selectedCategory.ordinal)
    }

    override fun onDestroyView() {
        chipViews.clear()
        _binding = null
        super.onDestroyView()
    }

    private fun buildCategoryChips() {
        val ctx = requireContext()
        val density = resources.displayMetrics.density
        binding.chipContainer.removeAllViews()
        chipViews.clear()

        for (category in SettingsCategory.entries) {
            val chip = TextView(ctx).apply {
                text = category.label
                textSize = 12.5f
                setTypeface(typeface, Typeface.BOLD)
                setPadding(
                    (14 * density).toInt(),
                    (8 * density).toInt(),
                    (14 * density).toInt(),
                    (8 * density).toInt()
                )
                layoutParams = LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.WRAP_CONTENT,
                    ViewGroup.LayoutParams.WRAP_CONTENT
                ).apply {
                    marginEnd = (8 * density).toInt()
                }
                setOnClickListener {
                    if (selectedCategory != category) {
                        selectedCategory = category
                        updateChipStyles()
                        renderCategory(category)
                        binding.scrollSettingsContent.scrollTo(0, 0)
                    }
                }
            }
            chipViews[category] = chip
            binding.chipContainer.addView(chip)
        }
        updateChipStyles()
    }

    private fun updateChipStyles() {
        val density = resources.displayMetrics.density
        for ((category, chip) in chipViews) {
            val selected = category == selectedCategory
            val bg = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 18f * density
                setColor(Color.parseColor(if (selected) "#2563EB" else "#1F2937"))
            }
            chip.background = bg
            chip.setTextColor(Color.parseColor(if (selected) "#FFFFFF" else "#D1D5DB"))
        }
    }

    private fun renderCategory(category: SettingsCategory) {
        val cfg = repository.config.value
        binding.tvSectionTitle.text = category.title
        binding.tvSectionSubtitle.text = category.subtitle
        binding.bannerActiveScanWarning.visibility =
            if (hasActiveKeyframes && category == SettingsCategory.DEPTH_SCAN) View.VISIBLE else View.GONE

        binding.settingsItemsContainer.removeAllViews()

        when (category) {
            SettingsCategory.DEPTH_SCAN -> renderDepthAndScan(cfg)
            SettingsCategory.TSDF_VOLUME -> renderTsdfVolume(cfg.tsdfVolumeSettings)
            SettingsCategory.DISPLAY -> renderDisplay(cfg)
            SettingsCategory.BUNDLE_ADJUSTMENT -> renderBundleAdjustment(cfg.baSettings)
            SettingsCategory.SEQUENTIAL_ICP -> renderSequentialIcp(cfg.sequentialIcpSettings)
            SettingsCategory.MULTI_VIEW -> renderMultiView(cfg.exportMultiViewRefinement)
            SettingsCategory.MESH_EXPORT -> renderMeshAndExport(cfg)
        }
    }

    // -------------------------------------------------------------------------
    // Category 1: Depth & Scan
    // -------------------------------------------------------------------------

    private fun renderDepthAndScan(cfg: ScanConfig) {
        addDropdown(
            label = "Depth Estimation Model",
            options = DepthModelType.entries.map { it.displayName },
            selectedIndex = cfg.depthModel.ordinal,
            hint = ParameterHints.depthModel
        ) { newIndex, revert ->
            val current = repository.config.value.depthModel
            val next = DepthModelType.fromOrdinal(newIndex)
            if (next == current) return@addDropdown
            if (hasActiveKeyframes) {
                showDarkConfirmDialog(
                    title = "Reset current scan?",
                    message = "Changing the depth estimation model to ${next.displayName} will reset the captured TSDF volume when returning to the scanner.",
                    positiveLabel = "Switch & Reset",
                    onConfirm = { repository.update { it.copy(depthModel = next) } },
                    onCancel = revert
                )
            } else {
                repository.update { it.copy(depthModel = next) }
            }
        }

        addDropdown(
            label = "Voxel Quality Preset",
            options = VoxelQualityPreset.entries.map { it.displayName },
            selectedIndex = cfg.qualityPreset.ordinal,
            hint = ParameterHints.voxelQualityPreset
        ) { newIndex, revert ->
            val current = repository.config.value.qualityPreset
            val next = VoxelQualityPreset.fromOrdinal(newIndex)
            if (next == current) return@addDropdown
            if (hasActiveKeyframes) {
                showDarkConfirmDialog(
                    title = "Reset current scan?",
                    message = "Changing the voxel quality preset to ${next.displayName} will reset the captured TSDF volume when returning to the scanner.",
                    positiveLabel = "Switch & Reset",
                    onConfirm = { repository.update { it.copy(qualityPreset = next) } },
                    onCancel = revert
                )
            } else {
                repository.update { it.copy(qualityPreset = next) }
            }
        }

        addDivider()

        addSlider(
            label = "Min Integration Depth",
            maxProgress = 19,
            initialProgress = ((cfg.tsdfVolumeSettings.minIntegrationDepthM - 0.05f) / 0.05f).roundToInt().coerceIn(0, 19),
            valueColor = "#60A5FA",
            hint = ParameterHints.minIntegrationDepth,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.05f + p * 0.05f) }
        ) { p ->
            val minD = 0.05f + p * 0.05f
            repository.update {
                it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(minIntegrationDepthM = minD))
            }
        }

        addSlider(
            label = "Max Integration Depth",
            maxProgress = 50,
            initialProgress = ((cfg.maxDepthMeters - 1.0f) * 10f).roundToInt().coerceIn(0, 50),
            valueColor = "#60A5FA",
            hint = ParameterHints.maxIntegrationDepth,
            formatValue = { p -> String.format(Locale.US, "%.1f m", 1.0f + p * 0.1f) }
        ) { p ->
            repository.update { it.copy(maxDepthMeters = 1.0f + p * 0.1f) }
        }

        addDropdown(
            label = "Depth Refinement Mode",
            options = DepthRefinementMode.entries.map { it.displayName },
            selectedIndex = cfg.depthRefinementMode.ordinal,
            hint = ParameterHints.depthRefinementMode
        ) { newIndex, _ ->
            repository.update { it.copy(depthRefinementMode = DepthRefinementMode.fromOrdinal(newIndex)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 2: TSDF Volume & Extraction — 13 params
    // -------------------------------------------------------------------------

    private fun renderTsdfVolume(tsdf: TsdfVolumeSettings) {
        addSubheader("Online Multi-View Consistency")

        addSwitch(
            label = "Enable Multi-View Consistency",
            subtitle = "Reject inconsistent depth pixels before TSDF integration",
            checked = tsdf.multiViewConsistencyEnabled,
            hint = ParameterHints.tsdfMvConsistencyEnabled
        ) { v ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(multiViewConsistencyEnabled = v)) }
        }

        addSlider(
            label = "Consistency Window Size",
            maxProgress = 8,
            initialProgress = tsdf.consistencyWindowSize.coerceIn(0, 8),
            valueColor = "#60A5FA",
            hint = ParameterHints.tsdfConsistencyWindowSize,
            formatValue = { p -> if (p <= 0) "Off" else "$p KFs" }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(consistencyWindowSize = p)) }
        }

        addSlider(
            label = "Spatial Reference Bank Size",
            maxProgress = 16,
            initialProgress = (tsdf.maxSpatialRefBankSize / 4).coerceIn(0, 16),
            valueColor = "#60A5FA",
            hint = ParameterHints.tsdfMaxSpatialRefBankSize,
            formatValue = { p -> if (p <= 0) "Off" else "${p * 4} KFs" }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(maxSpatialRefBankSize = p * 4)) }
        }

        addSlider(
            label = "Max Relative Depth Diff",
            maxProgress = 23,
            initialProgress = (tsdf.maxRelativeDepthDiff * 100f - 2f).roundToInt().coerceIn(0, 23),
            valueColor = "#34D399",
            hint = ParameterHints.tsdfMaxRelDepthDiff,
            formatValue = { p -> "${2 + p}%" }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(maxRelativeDepthDiff = (2 + p) / 100f)) }
        }

        addSlider(
            label = "Far-Range Relaxation Start",
            maxProgress = 40,
            initialProgress = ((tsdf.consistencyFarDepthStartM - 0.5f) / 0.1f).roundToInt().coerceIn(0, 40),
            valueColor = "#FBBF24",
            hint = ParameterHints.tsdfFarDepthStartM,
            formatValue = { p -> String.format(Locale.US, "%.1f m", 0.5f + p * 0.1f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(consistencyFarDepthStartM = 0.5f + p * 0.1f)) }
        }

        addSlider(
            label = "Far-Range Tolerance Slope",
            maxProgress = 20,
            initialProgress = (tsdf.consistencyFarDepthSlopePerM / 0.005f).roundToInt().coerceIn(0, 20),
            valueColor = "#FBBF24",
            hint = ParameterHints.tsdfFarDepthSlopePerM,
            formatValue = { p -> String.format(Locale.US, "%.1f%%/m", p * 0.5f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(consistencyFarDepthSlopePerM = p * 0.005f)) }
        }

        addSlider(
            label = "Far-Range Max Boost",
            maxProgress = 30,
            initialProgress = (tsdf.consistencyFarDepthMaxBoost / 0.005f).roundToInt().coerceIn(0, 30),
            valueColor = "#FBBF24",
            hint = ParameterHints.tsdfFarDepthMaxBoost,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", p * 0.5f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(consistencyFarDepthMaxBoost = p * 0.005f)) }
        }

        addDivider()
        addSubheader("Adaptive Extraction Weight")

        addSlider(
            label = "Low-Keyframe Threshold",
            maxProgress = 11,
            initialProgress = ((tsdf.extractWeightLowKfThreshold - 5) / 5).coerceIn(0, 11),
            valueColor = "#E0E7FF",
            hint = ParameterHints.tsdfExtractWeightLowKfThreshold,
            formatValue = { p -> "${5 + p * 5} KFs" }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightLowKfThreshold = 5 + p * 5)) }
        }

        addSlider(
            label = "Mid-Keyframe Threshold",
            maxProgress = 26,
            initialProgress = ((tsdf.extractWeightMidKfThreshold - 20) / 5).coerceIn(0, 26),
            valueColor = "#E0E7FF",
            hint = ParameterHints.tsdfExtractWeightMidKfThreshold,
            formatValue = { p -> "${20 + p * 5} KFs" }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightMidKfThreshold = 20 + p * 5)) }
        }

        addSlider(
            label = "Low-Keyframe Min Weight",
            maxProgress = 19,
            initialProgress = ((tsdf.extractWeightLowKf - 0.05f) / 0.05f).roundToInt().coerceIn(0, 19),
            valueColor = "#34D399",
            hint = ParameterHints.tsdfExtractWeightLowKf,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightLowKf = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "Mid-Keyframe Min Weight",
            maxProgress = 19,
            initialProgress = ((tsdf.extractWeightMidKf - 0.05f) / 0.05f).roundToInt().coerceIn(0, 19),
            valueColor = "#34D399",
            hint = ParameterHints.tsdfExtractWeightMidKf,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightMidKf = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "High-Keyframe Min Weight",
            maxProgress = 19,
            initialProgress = ((tsdf.extractWeightHighKf - 0.05f) / 0.05f).roundToInt().coerceIn(0, 19),
            valueColor = "#34D399",
            hint = ParameterHints.tsdfExtractWeightHighKf,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightHighKf = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "Large-Scene Min Weight",
            maxProgress = 19,
            initialProgress = ((tsdf.extractWeightLargeScene - 0.05f) / 0.05f).roundToInt().coerceIn(0, 19),
            valueColor = "#60A5FA",
            hint = ParameterHints.tsdfExtractWeightLargeScene,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            repository.update { it.copy(tsdfVolumeSettings = it.tsdfVolumeSettings.copy(extractWeightLargeScene = 0.05f + p * 0.05f)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 3: Display
    // -------------------------------------------------------------------------

    private fun renderDisplay(cfg: ScanConfig) {
        addSwitch(
            label = "3D Mesh Preview",
            subtitle = "Overlay live decimated mesh during scanning",
            checked = cfg.showMeshPreview,
            hint = ParameterHints.showMeshPreview
        ) { checked ->
            repository.update { it.copy(showMeshPreview = checked) }
        }

        addDivider()

        addSwitch(
            label = "Depth PiP Heatmap",
            subtitle = "Show Turbo-colored metric depth inset in viewfinder",
            checked = cfg.showDepthPip,
            hint = ParameterHints.showDepthPip
        ) { checked ->
            repository.update { it.copy(showDepthPip = checked) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 3: Bundle Adjustment (g2o) — 11 params
    // -------------------------------------------------------------------------

    private fun renderBundleAdjustment(ba: BaSettings) {
        addSwitch(
            label = "Enable g2o Bundle Adjustment",
            checked = ba.enabled,
            hint = ParameterHints.baEnabled
        ) { v -> repository.update { it.copy(baSettings = it.baSettings.copy(enabled = v)) } }

        addSwitch(
            label = "Run Global BA at Export",
            checked = ba.enableGlobalBa,
            hint = ParameterHints.enableGlobalBa
        ) { v -> repository.update { it.copy(baSettings = it.baSettings.copy(enableGlobalBa = v)) } }

        addSwitch(
            label = "Lock Depth Shift",
            subtitle = "Scale-only optimization prevents depth flattening",
            checked = ba.lockDepthShift,
            hint = ParameterHints.lockDepthShift
        ) { v -> repository.update { it.copy(baSettings = it.baSettings.copy(lockDepthShift = v)) } }

        addSwitch(
            label = "Covisibility Local BA Graph",
            subtitle = "Use BFS covisibility shell instead of recent sequence",
            checked = ba.useCovisibilityLocalBa,
            hint = ParameterHints.useCovisibilityLocalBa
        ) { v -> repository.update { it.copy(baSettings = it.baSettings.copy(useCovisibilityLocalBa = v)) } }

        addSwitch(
            label = "Allow Unverified Surface Pose Drift",
            subtitle = "Permit surface factors to move poses without verified edges",
            checked = ba.allowUnverifiedSurfacePoseDrift,
            hint = ParameterHints.allowUnverifiedSurfacePoseDrift
        ) { v -> repository.update { it.copy(baSettings = it.baSettings.copy(allowUnverifiedSurfacePoseDrift = v)) } }

        addDivider()

        addSlider(
            label = "Depth Scale Bound",
            maxProgress = 60,
            initialProgress = (ba.maxScaleDeviation * 100f).roundToInt().coerceIn(0, 60),
            valueColor = "#60A5FA",
            hint = ParameterHints.maxScaleDeviation,
            formatValue = { p -> String.format(Locale.US, "±%d%%", p) }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(maxScaleDeviation = p / 100f)) }
        }

        addSlider(
            label = "Surface Consistency Weight",
            maxProgress = 29,
            initialProgress = ((ba.surfaceWeightScale - 0.1f) * 10f).roundToInt().coerceIn(0, 29),
            valueColor = "#34D399",
            hint = ParameterHints.surfaceWeightScale,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.1f + p / 10f) }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(surfaceWeightScale = 0.1f + p / 10f)) }
        }

        addSlider(
            label = "ARCore VIO Prior Strength",
            maxProgress = 48,
            initialProgress = ((ba.vioPriorScale - 0.2f) * 10f).roundToInt().coerceIn(0, 48),
            valueColor = "#FBBF24",
            hint = ParameterHints.vioPriorScale,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.2f + p / 10f) }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(vioPriorScale = 0.2f + p / 10f)) }
        }

        addSlider(
            label = "Sliding-Window BA Interval",
            maxProgress = 30,
            initialProgress = ba.slidingWindowInterval.coerceIn(0, 30),
            valueColor = "#E0E7FF",
            hint = ParameterHints.slidingWindowInterval,
            formatValue = { p -> if (p <= 0) "Off" else "Every $p KFs" }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(slidingWindowInterval = p)) }
        }

        addSlider(
            label = "Sliding-Window Size",
            maxProgress = 16,
            initialProgress = (ba.slidingWindowSize - 4).coerceIn(0, 16),
            valueColor = "#E0E7FF",
            hint = ParameterHints.slidingWindowSize,
            formatValue = { p -> "${4 + p} KFs" }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(slidingWindowSize = 4 + p)) }
        }

        addSlider(
            label = "Global BA Iterations",
            maxProgress = 25,
            initialProgress = (ba.globalIterations - 5).coerceIn(0, 25),
            valueColor = "#E0E7FF",
            hint = ParameterHints.globalIterations,
            formatValue = { p -> "${5 + p}" }
        ) { p ->
            repository.update { it.copy(baSettings = it.baSettings.copy(globalIterations = 5 + p)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 4: Sequential & Loop ICP — 15 params
    // -------------------------------------------------------------------------

    private fun renderSequentialIcp(icp: SequentialIcpSettings) {
        addSwitch(
            label = "Enable Sequential Projective ICP",
            checked = icp.enabled,
            hint = ParameterHints.seqIcpEnabled
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enabled = v)) } }

        addSwitch(
            label = "Use Plane-to-Plane GICP",
            checked = icp.usePlaneToPlaneGicp,
            hint = ParameterHints.seqIcpUseGicp
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(usePlaneToPlaneGicp = v)) } }

        addSwitch(
            label = "Enable 7-DOF Relative Depth Scale",
            checked = icp.enableRelativeDepthScale,
            hint = ParameterHints.seqIcpRelScale
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableRelativeDepthScale = v)) } }

        addSwitch(
            label = "Enable SIFT RANSAC (Large Drift)",
            checked = icp.enableSiftRansac,
            hint = ParameterHints.seqIcpSiftRansac
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableSiftRansac = v)) } }

        addSwitch(
            label = "Enable Loop SIFT RANSAC",
            checked = icp.enableLoopSiftRansac,
            hint = ParameterHints.seqIcpLoopSiftRansac
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableLoopSiftRansac = v)) } }

        addSwitch(
            label = "Use AC-RANSAC (A-Contrario)",
            checked = icp.useAcRansac,
            hint = ParameterHints.seqIcpAcRansac
        ) { v -> repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(useAcRansac = v)) } }

        addDivider()

        addSlider(
            label = "SIFT Reprojection Weight",
            maxProgress = 20,
            initialProgress = (icp.siftReprojWeight * 2f).roundToInt().coerceIn(0, 20),
            valueColor = "#60A5FA",
            hint = ParameterHints.seqIcpSiftWeight,
            formatValue = { p -> if (p <= 0) "Off" else String.format(Locale.US, "%.1fx", p * 0.5f) }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(siftReprojWeight = p * 0.5f)) }
        }

        addSlider(
            label = "Max Correspondence Gate",
            maxProgress = 14,
            initialProgress = ((icp.maxCorrespondenceDistM - 0.01f) * 100f).roundToInt().coerceIn(0, 14),
            valueColor = "#34D399",
            hint = ParameterHints.seqIcpMaxDist,
            formatValue = { p -> "${1 + p} cm" }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxCorrespondenceDistM = 0.01f + p / 100f)) }
        }

        addSlider(
            label = "Max Accepted RMSE",
            maxProgress = 28,
            initialProgress = ((icp.maxRmseM - 0.002f) * 1000f).roundToInt().coerceIn(0, 28),
            valueColor = "#34D399",
            hint = ParameterHints.seqIcpMaxRmse,
            formatValue = { p -> "${2 + p} mm" }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxRmseM = 0.002f + p / 1000f)) }
        }

        addSlider(
            label = "Max Same-Gate Error Ratio",
            maxProgress = 50,
            initialProgress = ((icp.maxSameGateRmseRatio - 0.50f) * 100f).roundToInt().coerceIn(0, 50),
            valueColor = "#FBBF24",
            hint = ParameterHints.seqIcpErrorRatio,
            formatValue = { p -> String.format(Locale.US, "%.2fx", 0.50f + p / 100f) }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxSameGateRmseRatio = 0.50f + p / 100f)) }
        }

        addSlider(
            label = "Min Inliers",
            maxProgress = 18,
            initialProgress = ((icp.minInliers - 40) / 10).coerceIn(0, 18),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMinInliers,
            formatValue = { p -> "${40 + p * 10}" }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minInliers = 40 + p * 10)) }
        }

        addSlider(
            label = "Min Well-Constrained DOFs",
            maxProgress = 5,
            initialProgress = (icp.minWellConstrainedDofs - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMinDofs,
            formatValue = { p -> "${1 + p} / 6" }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minWellConstrainedDofs = 1 + p)) }
        }

        addSlider(
            label = "Max Translation Delta",
            maxProgress = 45,
            initialProgress = ((icp.maxDeltaTranslationM - 0.005f) * 1000f).roundToInt().coerceIn(0, 45),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMaxDeltaT,
            formatValue = { p -> "${5 + p} mm" }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxDeltaTranslationM = 0.005f + p / 1000f)) }
        }

        addSlider(
            label = "Max Rotation Delta",
            maxProgress = 18,
            initialProgress = ((icp.maxDeltaRotationDeg - 1.0f) * 2f).roundToInt().coerceIn(0, 18),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMaxDeltaR,
            formatValue = { p -> String.format(Locale.US, "%.1f°", 1.0f + p * 0.5f) }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxDeltaRotationDeg = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Refined Edge Weight",
            maxProgress = 25,
            initialProgress = ((icp.edgeWeight - 0.5f) * 10f).roundToInt().coerceIn(0, 25),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpWeight,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.5f + p / 10f) }
        ) { p ->
            repository.update { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(edgeWeight = 0.5f + p / 10f)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 5: Multi-View Refinement — 12 params
    // -------------------------------------------------------------------------

    private fun renderMultiView(mv: ExportMultiViewRefinementSettings) {
        addSwitch(
            label = "Enable Multi-View Refinement",
            checked = mv.enabled,
            hint = ParameterHints.mvEnabled
        ) { v -> repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(enabled = v)) } }

        addSwitch(
            label = "Enable Consensus Depth Fusion",
            checked = mv.enableConsensusFusion,
            hint = ParameterHints.mvEnableConsensusFusion
        ) { v -> repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(enableConsensusFusion = v)) } }

        addDivider()

        addSlider(
            label = "Max Neighbor Views",
            maxProgress = 10,
            initialProgress = (mv.maxNeighbors - 2).coerceIn(0, 10),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMaxNeighbors,
            formatValue = { p -> "${2 + p}" }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxNeighbors = 2 + p)) }
        }

        addSlider(
            label = "Min Baseline Distance",
            maxProgress = 14,
            initialProgress = ((mv.minBaselineM - 0.01f) * 100f).roundToInt().coerceIn(0, 14),
            valueColor = "#60A5FA",
            hint = ParameterHints.mvMinBaselineM,
            formatValue = { p -> "${1 + p} cm" }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minBaselineM = (1 + p) / 100f)) }
        }

        addSlider(
            label = "Max Neighbor Distance",
            maxProgress = 45,
            initialProgress = ((mv.maxNeighborDistM - 0.5f) * 10f).roundToInt().coerceIn(0, 45),
            valueColor = "#60A5FA",
            hint = ParameterHints.mvMaxNeighborDistM,
            formatValue = { p -> String.format(Locale.US, "%.1f m", 0.5f + p / 10f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxNeighborDistM = 0.5f + p / 10f)) }
        }

        addSlider(
            label = "Min Viewing Angle Cosine",
            maxProgress = 15,
            initialProgress = ((mv.minViewCos - 0.05f) * 20f).roundToInt().coerceIn(0, 15),
            valueColor = "#FBBF24",
            hint = ParameterHints.mvMinViewCos,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minViewCos = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "Free-Space Violation Tolerance",
            maxProgress = 26,
            initialProgress = ((mv.fsvRelTol - 0.02f) * 200f).roundToInt().coerceIn(0, 26),
            valueColor = "#34D399",
            hint = ParameterHints.mvFsvRelTol,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 2.0f + p * 0.5f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(fsvRelTol = 0.02f + p * 0.005f)) }
        }

        addSlider(
            label = "Depth Consistency Tolerance",
            maxProgress = 26,
            initialProgress = ((mv.consistRelTol - 0.02f) * 200f).roundToInt().coerceIn(0, 26),
            valueColor = "#34D399",
            hint = ParameterHints.mvConsistRelTol,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 2.0f + p * 0.5f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(consistRelTol = 0.02f + p * 0.005f)) }
        }

        addSlider(
            label = "Reprojection Pixel Tolerance",
            maxProgress = 10,
            initialProgress = ((mv.reprojPxTol256 - 1.0f) * 2f).roundToInt().coerceIn(0, 10),
            valueColor = "#FBBF24",
            hint = ParameterHints.mvReprojPxTol256,
            formatValue = { p -> String.format(Locale.US, "%.1f px", 1.0f + p * 0.5f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(reprojPxTol256 = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Min Free-Space Reject Views",
            maxProgress = 5,
            initialProgress = (mv.minFsvRejectViews - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMinFsvRejectViews,
            formatValue = { p -> "${1 + p}" }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minFsvRejectViews = 1 + p)) }
        }

        addSlider(
            label = "Min Unsupported Observation Views",
            maxProgress = 5,
            initialProgress = (mv.minUnsupportedObsViews - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMinUnsupportedObsViews,
            formatValue = { p -> "${1 + p}" }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minUnsupportedObsViews = 1 + p)) }
        }

        addSlider(
            label = "Max Consensus Fusion Shift",
            maxProgress = 28,
            initialProgress = ((mv.maxFusionShiftRel - 0.01f) * 200f).roundToInt().coerceIn(0, 28),
            valueColor = "#34D399",
            hint = ParameterHints.mvMaxFusionShiftRel,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 1.0f + p * 0.5f) }
        ) { p ->
            repository.update { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxFusionShiftRel = 0.01f + p * 0.005f)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 6: Mesh & Export Defaults — 13 params
    // -------------------------------------------------------------------------

    private fun renderMeshAndExport(cfg: ScanConfig) {
        val exp = cfg.exportOptions

        addDropdown(
            label = "Mesh Smoothing Mode",
            options = MeshSmoothingMode.entries.map { it.displayName },
            selectedIndex = cfg.meshSmoothingMode.ordinal,
            hint = ParameterHints.meshSmoothingMode
        ) { newIndex, _ ->
            repository.update { it.copy(meshSmoothingMode = MeshSmoothingMode.fromOrdinal(newIndex)) }
        }

        addDropdown(
            label = "Surface Extraction Method",
            options = MeshExtractionMethod.entries.map { it.displayName },
            selectedIndex = exp.extractionMethod.ordinal,
            hint = ParameterHints.extractionMethod
        ) { newIndex, _ ->
            repository.update {
                it.copy(exportOptions = it.exportOptions.copy(extractionMethod = MeshExtractionMethod.fromOrdinal(newIndex)))
            }
        }

        addDropdown(
            label = "Default Export Mode",
            options = MeshExportMode.entries.map { it.displayName },
            selectedIndex = exp.mode.ordinal,
            hint = ParameterHints.exportMode
        ) { newIndex, _ ->
            repository.update {
                it.copy(exportOptions = it.exportOptions.copy(mode = MeshExportMode.fromOrdinal(newIndex)))
            }
        }

        addDivider()
        addSubheader("Tabletop Solid (3D Print)")

        addDropdown(
            label = "Poisson Octree Quality",
            options = PoissonQualityPreset.entries.map { it.displayName },
            selectedIndex = exp.poissonQuality.ordinal,
            hint = ParameterHints.poissonQuality
        ) { newIndex, _ ->
            repository.update {
                it.copy(exportOptions = it.exportOptions.copy(poissonQuality = PoissonQualityPreset.fromOrdinal(newIndex)))
            }
        }

        addSwitch(
            label = "Auto-Remove Tabletop Plane",
            checked = exp.autoRemoveTabletop,
            hint = ParameterHints.autoRemoveTabletop
        ) { v ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(autoRemoveTabletop = v)) }
        }

        addSlider(
            label = "Base Trim Height",
            maxProgress = 40,
            initialProgress = (exp.planeCutHeightRatio * 100f).roundToInt().coerceIn(0, 40),
            valueColor = "#60A5FA",
            hint = ParameterHints.planeCutHeightRatio,
            formatValue = { p -> "$p%" }
        ) { p ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(planeCutHeightRatio = p / 100f)) }
        }

        addSwitch(
            label = "Flat Base Cut",
            checked = exp.poissonFlatBaseCut,
            hint = ParameterHints.poissonFlatBaseCut
        ) { v ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(poissonFlatBaseCut = v)) }
        }

        addDivider()
        addSubheader("Solidified Shell (Partial Scans)")

        addSlider(
            label = "Shell Thickness",
            maxProgress = 26,
            initialProgress = (exp.shellThicknessMm.roundToInt() - 4).coerceIn(0, 26),
            valueColor = "#34D399",
            hint = ParameterHints.shellThicknessMm,
            formatValue = { p -> "${4 + p} mm" }
        ) { p ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(shellThicknessMm = (4 + p).toFloat())) }
        }

        addSlider(
            label = "Shell Closing Radius",
            maxProgress = 20,
            initialProgress = exp.shellClosingRadiusMm.roundToInt().coerceIn(0, 20),
            valueColor = "#34D399",
            hint = ParameterHints.shellClosingRadiusMm,
            formatValue = { p -> "$p mm" }
        ) { p ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(shellClosingRadiusMm = p.toFloat())) }
        }

        addDivider()
        addSubheader("Cutaway Solid (Diorama)")

        addSlider(
            label = "Cutaway Padding",
            maxProgress = 80,
            initialProgress = exp.cutawayPaddingMm.roundToInt().coerceIn(0, 80),
            valueColor = "#FBBF24",
            hint = ParameterHints.cutawayPaddingMm,
            formatValue = { p -> "$p mm" }
        ) { p ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(cutawayPaddingMm = p.toFloat())) }
        }

        addSwitch(
            label = "Seal Cutaway Pinholes",
            checked = exp.cutawaySealPinholes,
            hint = ParameterHints.cutawaySealPinholes
        ) { v ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(cutawaySealPinholes = v)) }
        }

        addDivider()
        addSubheader("Standard TSDF Hole Filling")

        addSlider(
            label = "Max Hole Boundary Edges",
            maxProgress = 20,
            initialProgress = (exp.maxHoleBoundaryEdges / 50).coerceIn(0, 20),
            valueColor = "#E0E7FF",
            hint = ParameterHints.maxHoleBoundaryEdges,
            formatValue = { p -> "${p * 50}" }
        ) { p ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(maxHoleBoundaryEdges = p * 50)) }
        }

        addSwitch(
            label = "Force Watertight (Standard TSDF)",
            checked = exp.forceWatertight,
            hint = ParameterHints.forceWatertight
        ) { v ->
            repository.update { it.copy(exportOptions = it.exportOptions.copy(forceWatertight = v)) }
        }

        val pp = cfg.meshPostProcessSettings

        addDivider()
        addSubheader("Floating Island Removal")

        addSlider(
            label = "Min Island Triangles",
            maxProgress = 50,
            initialProgress = (pp.minClusterRemovalTriangles / 10).coerceIn(0, 50),
            valueColor = "#FBBF24",
            hint = ParameterHints.postProcMinClusterTriangles,
            formatValue = { p -> "${p * 10}" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(minClusterRemovalTriangles = p * 10)) }
        }

        addSlider(
            label = "Max Island Cap",
            maxProgress = 49,
            initialProgress = ((pp.maxClusterRemovalTriangles / 100) - 1).coerceIn(0, 49),
            valueColor = "#FBBF24",
            hint = ParameterHints.postProcMaxClusterTriangles,
            formatValue = { p -> String.format(Locale.US, "%,d", (1 + p) * 100) }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(maxClusterRemovalTriangles = (1 + p) * 100)) }
        }

        addSlider(
            label = "Largest-Component Divisor",
            maxProgress = 45,
            initialProgress = (pp.clusterRemovalMaxTriDivisor - 5).coerceIn(0, 45),
            valueColor = "#FBBF24",
            hint = ParameterHints.postProcClusterTriDivisor,
            formatValue = { p -> "1/${5 + p}" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(clusterRemovalMaxTriDivisor = 5 + p)) }
        }

        addDivider()
        addSubheader("Triangle Budget & Decimation")

        addSlider(
            label = "Base Max Triangles",
            maxProgress = 55,
            initialProgress = ((pp.maxMeshTriangles - 25_000) / 5_000).coerceIn(0, 55),
            valueColor = "#60A5FA",
            hint = ParameterHints.postProcMaxMeshTriangles,
            formatValue = { p -> "${25 + p * 5}k" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(maxMeshTriangles = 25_000 + p * 5_000)) }
        }

        addSwitch(
            label = "Area-Scaled Triangle Budget",
            subtitle = "Automatically raise triangle budget on large rooms",
            checked = pp.enableAreaScaledTriangleBudget,
            hint = ParameterHints.postProcEnableAreaScaledBudget
        ) { v ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(enableAreaScaledTriangleBudget = v)) }
        }

        addSlider(
            label = "Area Scale Start",
            maxProgress = 19,
            initialProgress = (pp.areaScaleMinM2.roundToInt() - 1).coerceIn(0, 19),
            valueColor = "#34D399",
            hint = ParameterHints.postProcAreaScaleMinM2,
            formatValue = { p -> "${1 + p} m²" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(areaScaleMinM2 = (1 + p).toFloat())) }
        }

        addSlider(
            label = "Area Scale Full",
            maxProgress = 55,
            initialProgress = (pp.areaScaleMaxM2.roundToInt() - 5).coerceIn(0, 55),
            valueColor = "#34D399",
            hint = ParameterHints.postProcAreaScaleMaxM2,
            formatValue = { p -> "${5 + p} m²" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(areaScaleMaxM2 = (5 + p).toFloat())) }
        }

        addSlider(
            label = "Max Area-Scaled Triangles",
            maxProgress = 40,
            initialProgress = ((pp.maxAreaScaledTriangles - 100_000) / 10_000).coerceIn(0, 40),
            valueColor = "#60A5FA",
            hint = ParameterHints.postProcMaxAreaScaledTriangles,
            formatValue = { p -> "${100 + p * 10}k" }
        ) { p ->
            repository.update { it.copy(meshPostProcessSettings = it.meshPostProcessSettings.copy(maxAreaScaledTriangles = 100_000 + p * 10_000)) }
        }
    }

    // -------------------------------------------------------------------------
    // Reset Actions
    // -------------------------------------------------------------------------

    private fun handleResetSection() {
        val defaults = ScanConfig()
        val current = repository.config.value

        when (selectedCategory) {
            SettingsCategory.DEPTH_SCAN -> {
                val resetsScan = hasActiveKeyframes &&
                    (current.depthModel != defaults.depthModel || current.qualityPreset != defaults.qualityPreset)
                val applyReset = {
                    repository.update {
                        it.copy(
                            depthModel = defaults.depthModel,
                            qualityPreset = defaults.qualityPreset,
                            maxDepthMeters = defaults.maxDepthMeters,
                            depthRefinementMode = defaults.depthRefinementMode,
                            tsdfVolumeSettings = it.tsdfVolumeSettings.copy(
                                minIntegrationDepthM = defaults.tsdfVolumeSettings.minIntegrationDepthM
                            )
                        )
                    }
                    renderCategory(selectedCategory)
                }
                if (resetsScan) {
                    showDarkConfirmDialog(
                        title = "Reset Depth & Scan?",
                        message = "Resetting Depth Model or Voxel Quality Preset to defaults will reset the captured TSDF volume when returning to the scanner.",
                        positiveLabel = "Reset Section",
                        onConfirm = applyReset
                    )
                } else {
                    applyReset()
                }
            }
            SettingsCategory.TSDF_VOLUME -> {
                repository.update {
                    it.copy(
                        tsdfVolumeSettings = defaults.tsdfVolumeSettings.copy(
                            minIntegrationDepthM = it.tsdfVolumeSettings.minIntegrationDepthM
                        )
                    )
                }
                renderCategory(selectedCategory)
            }
            SettingsCategory.DISPLAY -> {
                repository.update {
                    it.copy(
                        showMeshPreview = defaults.showMeshPreview,
                        showDepthPip = defaults.showDepthPip
                    )
                }
                renderCategory(selectedCategory)
            }
            SettingsCategory.BUNDLE_ADJUSTMENT -> {
                repository.update { it.copy(baSettings = BaSettings()) }
                renderCategory(selectedCategory)
            }
            SettingsCategory.SEQUENTIAL_ICP -> {
                repository.update { it.copy(sequentialIcpSettings = SequentialIcpSettings()) }
                renderCategory(selectedCategory)
            }
            SettingsCategory.MULTI_VIEW -> {
                repository.update { it.copy(exportMultiViewRefinement = ExportMultiViewRefinementSettings()) }
                renderCategory(selectedCategory)
            }
            SettingsCategory.MESH_EXPORT -> {
                repository.update {
                    it.copy(
                        meshSmoothingMode = defaults.meshSmoothingMode,
                        exportOptions = MeshExportOptions(),
                        meshPostProcessSettings = MeshPostProcessSettings()
                    )
                }
                renderCategory(selectedCategory)
            }
        }
    }

    private fun promptResetAll() {
        val defaults = ScanConfig()
        val current = repository.config.value
        val resetsScan = hasActiveKeyframes &&
            (current.depthModel != defaults.depthModel || current.qualityPreset != defaults.qualityPreset)
        val message = if (resetsScan) {
            "Restore all settings to their defaults? Because Depth Model or Voxel Quality Preset will change, your active TSDF volume will reset when returning to the scanner."
        } else {
            "Restore all settings across every category to their default values?"
        }

        showDarkConfirmDialog(
            title = "Reset all settings?",
            message = message,
            positiveLabel = "Reset All",
            onConfirm = {
                repository.resetAll()
                renderCategory(selectedCategory)
            }
        )
    }

    // -------------------------------------------------------------------------
    // Reusable Row Builders
    // -------------------------------------------------------------------------

    private fun addSwitch(
        label: String,
        subtitle: String? = null,
        checked: Boolean,
        hint: ParameterHint,
        onChanged: (Boolean) -> Unit
    ) {
        val row = ItemSettingSwitchBinding.inflate(layoutInflater, binding.settingsItemsContainer, false)
        row.switchControl.text = label
        row.switchControl.isChecked = checked
        if (!subtitle.isNullOrBlank()) {
            row.tvSubtitle.text = subtitle
            row.tvSubtitle.visibility = View.VISIBLE
        }
        row.switchControl.setOnCheckedChangeListener { _, isChecked ->
            onChanged(isChecked)
        }
        row.btnHint.setOnClickListener {
            ParameterHints.showDialog(requireContext(), hint)
        }
        binding.settingsItemsContainer.addView(row.root)
    }

    private fun addSlider(
        label: String,
        maxProgress: Int,
        initialProgress: Int,
        valueColor: String,
        hint: ParameterHint,
        formatValue: (Int) -> String,
        onChanged: (Int) -> Unit
    ) {
        val row = ItemSettingSliderBinding.inflate(layoutInflater, binding.settingsItemsContainer, false)
        row.tvLabel.text = label
        row.tvValue.setTextColor(Color.parseColor(valueColor))
        row.seekControl.max = maxProgress
        row.seekControl.progress = initialProgress.coerceIn(0, maxProgress)
        row.tvValue.text = formatValue(row.seekControl.progress)

        row.seekControl.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                row.tvValue.text = formatValue(progress)
                if (fromUser) {
                    onChanged(progress)
                }
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        row.btnHint.setOnClickListener {
            ParameterHints.showDialog(requireContext(), hint)
        }
        binding.settingsItemsContainer.addView(row.root)
    }

    private fun addDropdown(
        label: String,
        options: List<String>,
        selectedIndex: Int,
        hint: ParameterHint,
        onSelected: (index: Int, revert: () -> Unit) -> Unit
    ) {
        val ctx = requireContext()
        val row = ItemSettingDropdownBinding.inflate(layoutInflater, binding.settingsItemsContainer, false)
        row.tvLabel.text = label
        val adapter = ArrayAdapter(ctx, R.layout.item_spinner_dark, options).apply {
            setDropDownViewResource(R.layout.item_spinner_dropdown_dark)
        }
        row.spinnerControl.adapter = adapter
        var committedIndex = selectedIndex.coerceIn(0, (options.size - 1).coerceAtLeast(0))
        row.spinnerControl.setSelection(committedIndex, false)

        var isBinding = true
        row.spinnerControl.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, position: Int, id: Long) {
                if (isBinding) return
                val previous = committedIndex
                val revert = {
                    isBinding = true
                    row.spinnerControl.setSelection(previous, false)
                    isBinding = false
                }
                committedIndex = position
                onSelected(position) {
                    committedIndex = previous
                    revert()
                }
            }

            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
        row.spinnerControl.post { isBinding = false }

        row.btnHint.setOnClickListener {
            ParameterHints.showDialog(ctx, hint)
        }
        binding.settingsItemsContainer.addView(row.root)
    }

    private fun addDivider() {
        val density = resources.displayMetrics.density
        val divider = View(requireContext()).apply {
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                (1 * density).toInt().coerceAtLeast(1)
            ).apply {
                topMargin = (10 * density).toInt()
                bottomMargin = (10 * density).toInt()
            }
            setBackgroundColor(Color.parseColor("#1F2937"))
        }
        binding.settingsItemsContainer.addView(divider)
    }

    private fun addSubheader(text: String) {
        val density = resources.displayMetrics.density
        val tv = TextView(requireContext()).apply {
            this.text = text
            textSize = 12.5f
            setTypeface(typeface, Typeface.BOLD)
            setTextColor(Color.parseColor("#93C5FD"))
            layoutParams = LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            ).apply {
                bottomMargin = (4 * density).toInt()
            }
        }
        binding.settingsItemsContainer.addView(tv)
    }

    private fun showDarkConfirmDialog(
        title: String,
        message: String,
        positiveLabel: String,
        onConfirm: () -> Unit,
        onCancel: (() -> Unit)? = null
    ) {
        var confirmed = false
        val dialog = MaterialAlertDialogBuilder(requireContext())
            .setTitle(title)
            .setMessage(message)
            .setNegativeButton("Cancel") { _, _ -> onCancel?.invoke() }
            .setPositiveButton(positiveLabel) { _, _ ->
                confirmed = true
                onConfirm()
            }
            .create()

        dialog.setOnDismissListener {
            if (!confirmed) {
                onCancel?.invoke()
            }
        }

        dialog.setOnShowListener {
            dialog.window?.setBackgroundDrawable(ColorDrawable(Color.parseColor("#1F2937")))
            dialog.findViewById<TextView>(androidx.appcompat.R.id.alertTitle)
                ?.setTextColor(Color.parseColor("#F9FAFB"))
            dialog.findViewById<TextView>(android.R.id.message)
                ?.setTextColor(Color.parseColor("#D1D5DB"))
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                ?.setTextColor(Color.parseColor("#FBBF24"))
            dialog.getButton(AlertDialog.BUTTON_NEGATIVE)
                ?.setTextColor(Color.parseColor("#9CA3AF"))
        }

        dialog.show()
    }

    companion object {
        private const val ARG_HAS_ACTIVE_KEYFRAMES = "has_active_keyframes"
        private const val STATE_CATEGORY = "selected_category"

        fun newInstance(hasActiveKeyframes: Boolean): SettingsFragment {
            return SettingsFragment().apply {
                arguments = bundleOf(ARG_HAS_ACTIVE_KEYFRAMES to hasActiveKeyframes)
            }
        }
    }
}
