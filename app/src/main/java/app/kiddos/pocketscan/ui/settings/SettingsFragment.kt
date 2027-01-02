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
import app.kiddos.pocketscan.databinding.ItemProfileCardBinding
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
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.PoissonQualityPreset
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.ScanConfigRepository
import app.kiddos.pocketscan.engine.ScanProfile
import app.kiddos.pocketscan.engine.SequentialIcpSettings
import app.kiddos.pocketscan.engine.VoxelQualityPreset
import app.kiddos.pocketscan.ui.scanner.ParameterHint
import app.kiddos.pocketscan.ui.scanner.ParameterHints
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Full-screen dedicated Settings page organized into 6 horizontal chip-filtered
 * functional groups, persisted via [ScanConfigRepository].
 */
class SettingsFragment : Fragment() {

    enum class SettingsCategory(
        val label: String,
        val title: String,
        val subtitle: String
    ) {
        PROFILES(
            label = "Profiles",
            title = "Scan Profiles",
            subtitle = "Select a preset for your target scale; fine-tune any parameter in the other tabs"
        ),
        DEPTH_SCAN(
            label = "Depth & Scan",
            title = "Depth & Scan",
            subtitle = "Depth estimation model, voxel resolution, range & depth filtering"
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
            subtitle = "Online TSDF spatial reference bank & export-time consensus depth fusion"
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
    private var selectedCategory: SettingsCategory = SettingsCategory.PROFILES
    private val chipViews = mutableMapOf<SettingsCategory, TextView>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        hasActiveKeyframes = arguments?.getBoolean(ARG_HAS_ACTIVE_KEYFRAMES, false) ?: false
        savedInstanceState?.getInt(STATE_CATEGORY)?.let { ordinal ->
            selectedCategory = SettingsCategory.entries.getOrElse(ordinal) { SettingsCategory.PROFILES }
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
        updateActiveProfileBadge(repository.config.value)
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
        updateActiveProfileBadge(cfg)
        binding.tvSectionTitle.text = category.title
        binding.tvSectionSubtitle.text = category.subtitle
        binding.btnResetSection.visibility =
            if (category == SettingsCategory.PROFILES) View.GONE else View.VISIBLE
        binding.bannerActiveScanWarning.visibility =
            if (hasActiveKeyframes &&
                (category == SettingsCategory.PROFILES || category == SettingsCategory.DEPTH_SCAN)
            ) {
                View.VISIBLE
            } else {
                View.GONE
            }

        binding.settingsItemsContainer.removeAllViews()

        when (category) {
            SettingsCategory.PROFILES -> renderProfiles(cfg)
            SettingsCategory.DEPTH_SCAN -> renderDepthAndScan(cfg)
            SettingsCategory.DISPLAY -> renderDisplay(cfg)
            SettingsCategory.BUNDLE_ADJUSTMENT -> renderBundleAdjustment(cfg.baSettings)
            SettingsCategory.SEQUENTIAL_ICP -> renderSequentialIcp(cfg.sequentialIcpSettings)
            SettingsCategory.MULTI_VIEW -> renderMultiView(cfg)
            SettingsCategory.MESH_EXPORT -> renderMeshAndExport(cfg)
        }
    }

    private fun updateConfig(transform: (ScanConfig) -> ScanConfig): ScanConfig {
        val next = repository.update(transform)
        updateActiveProfileBadge(next)
        return next
    }

    private fun updateActiveProfileBadge(cfg: ScanConfig = repository.config.value) {
        if (_binding == null) return
        val density = resources.displayMetrics.density
        val modified = cfg.isProfileModified
        val badgeText = if (modified) {
            "${cfg.activeProfile.displayName} · Modified"
        } else {
            cfg.activeProfile.displayName
        }
        val bg = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = 10f * density
            setColor(Color.parseColor(if (modified) "#451A03" else "#1E3A5F"))
        }
        binding.tvActiveProfileBadge.text = badgeText
        binding.tvActiveProfileBadge.background = bg
        binding.tvActiveProfileBadge.setTextColor(
            Color.parseColor(if (modified) "#FBBF24" else "#93C5FD")
        )
    }

    // -------------------------------------------------------------------------
    // Category 0: Scan Profiles
    // -------------------------------------------------------------------------

    private fun renderProfiles(cfg: ScanConfig) {
        val density = resources.displayMetrics.density
        val modified = cfg.isProfileModified

        for (profile in ScanProfile.entries) {
            val isActive = profile == cfg.activeProfile
            val card = ItemProfileCardBinding.inflate(
                layoutInflater,
                binding.settingsItemsContainer,
                false
            )

            val strokeColor = when {
                isActive && modified -> "#F59E0B"
                isActive -> "#3B82F6"
                else -> "#1F2937"
            }
            val bgColor = if (isActive) "#172033" else "#0F172A"
            card.cardProfileRoot.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 12f * density
                setColor(Color.parseColor(bgColor))
                setStroke(((if (isActive) 2 else 1) * density).toInt().coerceAtLeast(1), Color.parseColor(strokeColor))
            }

            card.tvProfileName.text = profile.displayName
            card.tvProfileDescription.text = profile.description
            card.tvProfileHighlights.text = profile.highlights

            if (isActive) {
                card.tvProfileStatusBadge.visibility = View.VISIBLE
                card.tvProfileStatusBadge.text = if (modified) "MODIFIED" else "ACTIVE"
                card.tvProfileStatusBadge.background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadius = 10f * density
                    setColor(Color.parseColor(if (modified) "#D97706" else "#2563EB"))
                }
                card.tvProfileActionHint.visibility = if (modified) View.VISIBLE else View.GONE
            } else {
                card.tvProfileStatusBadge.visibility = View.GONE
                card.tvProfileActionHint.visibility = View.GONE
            }

            card.cardProfileRoot.setOnClickListener {
                val current = repository.config.value
                val target = profile.applyTo(current)
                val resetsScan = hasActiveKeyframes && target.qualityPreset != current.qualityPreset

                if (profile != current.activeProfile) {
                    if (resetsScan) {
                        showDarkConfirmDialog(
                            title = "Switch to ${profile.displayName}?",
                            message = "This profile uses ${target.qualityPreset.displayName} voxels and will reset your captured TSDF volume when returning to the scanner.",
                            positiveLabel = "Switch & Reset",
                            onConfirm = {
                                repository.applyProfile(profile)
                                renderCategory(selectedCategory)
                            }
                        )
                    } else {
                        repository.applyProfile(profile)
                        renderCategory(selectedCategory)
                    }
                } else if (current.isProfileModified) {
                    val message = if (resetsScan) {
                        "Restore ${profile.displayName} defaults? Because the voxel quality preset will change to ${target.qualityPreset.displayName}, your active TSDF volume will reset when returning to the scanner."
                    } else {
                        "Restore all settings to the ${profile.displayName} profile defaults? Your Depth Model and HUD toggles will be preserved."
                    }
                    showDarkConfirmDialog(
                        title = "Restore ${profile.displayName}?",
                        message = message,
                        positiveLabel = "Restore",
                        onConfirm = {
                            repository.resetToActiveProfile()
                            renderCategory(selectedCategory)
                        }
                    )
                }
            }

            binding.settingsItemsContainer.addView(card.root)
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
                    onConfirm = { updateConfig { it.copy(depthModel = next) } },
                    onCancel = revert
                )
            } else {
                updateConfig { it.copy(depthModel = next) }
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
                    onConfirm = { updateConfig { it.copy(qualityPreset = next) } },
                    onCancel = revert
                )
            } else {
                updateConfig { it.copy(qualityPreset = next) }
            }
        }

        addDivider()

        addSlider(
            label = "Max Integration Depth",
            maxProgress = 90,
            initialProgress = ((cfg.maxDepthMeters - 1.0f) * 10f).roundToInt().coerceIn(0, 90),
            valueColor = "#60A5FA",
            hint = ParameterHints.maxIntegrationDepth,
            formatValue = { p -> String.format(Locale.US, "%.1f m", 1.0f + p * 0.1f) }
        ) { p ->
            val nextMax = 1.0f + p * 0.1f
            updateConfig {
                it.copy(
                    maxDepthMeters = nextMax,
                    minDepthMeters = it.minDepthMeters.coerceAtMost((nextMax - 0.10f).coerceAtLeast(0.05f))
                )
            }
        }

        addSlider(
            label = "Min Integration Depth",
            maxProgress = 95,
            initialProgress = ((cfg.minDepthMeters - 0.05f) * 100f).roundToInt().coerceIn(0, 95),
            valueColor = "#60A5FA",
            hint = ParameterHints.minIntegrationDepth,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.05f + p * 0.01f) }
        ) { p ->
            val nextMin = 0.05f + p * 0.01f
            updateConfig {
                it.copy(minDepthMeters = nextMin.coerceAtMost((it.maxDepthMeters - 0.10f).coerceAtLeast(0.05f)))
            }
        }

        addSlider(
            label = "Reintegration Cache Cap",
            maxProgress = 57,
            initialProgress = ((cfg.maxCachedKeyframesForReintegration - 30) / 10).coerceIn(0, 57),
            valueColor = "#E0E7FF",
            hint = ParameterHints.maxCachedKeyframesForReintegration,
            formatValue = { p -> "${30 + p * 10} KFs" }
        ) { p ->
            updateConfig { it.copy(maxCachedKeyframesForReintegration = 30 + p * 10) }
        }

        addDropdown(
            label = "Depth Refinement Mode",
            options = DepthRefinementMode.entries.map { it.displayName },
            selectedIndex = cfg.depthRefinementMode.ordinal,
            hint = ParameterHints.depthRefinementMode
        ) { newIndex, _ ->
            updateConfig { it.copy(depthRefinementMode = DepthRefinementMode.fromOrdinal(newIndex)) }
        }

        addDivider()

        addSwitch(
            label = "Record All Keyframes",
            subtitle = "Save RGB PNG, poses, sparse points & depth maps for .tar.gz bundle sharing",
            checked = cfg.recordAllKeyframes,
            hint = ParameterHints.recordAllKeyframes
        ) { checked ->
            updateConfig { it.copy(recordAllKeyframes = checked) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 2: Display
    // -------------------------------------------------------------------------

    private fun renderDisplay(cfg: ScanConfig) {
        addSwitch(
            label = "3D Mesh Preview",
            subtitle = "Overlay live decimated mesh during scanning",
            checked = cfg.showMeshPreview,
            hint = ParameterHints.showMeshPreview
        ) { checked ->
            updateConfig { it.copy(showMeshPreview = checked) }
        }

        addDivider()

        addSwitch(
            label = "Depth PiP Heatmap",
            subtitle = "Show Turbo-colored metric depth inset in viewfinder",
            checked = cfg.showDepthPip,
            hint = ParameterHints.showDepthPip
        ) { checked ->
            updateConfig { it.copy(showDepthPip = checked) }
        }

        addDivider()

        addSlider(
            label = "Preview Mesh Max Triangles",
            maxProgress = 29,
            initialProgress = ((cfg.previewMeshMaxTriangles - 5000) / 5000).coerceIn(0, 29),
            valueColor = "#E0E7FF",
            hint = ParameterHints.previewMeshMaxTriangles,
            formatValue = { p -> String.format(Locale.US, "%,d tris", 5000 + p * 5000) }
        ) { p ->
            updateConfig { it.copy(previewMeshMaxTriangles = 5000 + p * 5000) }
        }

        addSlider(
            label = "Preview Refresh Interval",
            maxProgress = 19,
            initialProgress = (cfg.previewMeshKeyframeInterval - 1).coerceIn(0, 19),
            valueColor = "#E0E7FF",
            hint = ParameterHints.previewMeshKeyframeInterval,
            formatValue = { p -> "${1 + p} KFs" }
        ) { p ->
            updateConfig { it.copy(previewMeshKeyframeInterval = 1 + p) }
        }

        addSlider(
            label = "Preview Refresh Cooldown",
            maxProgress = 39,
            initialProgress = ((cfg.previewMeshMinIntervalMs - 250) / 250).coerceIn(0, 39),
            valueColor = "#E0E7FF",
            hint = ParameterHints.previewMeshMinIntervalMs,
            formatValue = { p -> "${250 + p * 250} ms" }
        ) { p ->
            updateConfig { it.copy(previewMeshMinIntervalMs = 250 + p * 250) }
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
        ) { v -> updateConfig { it.copy(baSettings = it.baSettings.copy(enabled = v)) } }

        addSwitch(
            label = "Run Global BA at Export",
            checked = ba.enableGlobalBa,
            hint = ParameterHints.enableGlobalBa
        ) { v -> updateConfig { it.copy(baSettings = it.baSettings.copy(enableGlobalBa = v)) } }

        addSwitch(
            label = "Lock Depth Shift",
            subtitle = "Scale-only optimization prevents depth flattening",
            checked = ba.lockDepthShift,
            hint = ParameterHints.lockDepthShift
        ) { v -> updateConfig { it.copy(baSettings = it.baSettings.copy(lockDepthShift = v)) } }

        addSwitch(
            label = "Covisibility Local BA Graph",
            subtitle = "Use BFS covisibility shell instead of recent sequence",
            checked = ba.useCovisibilityLocalBa,
            hint = ParameterHints.useCovisibilityLocalBa
        ) { v -> updateConfig { it.copy(baSettings = it.baSettings.copy(useCovisibilityLocalBa = v)) } }

        addSwitch(
            label = "Allow Unverified Surface Pose Drift",
            subtitle = "Permit surface factors to move poses without verified edges",
            checked = ba.allowUnverifiedSurfacePoseDrift,
            hint = ParameterHints.allowUnverifiedSurfacePoseDrift
        ) { v -> updateConfig { it.copy(baSettings = it.baSettings.copy(allowUnverifiedSurfacePoseDrift = v)) } }

        addDivider()

        addSlider(
            label = "Depth Scale Bound",
            maxProgress = 60,
            initialProgress = (ba.maxScaleDeviation * 100f).roundToInt().coerceIn(0, 60),
            valueColor = "#60A5FA",
            hint = ParameterHints.maxScaleDeviation,
            formatValue = { p -> String.format(Locale.US, "±%d%%", p) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(maxScaleDeviation = p / 100f)) }
        }

        addSlider(
            label = "Surface Consistency Weight",
            maxProgress = 29,
            initialProgress = ((ba.surfaceWeightScale - 0.1f) * 10f).roundToInt().coerceIn(0, 29),
            valueColor = "#34D399",
            hint = ParameterHints.surfaceWeightScale,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.1f + p / 10f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceWeightScale = 0.1f + p / 10f)) }
        }

        addSlider(
            label = "ARCore VIO Prior Strength",
            maxProgress = 48,
            initialProgress = ((ba.vioPriorScale - 0.2f) * 10f).roundToInt().coerceIn(0, 48),
            valueColor = "#FBBF24",
            hint = ParameterHints.vioPriorScale,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.2f + p / 10f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(vioPriorScale = 0.2f + p / 10f)) }
        }

        addSlider(
            label = "Sliding-Window BA Interval",
            maxProgress = 30,
            initialProgress = ba.slidingWindowInterval.coerceIn(0, 30),
            valueColor = "#E0E7FF",
            hint = ParameterHints.slidingWindowInterval,
            formatValue = { p -> if (p <= 0) "Off" else "Every $p KFs" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(slidingWindowInterval = p)) }
        }

        addSlider(
            label = "Sliding-Window Size",
            maxProgress = 16,
            initialProgress = (ba.slidingWindowSize - 4).coerceIn(0, 16),
            valueColor = "#E0E7FF",
            hint = ParameterHints.slidingWindowSize,
            formatValue = { p -> "${4 + p} KFs" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(slidingWindowSize = 4 + p)) }
        }

        addSlider(
            label = "Global BA Iterations",
            maxProgress = 25,
            initialProgress = (ba.globalIterations - 5).coerceIn(0, 25),
            valueColor = "#E0E7FF",
            hint = ParameterHints.globalIterations,
            formatValue = { p -> "${5 + p}" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(globalIterations = 5 + p)) }
        }

        addDivider()

        addSlider(
            label = "Surface Depth Gate (Min)",
            maxProgress = 45,
            initialProgress = ((ba.surfaceDepthGateMinM - 0.05f) * 100f).roundToInt().coerceIn(0, 45),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceDepthGateMinM,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.05f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceDepthGateMinM = 0.05f + p * 0.01f)) }
        }

        addSlider(
            label = "Surface Depth Gate (Rel)",
            maxProgress = 23,
            initialProgress = ((ba.surfaceDepthGateRel - 0.02f) * 100f).roundToInt().coerceIn(0, 23),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceDepthGateRel,
            formatValue = { p -> "${2 + p}%" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceDepthGateRel = (2 + p) / 100f)) }
        }

        addSlider(
            label = "Surface Weight Ref Depth",
            maxProgress = 45,
            initialProgress = ((ba.surfaceDepthWeightRefM - 0.25f) * 20f).roundToInt().coerceIn(0, 45),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceDepthWeightRefM,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.25f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceDepthWeightRefM = 0.25f + p * 0.05f)) }
        }

        addSlider(
            label = "Loop Surface Max Angle",
            maxProgress = 75,
            initialProgress = (ba.loopSurfaceMaxAngleDeg - 15f).roundToInt().coerceIn(0, 75),
            valueColor = "#FBBF24",
            hint = ParameterHints.baLoopSurfaceMaxAngleDeg,
            formatValue = { p -> "${15 + p}°" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(loopSurfaceMaxAngleDeg = (15 + p).toFloat())) }
        }

        addSlider(
            label = "Loop Surface Min Covisibility",
            maxProgress = 35,
            initialProgress = ((ba.loopSurfaceMinCovisibility - 0.10f) * 50f).roundToInt().coerceIn(0, 35),
            valueColor = "#FBBF24",
            hint = ParameterHints.baLoopSurfaceMinCovisibility,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.10f + p * 0.02f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(loopSurfaceMinCovisibility = 0.10f + p * 0.02f)) }
        }

        addSlider(
            label = "Loop Surface Min Anchors",
            maxProgress = 46,
            initialProgress = (ba.loopSurfaceMinAnchors - 4).coerceIn(0, 46),
            valueColor = "#FBBF24",
            hint = ParameterHints.baLoopSurfaceMinAnchors,
            formatValue = { p -> "${4 + p}" }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(loopSurfaceMinAnchors = 4 + p)) }
        }

        addSlider(
            label = "Min Affine Scale",
            maxProgress = 35,
            initialProgress = ((ba.minAffineScale - 0.10f) * 50f).roundToInt().coerceIn(0, 35),
            valueColor = "#34D399",
            hint = ParameterHints.baMinAffineScale,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.10f + p * 0.02f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(minAffineScale = 0.10f + p * 0.02f)) }
        }

        addSlider(
            label = "Min Inverse Depth",
            maxProgress = 45,
            initialProgress = ((ba.minInvDepthM - 0.05f) * 100f).roundToInt().coerceIn(0, 45),
            valueColor = "#34D399",
            hint = ParameterHints.baMinInvDepthM,
            formatValue = { p -> String.format(Locale.US, "%.2f m⁻¹", 0.05f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(minInvDepthM = 0.05f + p * 0.01f)) }
        }

        addDivider()

        addSlider(
            label = "Max Affine Scale",
            maxProgress = 60,
            initialProgress = ((ba.maxAffineScale - 1.0f) * 20f).roundToInt().coerceIn(0, 60),
            valueColor = "#34D399",
            hint = ParameterHints.baMaxAffineScale,
            formatValue = { p -> String.format(Locale.US, "%.2f", 1.0f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(maxAffineScale = 1.0f + p * 0.05f)) }
        }

        addSlider(
            label = "Metric Anchor Sigma",
            maxProgress = 24,
            initialProgress = ((ba.metricAnchorSigma - 0.01f) * 100f).roundToInt().coerceIn(0, 24),
            valueColor = "#FBBF24",
            hint = ParameterHints.baMetricAnchorSigma,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(metricAnchorSigma = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "Surface Plane Sigma",
            maxProgress = 19,
            initialProgress = ((ba.surfacePlaneSigmaM - 0.01f) * 100f).roundToInt().coerceIn(0, 19),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfacePlaneSigmaM,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfacePlaneSigmaM = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "Surface Inv-Depth Sigma",
            maxProgress = 24,
            initialProgress = ((ba.surfaceInvDepthSigma - 0.01f) * 100f).roundToInt().coerceIn(0, 24),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceInvDepthSigma,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceInvDepthSigma = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "Surface Huber Delta",
            maxProgress = 29,
            initialProgress = ((ba.surfaceHuberDelta - 0.01f) * 100f).roundToInt().coerceIn(0, 29),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceHuberDelta,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceHuberDelta = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "Loop Surface DCS Delta",
            maxProgress = 39,
            initialProgress = ((ba.surfaceLoopDcsDelta - 0.01f) * 100f).roundToInt().coerceIn(0, 39),
            valueColor = "#FBBF24",
            hint = ParameterHints.baSurfaceLoopDcsDelta,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceLoopDcsDelta = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "Surface Min Normal Cosine",
            maxProgress = 17,
            initialProgress = ((ba.surfaceMinNormalCos - 0.10f) * 20f).roundToInt().coerceIn(0, 17),
            valueColor = "#60A5FA",
            hint = ParameterHints.baSurfaceMinNormalCos,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.10f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(surfaceMinNormalCos = 0.10f + p * 0.05f)) }
        }

        addSlider(
            label = "Local Surface Min Covisibility",
            maxProgress = 15,
            initialProgress = ((ba.localSurfaceMinCovisibility - 0.05f) * 20f).roundToInt().coerceIn(0, 15),
            valueColor = "#34D399",
            hint = ParameterHints.baLocalSurfaceMinCovisibility,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(localSurfaceMinCovisibility = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "Non-Adj Surface Min Covisibility",
            maxProgress = 15,
            initialProgress = ((ba.nonAdjacentSurfaceMinCovisibility - 0.10f) * 20f).roundToInt().coerceIn(0, 15),
            valueColor = "#FBBF24",
            hint = ParameterHints.baNonAdjSurfaceMinCovisibility,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.10f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(baSettings = it.baSettings.copy(nonAdjacentSurfaceMinCovisibility = 0.10f + p * 0.05f)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 4: Sequential & Loop ICP — 18 params
    // -------------------------------------------------------------------------

    private fun renderSequentialIcp(icp: SequentialIcpSettings) {
        addSwitch(
            label = "Enable Sequential Projective ICP",
            checked = icp.enabled,
            hint = ParameterHints.seqIcpEnabled
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enabled = v)) } }

        addSwitch(
            label = "Use Plane-to-Plane GICP",
            checked = icp.usePlaneToPlaneGicp,
            hint = ParameterHints.seqIcpUseGicp
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(usePlaneToPlaneGicp = v)) } }

        addSwitch(
            label = "Enable 7-DOF Relative Depth Scale",
            checked = icp.enableRelativeDepthScale,
            hint = ParameterHints.seqIcpRelScale
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableRelativeDepthScale = v)) } }

        addSwitch(
            label = "Use Ceres Trust-Region Solver",
            checked = icp.useCeresSolver,
            hint = ParameterHints.seqIcpUseCeres
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(useCeresSolver = v)) } }

        addSwitch(
            label = "Use Cauchy Loss (Fine Iterations)",
            checked = icp.ceresUseCauchyLoss,
            hint = ParameterHints.seqIcpCeresCauchy
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(ceresUseCauchyLoss = v)) } }

        addSwitch(
            label = "Enable SIFT RANSAC (Large Drift)",
            checked = icp.enableSiftRansac,
            hint = ParameterHints.seqIcpSiftRansac
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableSiftRansac = v)) } }

        addSwitch(
            label = "Enable Loop SIFT RANSAC",
            checked = icp.enableLoopSiftRansac,
            hint = ParameterHints.seqIcpLoopSiftRansac
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableLoopSiftRansac = v)) } }

        addSwitch(
            label = "Use AC-RANSAC (A-Contrario)",
            checked = icp.useAcRansac,
            hint = ParameterHints.seqIcpAcRansac
        ) { v -> updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(useAcRansac = v)) } }

        addDivider()

        addSlider(
            label = "SIFT Reprojection Weight",
            maxProgress = 20,
            initialProgress = (icp.siftReprojWeight * 2f).roundToInt().coerceIn(0, 20),
            valueColor = "#60A5FA",
            hint = ParameterHints.seqIcpSiftWeight,
            formatValue = { p -> if (p <= 0) "Off" else String.format(Locale.US, "%.1fx", p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(siftReprojWeight = p * 0.5f)) }
        }

        addSlider(
            label = "Max Correspondence Gate",
            maxProgress = 14,
            initialProgress = ((icp.maxCorrespondenceDistM - 0.01f) * 100f).roundToInt().coerceIn(0, 14),
            valueColor = "#34D399",
            hint = ParameterHints.seqIcpMaxDist,
            formatValue = { p -> "${1 + p} cm" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxCorrespondenceDistM = 0.01f + p / 100f)) }
        }

        addSlider(
            label = "Max Accepted RMSE",
            maxProgress = 28,
            initialProgress = ((icp.maxRmseM - 0.002f) * 1000f).roundToInt().coerceIn(0, 28),
            valueColor = "#34D399",
            hint = ParameterHints.seqIcpMaxRmse,
            formatValue = { p -> "${2 + p} mm" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxRmseM = 0.002f + p / 1000f)) }
        }

        addSlider(
            label = "Max Same-Gate Error Ratio",
            maxProgress = 50,
            initialProgress = ((icp.maxSameGateRmseRatio - 0.50f) * 100f).roundToInt().coerceIn(0, 50),
            valueColor = "#FBBF24",
            hint = ParameterHints.seqIcpErrorRatio,
            formatValue = { p -> String.format(Locale.US, "%.2fx", 0.50f + p / 100f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxSameGateRmseRatio = 0.50f + p / 100f)) }
        }

        addSlider(
            label = "Min Inliers",
            maxProgress = 18,
            initialProgress = ((icp.minInliers - 40) / 10).coerceIn(0, 18),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMinInliers,
            formatValue = { p -> "${40 + p * 10}" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minInliers = 40 + p * 10)) }
        }

        addSlider(
            label = "Min Well-Constrained DOFs",
            maxProgress = 5,
            initialProgress = (icp.minWellConstrainedDofs - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMinDofs,
            formatValue = { p -> "${1 + p} / 6" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minWellConstrainedDofs = 1 + p)) }
        }

        addSlider(
            label = "Max Translation Delta",
            maxProgress = 95,
            initialProgress = ((icp.maxDeltaTranslationM - 0.005f) * 1000f).roundToInt().coerceIn(0, 95),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMaxDeltaT,
            formatValue = { p -> "${5 + p} mm" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxDeltaTranslationM = 0.005f + p / 1000f)) }
        }

        addSlider(
            label = "Max Rotation Delta",
            maxProgress = 18,
            initialProgress = ((icp.maxDeltaRotationDeg - 1.0f) * 2f).roundToInt().coerceIn(0, 18),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpMaxDeltaR,
            formatValue = { p -> String.format(Locale.US, "%.1f°", 1.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(maxDeltaRotationDeg = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Refined Edge Weight",
            maxProgress = 25,
            initialProgress = ((icp.edgeWeight - 0.5f) * 10f).roundToInt().coerceIn(0, 25),
            valueColor = "#E0E7FF",
            hint = ParameterHints.seqIcpWeight,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.5f + p / 10f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(edgeWeight = 0.5f + p / 10f)) }
        }

        addSlider(
            label = "ICP Min Valid Depth",
            maxProgress = 48,
            initialProgress = ((icp.minIcpDepthM - 0.02f) * 100f).roundToInt().coerceIn(0, 48),
            valueColor = "#60A5FA",
            hint = ParameterHints.seqIcpMinDepthM,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.02f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minIcpDepthM = 0.02f + p * 0.01f)) }
        }

        addDivider()
        addSubheader("Loop-Closure ICP")

        addSwitch(
            label = "Enable Loop-Closure ICP",
            checked = icp.enableLoopIcp,
            hint = ParameterHints.loopIcpEnabled
        ) { v ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(enableLoopIcp = v)) }
        }

        addSlider(
            label = "Loop Max Depth RMSE",
            maxProgress = 45,
            initialProgress = ((icp.loopMaxDepthRmseM - 0.005f) * 1000f).roundToInt().coerceIn(0, 45),
            valueColor = "#FBBF24",
            hint = ParameterHints.loopIcpMaxDepthRmseM,
            formatValue = { p -> "${5 + p} mm" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopMaxDepthRmseM = (5 + p) / 1000f)) }
        }

        addSlider(
            label = "Loop Same-Gate Error Ratio",
            maxProgress = 60,
            initialProgress = ((icp.loopMaxSameGateRmseRatio - 0.40f) * 100f).roundToInt().coerceIn(0, 60),
            valueColor = "#FBBF24",
            hint = ParameterHints.loopIcpMaxSameGateRatio,
            formatValue = { p -> String.format(Locale.US, "%.2fx", 0.40f + p / 100f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopMaxSameGateRmseRatio = 0.40f + p / 100f)) }
        }

        addSlider(
            label = "Loop Min Depth Inliers",
            maxProgress = 36,
            initialProgress = ((icp.loopMinDepthInliers - 20) / 5).coerceIn(0, 36),
            valueColor = "#34D399",
            hint = ParameterHints.loopIcpMinDepthInliers,
            formatValue = { p -> "${20 + p * 5}" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopMinDepthInliers = 20 + p * 5)) }
        }

        addSlider(
            label = "Loop Max Translation Delta",
            maxProgress = 38,
            initialProgress = ((icp.loopMaxDeltaTranslationM - 0.01f) * 200f).roundToInt().coerceIn(0, 38),
            valueColor = "#60A5FA",
            hint = ParameterHints.loopIcpMaxDeltaT,
            formatValue = { p -> "${10 + p * 5} mm" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopMaxDeltaTranslationM = (10 + p * 5) / 1000f)) }
        }

        addSlider(
            label = "Loop Max Rotation Delta",
            maxProgress = 38,
            initialProgress = ((icp.loopMaxDeltaRotationDeg - 1.0f) * 2f).roundToInt().coerceIn(0, 38),
            valueColor = "#60A5FA",
            hint = ParameterHints.loopIcpMaxDeltaR,
            formatValue = { p -> String.format(Locale.US, "%.1f°", 1.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopMaxDeltaRotationDeg = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Loop Refined Edge Weight",
            maxProgress = 49,
            initialProgress = ((icp.loopRefinedEdgeWeight - 0.1f) * 10f).roundToInt().coerceIn(0, 49),
            valueColor = "#34D399",
            hint = ParameterHints.loopIcpRefinedEdgeWeight,
            formatValue = { p -> String.format(Locale.US, "%.1fx", 0.1f + p * 0.1f) }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(loopRefinedEdgeWeight = 0.1f + p * 0.1f)) }
        }

        addSlider(
            label = "SIFT Min Constrained DOFs",
            maxProgress = 5,
            initialProgress = (icp.minSiftWellConstrainedDofs - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.minSiftWellConstrainedDofs,
            formatValue = { p -> "${1 + p}" }
        ) { p ->
            updateConfig { it.copy(sequentialIcpSettings = it.sequentialIcpSettings.copy(minSiftWellConstrainedDofs = 1 + p)) }
        }
    }

    // -------------------------------------------------------------------------
    // Category 5: Multi-View Refinement — 13 params
    // -------------------------------------------------------------------------

    private fun renderMultiView(cfg: ScanConfig) {
        val mv = cfg.exportMultiViewRefinement
        addSlider(
            label = "Spatial Reference Bank Size",
            maxProgress = 30,
            initialProgress = ((cfg.maxSpatialRefBankSize - 4) / 2).coerceIn(0, 30),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMaxSpatialRefBankSize,
            formatValue = { p -> "${4 + p * 2} KFs" }
        ) { p ->
            updateConfig { it.copy(maxSpatialRefBankSize = 4 + p * 2) }
        }

        addDivider()

        addSwitch(
            label = "Enable Multi-View Refinement",
            checked = mv.enabled,
            hint = ParameterHints.mvEnabled
        ) { v -> updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(enabled = v)) } }

        addSwitch(
            label = "Enable Consensus Depth Fusion",
            checked = mv.enableConsensusFusion,
            hint = ParameterHints.mvEnableConsensusFusion
        ) { v -> updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(enableConsensusFusion = v)) } }

        addDivider()

        addSlider(
            label = "Max Neighbor Views",
            maxProgress = 10,
            initialProgress = (mv.maxNeighbors - 2).coerceIn(0, 10),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMaxNeighbors,
            formatValue = { p -> "${2 + p}" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxNeighbors = 2 + p)) }
        }

        addSlider(
            label = "Min Baseline Distance",
            maxProgress = 14,
            initialProgress = ((mv.minBaselineM - 0.01f) * 100f).roundToInt().coerceIn(0, 14),
            valueColor = "#60A5FA",
            hint = ParameterHints.mvMinBaselineM,
            formatValue = { p -> "${1 + p} cm" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minBaselineM = (1 + p) / 100f)) }
        }

        addSlider(
            label = "Max Neighbor Distance",
            maxProgress = 45,
            initialProgress = ((mv.maxNeighborDistM - 0.5f) * 10f).roundToInt().coerceIn(0, 45),
            valueColor = "#60A5FA",
            hint = ParameterHints.mvMaxNeighborDistM,
            formatValue = { p -> String.format(Locale.US, "%.1f m", 0.5f + p / 10f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxNeighborDistM = 0.5f + p / 10f)) }
        }

        addSlider(
            label = "Min Viewing Angle Cosine",
            maxProgress = 15,
            initialProgress = ((mv.minViewCos - 0.05f) * 20f).roundToInt().coerceIn(0, 15),
            valueColor = "#FBBF24",
            hint = ParameterHints.mvMinViewCos,
            formatValue = { p -> String.format(Locale.US, "%.2f", 0.05f + p * 0.05f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minViewCos = 0.05f + p * 0.05f)) }
        }

        addSlider(
            label = "Free-Space Violation Tolerance",
            maxProgress = 26,
            initialProgress = ((mv.fsvRelTol - 0.02f) * 200f).roundToInt().coerceIn(0, 26),
            valueColor = "#34D399",
            hint = ParameterHints.mvFsvRelTol,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 2.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(fsvRelTol = 0.02f + p * 0.005f)) }
        }

        addSlider(
            label = "Depth Consistency Tolerance",
            maxProgress = 26,
            initialProgress = ((mv.consistRelTol - 0.02f) * 200f).roundToInt().coerceIn(0, 26),
            valueColor = "#34D399",
            hint = ParameterHints.mvConsistRelTol,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 2.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(consistRelTol = 0.02f + p * 0.005f)) }
        }

        addSlider(
            label = "Reprojection Pixel Tolerance",
            maxProgress = 10,
            initialProgress = ((mv.reprojPxTol256 - 1.0f) * 2f).roundToInt().coerceIn(0, 10),
            valueColor = "#FBBF24",
            hint = ParameterHints.mvReprojPxTol256,
            formatValue = { p -> String.format(Locale.US, "%.1f px", 1.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(reprojPxTol256 = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Min Free-Space Reject Views",
            maxProgress = 5,
            initialProgress = (mv.minFsvRejectViews - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMinFsvRejectViews,
            formatValue = { p -> "${1 + p}" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minFsvRejectViews = 1 + p)) }
        }

        addSlider(
            label = "Min Unsupported Observation Views",
            maxProgress = 5,
            initialProgress = (mv.minUnsupportedObsViews - 1).coerceIn(0, 5),
            valueColor = "#E0E7FF",
            hint = ParameterHints.mvMinUnsupportedObsViews,
            formatValue = { p -> "${1 + p}" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minUnsupportedObsViews = 1 + p)) }
        }

        addSlider(
            label = "Max Consensus Fusion Shift",
            maxProgress = 28,
            initialProgress = ((mv.maxFusionShiftRel - 0.01f) * 200f).roundToInt().coerceIn(0, 28),
            valueColor = "#34D399",
            hint = ParameterHints.mvMaxFusionShiftRel,
            formatValue = { p -> String.format(Locale.US, "%.1f%%", 1.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(maxFusionShiftRel = 0.01f + p * 0.005f)) }
        }

        addSlider(
            label = "MV Min Valid Depth",
            maxProgress = 49,
            initialProgress = ((mv.minValidDepthM - 0.01f) * 100f).roundToInt().coerceIn(0, 49),
            valueColor = "#60A5FA",
            hint = ParameterHints.mvMinValidDepthM,
            formatValue = { p -> String.format(Locale.US, "%.2f m", 0.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(minValidDepthM = 0.01f + p * 0.01f)) }
        }

        addSlider(
            label = "MV Continuity Depth Tolerance",
            maxProgress = 38,
            initialProgress = ((mv.contDepthRelTol - 0.02f) * 100f).roundToInt().coerceIn(0, 38),
            valueColor = "#34D399",
            hint = ParameterHints.mvContDepthRelTol,
            formatValue = { p -> "${2 + p}%" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(contDepthRelTol = (2 + p) / 100f)) }
        }

        addSlider(
            label = "MV Covisibility Overlap Tolerance",
            maxProgress = 55,
            initialProgress = ((mv.covisOverlapRelTol - 0.05f) * 100f).roundToInt().coerceIn(0, 55),
            valueColor = "#FBBF24",
            hint = ParameterHints.mvCovisOverlapRelTol,
            formatValue = { p -> "${5 + p}%" }
        ) { p ->
            updateConfig { it.copy(exportMultiViewRefinement = it.exportMultiViewRefinement.copy(covisOverlapRelTol = (5 + p) / 100f)) }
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
            updateConfig { it.copy(meshSmoothingMode = MeshSmoothingMode.fromOrdinal(newIndex)) }
        }

        addDropdown(
            label = "Surface Extraction Method",
            options = MeshExtractionMethod.entries.map { it.displayName },
            selectedIndex = exp.extractionMethod.ordinal,
            hint = ParameterHints.extractionMethod
        ) { newIndex, _ ->
            updateConfig {
                it.copy(exportOptions = it.exportOptions.copy(extractionMethod = MeshExtractionMethod.fromOrdinal(newIndex)))
            }
        }

        addDropdown(
            label = "Default Export Mode",
            options = MeshExportMode.entries.map { it.displayName },
            selectedIndex = exp.mode.ordinal,
            hint = ParameterHints.exportMode
        ) { newIndex, _ ->
            updateConfig {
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
            updateConfig {
                it.copy(exportOptions = it.exportOptions.copy(poissonQuality = PoissonQualityPreset.fromOrdinal(newIndex)))
            }
        }

        addSwitch(
            label = "Auto-Remove Tabletop Plane",
            checked = exp.autoRemoveTabletop,
            hint = ParameterHints.autoRemoveTabletop
        ) { v ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(autoRemoveTabletop = v)) }
        }

        addSlider(
            label = "Base Trim Height",
            maxProgress = 40,
            initialProgress = (exp.planeCutHeightRatio * 100f).roundToInt().coerceIn(0, 40),
            valueColor = "#60A5FA",
            hint = ParameterHints.planeCutHeightRatio,
            formatValue = { p -> "$p%" }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(planeCutHeightRatio = p / 100f)) }
        }

        addSwitch(
            label = "Flat Base Cut",
            checked = exp.poissonFlatBaseCut,
            hint = ParameterHints.poissonFlatBaseCut
        ) { v ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(poissonFlatBaseCut = v)) }
        }

        addSlider(
            label = "Poisson Point Weight",
            maxProgress = 32,
            initialProgress = (exp.poissonPointWeight * 2f).roundToInt().coerceIn(0, 32),
            valueColor = "#60A5FA",
            hint = ParameterHints.poissonPointWeight,
            formatValue = { p -> String.format(Locale.US, "%.1f", p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(poissonPointWeight = p * 0.5f)) }
        }

        addSlider(
            label = "Poisson Samples Per Node",
            maxProgress = 14,
            initialProgress = ((exp.poissonSamplesPerNode - 1.0f) * 2f).roundToInt().coerceIn(0, 14),
            valueColor = "#60A5FA",
            hint = ParameterHints.poissonSamplesPerNode,
            formatValue = { p -> String.format(Locale.US, "%.1f", 1.0f + p * 0.5f) }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(poissonSamplesPerNode = 1.0f + p * 0.5f)) }
        }

        addSlider(
            label = "Poisson Bounding Scale",
            maxProgress = 49,
            initialProgress = ((exp.poissonScale - 1.01f) * 100f).roundToInt().coerceIn(0, 49),
            valueColor = "#60A5FA",
            hint = ParameterHints.poissonScale,
            formatValue = { p -> String.format(Locale.US, "%.2f", 1.01f + p * 0.01f) }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(poissonScale = 1.01f + p * 0.01f)) }
        }

        addSwitch(
            label = "Poisson Dirichlet Boundary",
            checked = exp.poissonDirichletBoundary,
            hint = ParameterHints.poissonDirichletBoundary
        ) { v ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(poissonDirichletBoundary = v)) }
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
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(shellThicknessMm = (4 + p).toFloat())) }
        }

        addSlider(
            label = "Shell Closing Radius",
            maxProgress = 20,
            initialProgress = exp.shellClosingRadiusMm.roundToInt().coerceIn(0, 20),
            valueColor = "#34D399",
            hint = ParameterHints.shellClosingRadiusMm,
            formatValue = { p -> "$p mm" }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(shellClosingRadiusMm = p.toFloat())) }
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
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(cutawayPaddingMm = p.toFloat())) }
        }

        addSwitch(
            label = "Seal Cutaway Pinholes",
            checked = exp.cutawaySealPinholes,
            hint = ParameterHints.cutawaySealPinholes
        ) { v ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(cutawaySealPinholes = v)) }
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
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(maxHoleBoundaryEdges = p * 50)) }
        }

        addSwitch(
            label = "Force Watertight (Standard TSDF)",
            checked = exp.forceWatertight,
            hint = ParameterHints.forceWatertight
        ) { v ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(forceWatertight = v)) }
        }

        addSlider(
            label = "Hole Fairing Iterations",
            maxProgress = 10,
            initialProgress = exp.holeFairingIterations.coerceIn(0, 10),
            valueColor = "#E0E7FF",
            hint = ParameterHints.holeFairingIterations,
            formatValue = { p -> "$p" }
        ) { p ->
            updateConfig { it.copy(exportOptions = it.exportOptions.copy(holeFairingIterations = p)) }
        }
    }

    // -------------------------------------------------------------------------
    // Reset Actions
    // -------------------------------------------------------------------------

    private fun handleResetSection() {
        val current = repository.config.value
        val defaults = current.activeProfile.applyTo(current)

        when (selectedCategory) {
            SettingsCategory.PROFILES -> Unit
            SettingsCategory.DEPTH_SCAN -> {
                val resetsScan = hasActiveKeyframes && current.qualityPreset != defaults.qualityPreset
                val applyReset = {
                    updateConfig {
                        it.copy(
                            qualityPreset = defaults.qualityPreset,
                            maxDepthMeters = defaults.maxDepthMeters,
                            minDepthMeters = defaults.minDepthMeters,
                            maxCachedKeyframesForReintegration = defaults.maxCachedKeyframesForReintegration,
                            depthRefinementMode = defaults.depthRefinementMode
                        )
                    }
                    renderCategory(selectedCategory)
                }
                if (resetsScan) {
                    showDarkConfirmDialog(
                        title = "Reset Depth & Scan?",
                        message = "Resetting Voxel Quality Preset to ${current.activeProfile.displayName} defaults will reset the captured TSDF volume when returning to the scanner.",
                        positiveLabel = "Reset Section",
                        onConfirm = applyReset
                    )
                } else {
                    applyReset()
                }
            }
            SettingsCategory.DISPLAY -> {
                updateConfig {
                    it.copy(
                        showMeshPreview = true,
                        showDepthPip = true,
                        previewMeshMaxTriangles = defaults.previewMeshMaxTriangles,
                        previewMeshKeyframeInterval = defaults.previewMeshKeyframeInterval,
                        previewMeshMinIntervalMs = defaults.previewMeshMinIntervalMs
                    )
                }
                renderCategory(selectedCategory)
            }
            SettingsCategory.BUNDLE_ADJUSTMENT -> {
                updateConfig { it.copy(baSettings = defaults.baSettings) }
                renderCategory(selectedCategory)
            }
            SettingsCategory.SEQUENTIAL_ICP -> {
                updateConfig { it.copy(sequentialIcpSettings = defaults.sequentialIcpSettings) }
                renderCategory(selectedCategory)
            }
            SettingsCategory.MULTI_VIEW -> {
                updateConfig {
                    it.copy(
                        maxSpatialRefBankSize = defaults.maxSpatialRefBankSize,
                        exportMultiViewRefinement = defaults.exportMultiViewRefinement
                    )
                }
                renderCategory(selectedCategory)
            }
            SettingsCategory.MESH_EXPORT -> {
                updateConfig {
                    it.copy(
                        meshSmoothingMode = defaults.meshSmoothingMode,
                        exportOptions = defaults.exportOptions
                    )
                }
                renderCategory(selectedCategory)
            }
        }
    }

    private fun promptResetAll() {
        val current = repository.config.value
        val defaults = current.activeProfile.applyTo(current)
        val resetsScan = hasActiveKeyframes && current.qualityPreset != defaults.qualityPreset
        val message = if (resetsScan) {
            "Restore all settings to the ${current.activeProfile.displayName} profile defaults? Because Voxel Quality Preset will change, your active TSDF volume will reset when returning to the scanner."
        } else {
            "Restore all settings to the ${current.activeProfile.displayName} profile defaults? Your Depth Model and HUD toggles will be preserved."
        }

        showDarkConfirmDialog(
            title = "Reset to ${current.activeProfile.displayName}?",
            message = message,
            positiveLabel = "Reset All",
            onConfirm = {
                repository.resetToActiveProfile()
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
