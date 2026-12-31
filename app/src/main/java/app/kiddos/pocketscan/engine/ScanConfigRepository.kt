package app.kiddos.pocketscan.engine

import android.content.Context
import android.content.SharedPreferences
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Abstraction over key-value persistence so [ScanConfigPrefsCodec] and
 * [ScanConfigRepository] can be unit-tested on the JVM without Robolectric.
 */
interface ScanConfigStorage {
    fun getBoolean(key: String, defaultValue: Boolean): Boolean
    fun getInt(key: String, defaultValue: Int): Int
    fun getFloat(key: String, defaultValue: Float): Float
    fun edit(block: Editor.() -> Unit)

    interface Editor {
        fun putBoolean(key: String, value: Boolean)
        fun putInt(key: String, value: Int)
        fun putFloat(key: String, value: Float)
        fun clear()
    }
}

private class SharedPreferencesStorage(
    private val prefs: SharedPreferences
) : ScanConfigStorage {
    override fun getBoolean(key: String, defaultValue: Boolean): Boolean =
        prefs.getBoolean(key, defaultValue)

    override fun getInt(key: String, defaultValue: Int): Int =
        prefs.getInt(key, defaultValue)

    override fun getFloat(key: String, defaultValue: Float): Float =
        prefs.getFloat(key, defaultValue)

    override fun edit(block: ScanConfigStorage.Editor.() -> Unit) {
        val spEditor = prefs.edit()
        val wrapper = object : ScanConfigStorage.Editor {
            override fun putBoolean(key: String, value: Boolean) {
                spEditor.putBoolean(key, value)
            }

            override fun putInt(key: String, value: Int) {
                spEditor.putInt(key, value)
            }

            override fun putFloat(key: String, value: Float) {
                spEditor.putFloat(key, value)
            }

            override fun clear() {
                spEditor.clear()
            }
        }
        wrapper.block()
        spEditor.apply()
    }
}

/**
 * Pure codec serializing every configurable field of [ScanConfig] to/from [ScanConfigStorage].
 */
object ScanConfigPrefsCodec {
    // Top-level ScanConfig
    private const val KEY_QUALITY_PRESET = "scan.quality_preset"
    private const val KEY_DEPTH_MODEL = "scan.depth_model"
    private const val KEY_MAX_DEPTH_M = "scan.max_depth_m"
    private const val KEY_SHOW_DEPTH_PIP = "display.show_depth_pip"
    private const val KEY_SHOW_MESH_PREVIEW = "display.show_mesh_preview"
    private const val KEY_DEPTH_REFINEMENT_MODE = "scan.depth_refinement_mode"
    private const val KEY_MESH_SMOOTHING_MODE = "mesh.smoothing_mode"

    // BaSettings (11 fields)
    private const val KEY_BA_ENABLED = "ba.enabled"
    private const val KEY_BA_ENABLE_GLOBAL = "ba.enable_global"
    private const val KEY_BA_LOCK_DEPTH_SHIFT = "ba.lock_depth_shift"
    private const val KEY_BA_COVIS_LOCAL = "ba.covis_local"
    private const val KEY_BA_ALLOW_UNVERIFIED_DRIFT = "ba.allow_unverified_drift"
    private const val KEY_BA_MAX_SCALE_DEV = "ba.max_scale_dev"
    private const val KEY_BA_SURFACE_WEIGHT = "ba.surface_weight"
    private const val KEY_BA_VIO_PRIOR = "ba.vio_prior"
    private const val KEY_BA_SLIDING_INTERVAL = "ba.sliding_interval"
    private const val KEY_BA_SLIDING_SIZE = "ba.sliding_size"
    private const val KEY_BA_GLOBAL_ITERS = "ba.global_iters"

    // SequentialIcpSettings (15 fields)
    private const val KEY_ICP_ENABLED = "icp.enabled"
    private const val KEY_ICP_USE_GICP = "icp.use_gicp"
    private const val KEY_ICP_REL_SCALE = "icp.rel_scale"
    private const val KEY_ICP_SIFT_RANSAC = "icp.sift_ransac"
    private const val KEY_ICP_LOOP_SIFT_RANSAC = "icp.loop_sift_ransac"
    private const val KEY_ICP_USE_AC_RANSAC = "icp.use_ac_ransac"
    private const val KEY_ICP_SIFT_REPROJ_WEIGHT = "icp.sift_reproj_weight"
    private const val KEY_ICP_MAX_CORR_DIST_M = "icp.max_corr_dist_m"
    private const val KEY_ICP_MAX_RMSE_M = "icp.max_rmse_m"
    private const val KEY_ICP_MAX_SAME_GATE_RATIO = "icp.max_same_gate_ratio"
    private const val KEY_ICP_MIN_INLIERS = "icp.min_inliers"
    private const val KEY_ICP_MIN_DOFS = "icp.min_dofs"
    private const val KEY_ICP_MAX_DELTA_T_M = "icp.max_delta_t_m"
    private const val KEY_ICP_MAX_DELTA_R_DEG = "icp.max_delta_r_deg"
    private const val KEY_ICP_EDGE_WEIGHT = "icp.edge_weight"

    // ExportMultiViewRefinementSettings (12 fields)
    private const val KEY_MV_ENABLED = "mv.enabled"
    private const val KEY_MV_MAX_NEIGHBORS = "mv.max_neighbors"
    private const val KEY_MV_MIN_BASELINE_M = "mv.min_baseline_m"
    private const val KEY_MV_MAX_NEIGHBOR_DIST_M = "mv.max_neighbor_dist_m"
    private const val KEY_MV_MIN_VIEW_COS = "mv.min_view_cos"
    private const val KEY_MV_FSV_REL_TOL = "mv.fsv_rel_tol"
    private const val KEY_MV_CONSIST_REL_TOL = "mv.consist_rel_tol"
    private const val KEY_MV_REPROJ_PX_TOL_256 = "mv.reproj_px_tol_256"
    private const val KEY_MV_MIN_FSV_REJECT_VIEWS = "mv.min_fsv_reject_views"
    private const val KEY_MV_MIN_UNSUPPORTED_OBS_VIEWS = "mv.min_unsupported_obs_views"
    private const val KEY_MV_ENABLE_CONSENSUS_FUSION = "mv.enable_consensus_fusion"
    private const val KEY_MV_MAX_FUSION_SHIFT_REL = "mv.max_fusion_shift_rel"

    // MeshExportOptions (12 fields)
    private const val KEY_EXPORT_MODE = "export.mode"
    private const val KEY_EXPORT_PLANE_CUT_RATIO = "export.plane_cut_ratio"
    private const val KEY_EXPORT_MAX_HOLE_EDGES = "export.max_hole_edges"
    private const val KEY_EXPORT_FORCE_WATERTIGHT = "export.force_watertight"
    private const val KEY_EXPORT_POISSON_QUALITY = "export.poisson_quality"
    private const val KEY_EXPORT_POISSON_FLAT_BASE = "export.poisson_flat_base"
    private const val KEY_EXPORT_EXTRACTION_METHOD = "export.extraction_method"
    private const val KEY_EXPORT_AUTO_REMOVE_TABLETOP = "export.auto_remove_tabletop"
    private const val KEY_EXPORT_SHELL_THICKNESS_MM = "export.shell_thickness_mm"
    private const val KEY_EXPORT_SHELL_CLOSING_MM = "export.shell_closing_mm"
    private const val KEY_EXPORT_CUTAWAY_PADDING_MM = "export.cutaway_padding_mm"
    private const val KEY_EXPORT_CUTAWAY_SEAL_PINHOLES = "export.cutaway_seal_pinholes"

    // TsdfVolumeSettings (14 fields)
    private const val KEY_TSDF_MIN_INTEGRATION_DEPTH_M = "tsdf.min_integration_depth_m"
    private const val KEY_TSDF_MV_CONSISTENCY_ENABLED = "tsdf.mv_consistency_enabled"
    private const val KEY_TSDF_CONSISTENCY_WINDOW_SIZE = "tsdf.consistency_window_size"
    private const val KEY_TSDF_MAX_SPATIAL_REF_BANK_SIZE = "tsdf.max_spatial_ref_bank_size"
    private const val KEY_TSDF_MAX_REL_DEPTH_DIFF = "tsdf.max_rel_depth_diff"
    private const val KEY_TSDF_FAR_DEPTH_START_M = "tsdf.far_depth_start_m"
    private const val KEY_TSDF_FAR_DEPTH_SLOPE_PER_M = "tsdf.far_depth_slope_per_m"
    private const val KEY_TSDF_FAR_DEPTH_MAX_BOOST = "tsdf.far_depth_max_boost"
    private const val KEY_TSDF_EXTRACT_WEIGHT_LOW_KF_THR = "tsdf.extract_weight_low_kf_thr"
    private const val KEY_TSDF_EXTRACT_WEIGHT_MID_KF_THR = "tsdf.extract_weight_mid_kf_thr"
    private const val KEY_TSDF_EXTRACT_WEIGHT_LOW_KF = "tsdf.extract_weight_low_kf"
    private const val KEY_TSDF_EXTRACT_WEIGHT_MID_KF = "tsdf.extract_weight_mid_kf"
    private const val KEY_TSDF_EXTRACT_WEIGHT_HIGH_KF = "tsdf.extract_weight_high_kf"
    private const val KEY_TSDF_EXTRACT_WEIGHT_LARGE_SCENE = "tsdf.extract_weight_large_scene"

    // MeshPostProcessSettings (8 fields)
    private const val KEY_PP_MAX_MESH_TRIANGLES = "postproc.max_mesh_triangles"
    private const val KEY_PP_ENABLE_AREA_SCALED_BUDGET = "postproc.enable_area_scaled_budget"
    private const val KEY_PP_AREA_SCALE_MIN_M2 = "postproc.area_scale_min_m2"
    private const val KEY_PP_AREA_SCALE_MAX_M2 = "postproc.area_scale_max_m2"
    private const val KEY_PP_MAX_AREA_SCALED_TRIANGLES = "postproc.max_area_scaled_triangles"
    private const val KEY_PP_MIN_CLUSTER_REMOVAL_TRIS = "postproc.min_cluster_removal_tris"
    private const val KEY_PP_MAX_CLUSTER_REMOVAL_TRIS = "postproc.max_cluster_removal_tris"
    private const val KEY_PP_CLUSTER_REMOVAL_MAX_TRI_DIV = "postproc.cluster_removal_max_tri_div"

    fun load(storage: ScanConfigStorage): ScanConfig {
        val d = ScanConfig()
        val dBa = d.baSettings
        val dIcp = d.sequentialIcpSettings
        val dMv = d.exportMultiViewRefinement
        val dExp = d.exportOptions
        val dTsdf = d.tsdfVolumeSettings
        val dPp = d.meshPostProcessSettings

        val ba = BaSettings(
            enabled = storage.getBoolean(KEY_BA_ENABLED, dBa.enabled),
            enableGlobalBa = storage.getBoolean(KEY_BA_ENABLE_GLOBAL, dBa.enableGlobalBa),
            lockDepthShift = storage.getBoolean(KEY_BA_LOCK_DEPTH_SHIFT, dBa.lockDepthShift),
            useCovisibilityLocalBa = storage.getBoolean(KEY_BA_COVIS_LOCAL, dBa.useCovisibilityLocalBa),
            allowUnverifiedSurfacePoseDrift = storage.getBoolean(
                KEY_BA_ALLOW_UNVERIFIED_DRIFT,
                dBa.allowUnverifiedSurfacePoseDrift
            ),
            maxScaleDeviation = storage.getFloat(KEY_BA_MAX_SCALE_DEV, dBa.maxScaleDeviation),
            surfaceWeightScale = storage.getFloat(KEY_BA_SURFACE_WEIGHT, dBa.surfaceWeightScale),
            vioPriorScale = storage.getFloat(KEY_BA_VIO_PRIOR, dBa.vioPriorScale),
            slidingWindowInterval = storage.getInt(KEY_BA_SLIDING_INTERVAL, dBa.slidingWindowInterval),
            slidingWindowSize = storage.getInt(KEY_BA_SLIDING_SIZE, dBa.slidingWindowSize),
            globalIterations = storage.getInt(KEY_BA_GLOBAL_ITERS, dBa.globalIterations)
        )

        val icp = SequentialIcpSettings(
            enabled = storage.getBoolean(KEY_ICP_ENABLED, dIcp.enabled),
            usePlaneToPlaneGicp = storage.getBoolean(KEY_ICP_USE_GICP, dIcp.usePlaneToPlaneGicp),
            enableRelativeDepthScale = storage.getBoolean(KEY_ICP_REL_SCALE, dIcp.enableRelativeDepthScale),
            enableSiftRansac = storage.getBoolean(KEY_ICP_SIFT_RANSAC, dIcp.enableSiftRansac),
            enableLoopSiftRansac = storage.getBoolean(KEY_ICP_LOOP_SIFT_RANSAC, dIcp.enableLoopSiftRansac),
            useAcRansac = storage.getBoolean(KEY_ICP_USE_AC_RANSAC, dIcp.useAcRansac),
            siftReprojWeight = storage.getFloat(KEY_ICP_SIFT_REPROJ_WEIGHT, dIcp.siftReprojWeight),
            maxCorrespondenceDistM = storage.getFloat(KEY_ICP_MAX_CORR_DIST_M, dIcp.maxCorrespondenceDistM),
            maxRmseM = storage.getFloat(KEY_ICP_MAX_RMSE_M, dIcp.maxRmseM),
            maxSameGateRmseRatio = storage.getFloat(KEY_ICP_MAX_SAME_GATE_RATIO, dIcp.maxSameGateRmseRatio),
            minInliers = storage.getInt(KEY_ICP_MIN_INLIERS, dIcp.minInliers),
            minWellConstrainedDofs = storage.getInt(KEY_ICP_MIN_DOFS, dIcp.minWellConstrainedDofs),
            maxDeltaTranslationM = storage.getFloat(KEY_ICP_MAX_DELTA_T_M, dIcp.maxDeltaTranslationM),
            maxDeltaRotationDeg = storage.getFloat(KEY_ICP_MAX_DELTA_R_DEG, dIcp.maxDeltaRotationDeg),
            edgeWeight = storage.getFloat(KEY_ICP_EDGE_WEIGHT, dIcp.edgeWeight)
        )

        val mv = ExportMultiViewRefinementSettings(
            enabled = storage.getBoolean(KEY_MV_ENABLED, dMv.enabled),
            maxNeighbors = storage.getInt(KEY_MV_MAX_NEIGHBORS, dMv.maxNeighbors),
            minBaselineM = storage.getFloat(KEY_MV_MIN_BASELINE_M, dMv.minBaselineM),
            maxNeighborDistM = storage.getFloat(KEY_MV_MAX_NEIGHBOR_DIST_M, dMv.maxNeighborDistM),
            minViewCos = storage.getFloat(KEY_MV_MIN_VIEW_COS, dMv.minViewCos),
            fsvRelTol = storage.getFloat(KEY_MV_FSV_REL_TOL, dMv.fsvRelTol),
            consistRelTol = storage.getFloat(KEY_MV_CONSIST_REL_TOL, dMv.consistRelTol),
            reprojPxTol256 = storage.getFloat(KEY_MV_REPROJ_PX_TOL_256, dMv.reprojPxTol256),
            minFsvRejectViews = storage.getInt(KEY_MV_MIN_FSV_REJECT_VIEWS, dMv.minFsvRejectViews),
            minUnsupportedObsViews = storage.getInt(KEY_MV_MIN_UNSUPPORTED_OBS_VIEWS, dMv.minUnsupportedObsViews),
            enableConsensusFusion = storage.getBoolean(KEY_MV_ENABLE_CONSENSUS_FUSION, dMv.enableConsensusFusion),
            maxFusionShiftRel = storage.getFloat(KEY_MV_MAX_FUSION_SHIFT_REL, dMv.maxFusionShiftRel)
        )

        val exp = MeshExportOptions(
            mode = MeshExportMode.fromOrdinal(storage.getInt(KEY_EXPORT_MODE, dExp.mode.ordinal)),
            planeCutHeightRatio = storage.getFloat(KEY_EXPORT_PLANE_CUT_RATIO, dExp.planeCutHeightRatio),
            maxHoleBoundaryEdges = storage.getInt(KEY_EXPORT_MAX_HOLE_EDGES, dExp.maxHoleBoundaryEdges),
            forceWatertight = storage.getBoolean(KEY_EXPORT_FORCE_WATERTIGHT, dExp.forceWatertight),
            poissonQuality = PoissonQualityPreset.fromOrdinal(
                storage.getInt(KEY_EXPORT_POISSON_QUALITY, dExp.poissonQuality.ordinal)
            ),
            poissonFlatBaseCut = storage.getBoolean(KEY_EXPORT_POISSON_FLAT_BASE, dExp.poissonFlatBaseCut),
            extractionMethod = MeshExtractionMethod.fromOrdinal(
                storage.getInt(KEY_EXPORT_EXTRACTION_METHOD, dExp.extractionMethod.ordinal)
            ),
            autoRemoveTabletop = storage.getBoolean(KEY_EXPORT_AUTO_REMOVE_TABLETOP, dExp.autoRemoveTabletop),
            shellThicknessMm = storage.getFloat(KEY_EXPORT_SHELL_THICKNESS_MM, dExp.shellThicknessMm),
            shellClosingRadiusMm = storage.getFloat(KEY_EXPORT_SHELL_CLOSING_MM, dExp.shellClosingRadiusMm),
            cutawayPaddingMm = storage.getFloat(KEY_EXPORT_CUTAWAY_PADDING_MM, dExp.cutawayPaddingMm),
            cutawaySealPinholes = storage.getBoolean(KEY_EXPORT_CUTAWAY_SEAL_PINHOLES, dExp.cutawaySealPinholes)
        )

        val tsdf = TsdfVolumeSettings(
            minIntegrationDepthM = storage.getFloat(KEY_TSDF_MIN_INTEGRATION_DEPTH_M, dTsdf.minIntegrationDepthM),
            multiViewConsistencyEnabled = storage.getBoolean(
                KEY_TSDF_MV_CONSISTENCY_ENABLED,
                dTsdf.multiViewConsistencyEnabled
            ),
            consistencyWindowSize = storage.getInt(KEY_TSDF_CONSISTENCY_WINDOW_SIZE, dTsdf.consistencyWindowSize),
            maxSpatialRefBankSize = storage.getInt(KEY_TSDF_MAX_SPATIAL_REF_BANK_SIZE, dTsdf.maxSpatialRefBankSize),
            maxRelativeDepthDiff = storage.getFloat(KEY_TSDF_MAX_REL_DEPTH_DIFF, dTsdf.maxRelativeDepthDiff),
            consistencyFarDepthStartM = storage.getFloat(KEY_TSDF_FAR_DEPTH_START_M, dTsdf.consistencyFarDepthStartM),
            consistencyFarDepthSlopePerM = storage.getFloat(
                KEY_TSDF_FAR_DEPTH_SLOPE_PER_M,
                dTsdf.consistencyFarDepthSlopePerM
            ),
            consistencyFarDepthMaxBoost = storage.getFloat(
                KEY_TSDF_FAR_DEPTH_MAX_BOOST,
                dTsdf.consistencyFarDepthMaxBoost
            ),
            extractWeightLowKfThreshold = storage.getInt(
                KEY_TSDF_EXTRACT_WEIGHT_LOW_KF_THR,
                dTsdf.extractWeightLowKfThreshold
            ),
            extractWeightMidKfThreshold = storage.getInt(
                KEY_TSDF_EXTRACT_WEIGHT_MID_KF_THR,
                dTsdf.extractWeightMidKfThreshold
            ),
            extractWeightLowKf = storage.getFloat(KEY_TSDF_EXTRACT_WEIGHT_LOW_KF, dTsdf.extractWeightLowKf),
            extractWeightMidKf = storage.getFloat(KEY_TSDF_EXTRACT_WEIGHT_MID_KF, dTsdf.extractWeightMidKf),
            extractWeightHighKf = storage.getFloat(KEY_TSDF_EXTRACT_WEIGHT_HIGH_KF, dTsdf.extractWeightHighKf),
            extractWeightLargeScene = storage.getFloat(
                KEY_TSDF_EXTRACT_WEIGHT_LARGE_SCENE,
                dTsdf.extractWeightLargeScene
            )
        )

        val pp = MeshPostProcessSettings(
            maxMeshTriangles = storage.getInt(KEY_PP_MAX_MESH_TRIANGLES, dPp.maxMeshTriangles),
            enableAreaScaledTriangleBudget = storage.getBoolean(
                KEY_PP_ENABLE_AREA_SCALED_BUDGET,
                dPp.enableAreaScaledTriangleBudget
            ),
            areaScaleMinM2 = storage.getFloat(KEY_PP_AREA_SCALE_MIN_M2, dPp.areaScaleMinM2),
            areaScaleMaxM2 = storage.getFloat(KEY_PP_AREA_SCALE_MAX_M2, dPp.areaScaleMaxM2),
            maxAreaScaledTriangles = storage.getInt(KEY_PP_MAX_AREA_SCALED_TRIANGLES, dPp.maxAreaScaledTriangles),
            minClusterRemovalTriangles = storage.getInt(
                KEY_PP_MIN_CLUSTER_REMOVAL_TRIS,
                dPp.minClusterRemovalTriangles
            ),
            maxClusterRemovalTriangles = storage.getInt(
                KEY_PP_MAX_CLUSTER_REMOVAL_TRIS,
                dPp.maxClusterRemovalTriangles
            ),
            clusterRemovalMaxTriDivisor = storage.getInt(
                KEY_PP_CLUSTER_REMOVAL_MAX_TRI_DIV,
                dPp.clusterRemovalMaxTriDivisor
            )
        )

        return ScanConfig(
            qualityPreset = VoxelQualityPreset.fromOrdinal(
                storage.getInt(KEY_QUALITY_PRESET, d.qualityPreset.ordinal)
            ),
            depthModel = DepthModelType.fromOrdinal(
                storage.getInt(KEY_DEPTH_MODEL, d.depthModel.ordinal)
            ),
            maxDepthMeters = storage.getFloat(KEY_MAX_DEPTH_M, d.maxDepthMeters),
            roiBox = d.roiBox,
            showDepthPip = storage.getBoolean(KEY_SHOW_DEPTH_PIP, d.showDepthPip),
            showMeshPreview = storage.getBoolean(KEY_SHOW_MESH_PREVIEW, d.showMeshPreview),
            depthRefinementMode = DepthRefinementMode.fromOrdinal(
                storage.getInt(KEY_DEPTH_REFINEMENT_MODE, d.depthRefinementMode.ordinal)
            ),
            meshSmoothingMode = MeshSmoothingMode.fromOrdinal(
                storage.getInt(KEY_MESH_SMOOTHING_MODE, d.meshSmoothingMode.ordinal)
            ),
            exportOptions = exp,
            baSettings = ba,
            sequentialIcpSettings = icp,
            exportMultiViewRefinement = mv,
            tsdfVolumeSettings = tsdf,
            meshPostProcessSettings = pp
        )
    }

    fun save(storage: ScanConfigStorage, config: ScanConfig) {
        val ba = config.baSettings
        val icp = config.sequentialIcpSettings
        val mv = config.exportMultiViewRefinement
        val exp = config.exportOptions
        val tsdf = config.tsdfVolumeSettings
        val pp = config.meshPostProcessSettings

        storage.edit {
            putInt(KEY_QUALITY_PRESET, config.qualityPreset.ordinal)
            putInt(KEY_DEPTH_MODEL, config.depthModel.ordinal)
            putFloat(KEY_MAX_DEPTH_M, config.maxDepthMeters)
            putBoolean(KEY_SHOW_DEPTH_PIP, config.showDepthPip)
            putBoolean(KEY_SHOW_MESH_PREVIEW, config.showMeshPreview)
            putInt(KEY_DEPTH_REFINEMENT_MODE, config.depthRefinementMode.ordinal)
            putInt(KEY_MESH_SMOOTHING_MODE, config.meshSmoothingMode.ordinal)

            putBoolean(KEY_BA_ENABLED, ba.enabled)
            putBoolean(KEY_BA_ENABLE_GLOBAL, ba.enableGlobalBa)
            putBoolean(KEY_BA_LOCK_DEPTH_SHIFT, ba.lockDepthShift)
            putBoolean(KEY_BA_COVIS_LOCAL, ba.useCovisibilityLocalBa)
            putBoolean(KEY_BA_ALLOW_UNVERIFIED_DRIFT, ba.allowUnverifiedSurfacePoseDrift)
            putFloat(KEY_BA_MAX_SCALE_DEV, ba.maxScaleDeviation)
            putFloat(KEY_BA_SURFACE_WEIGHT, ba.surfaceWeightScale)
            putFloat(KEY_BA_VIO_PRIOR, ba.vioPriorScale)
            putInt(KEY_BA_SLIDING_INTERVAL, ba.slidingWindowInterval)
            putInt(KEY_BA_SLIDING_SIZE, ba.slidingWindowSize)
            putInt(KEY_BA_GLOBAL_ITERS, ba.globalIterations)

            putBoolean(KEY_ICP_ENABLED, icp.enabled)
            putBoolean(KEY_ICP_USE_GICP, icp.usePlaneToPlaneGicp)
            putBoolean(KEY_ICP_REL_SCALE, icp.enableRelativeDepthScale)
            putBoolean(KEY_ICP_SIFT_RANSAC, icp.enableSiftRansac)
            putBoolean(KEY_ICP_LOOP_SIFT_RANSAC, icp.enableLoopSiftRansac)
            putBoolean(KEY_ICP_USE_AC_RANSAC, icp.useAcRansac)
            putFloat(KEY_ICP_SIFT_REPROJ_WEIGHT, icp.siftReprojWeight)
            putFloat(KEY_ICP_MAX_CORR_DIST_M, icp.maxCorrespondenceDistM)
            putFloat(KEY_ICP_MAX_RMSE_M, icp.maxRmseM)
            putFloat(KEY_ICP_MAX_SAME_GATE_RATIO, icp.maxSameGateRmseRatio)
            putInt(KEY_ICP_MIN_INLIERS, icp.minInliers)
            putInt(KEY_ICP_MIN_DOFS, icp.minWellConstrainedDofs)
            putFloat(KEY_ICP_MAX_DELTA_T_M, icp.maxDeltaTranslationM)
            putFloat(KEY_ICP_MAX_DELTA_R_DEG, icp.maxDeltaRotationDeg)
            putFloat(KEY_ICP_EDGE_WEIGHT, icp.edgeWeight)

            putBoolean(KEY_MV_ENABLED, mv.enabled)
            putInt(KEY_MV_MAX_NEIGHBORS, mv.maxNeighbors)
            putFloat(KEY_MV_MIN_BASELINE_M, mv.minBaselineM)
            putFloat(KEY_MV_MAX_NEIGHBOR_DIST_M, mv.maxNeighborDistM)
            putFloat(KEY_MV_MIN_VIEW_COS, mv.minViewCos)
            putFloat(KEY_MV_FSV_REL_TOL, mv.fsvRelTol)
            putFloat(KEY_MV_CONSIST_REL_TOL, mv.consistRelTol)
            putFloat(KEY_MV_REPROJ_PX_TOL_256, mv.reprojPxTol256)
            putInt(KEY_MV_MIN_FSV_REJECT_VIEWS, mv.minFsvRejectViews)
            putInt(KEY_MV_MIN_UNSUPPORTED_OBS_VIEWS, mv.minUnsupportedObsViews)
            putBoolean(KEY_MV_ENABLE_CONSENSUS_FUSION, mv.enableConsensusFusion)
            putFloat(KEY_MV_MAX_FUSION_SHIFT_REL, mv.maxFusionShiftRel)

            putInt(KEY_EXPORT_MODE, exp.mode.ordinal)
            putFloat(KEY_EXPORT_PLANE_CUT_RATIO, exp.planeCutHeightRatio)
            putInt(KEY_EXPORT_MAX_HOLE_EDGES, exp.maxHoleBoundaryEdges)
            putBoolean(KEY_EXPORT_FORCE_WATERTIGHT, exp.forceWatertight)
            putInt(KEY_EXPORT_POISSON_QUALITY, exp.poissonQuality.ordinal)
            putBoolean(KEY_EXPORT_POISSON_FLAT_BASE, exp.poissonFlatBaseCut)
            putInt(KEY_EXPORT_EXTRACTION_METHOD, exp.extractionMethod.ordinal)
            putBoolean(KEY_EXPORT_AUTO_REMOVE_TABLETOP, exp.autoRemoveTabletop)
            putFloat(KEY_EXPORT_SHELL_THICKNESS_MM, exp.shellThicknessMm)
            putFloat(KEY_EXPORT_SHELL_CLOSING_MM, exp.shellClosingRadiusMm)
            putFloat(KEY_EXPORT_CUTAWAY_PADDING_MM, exp.cutawayPaddingMm)
            putBoolean(KEY_EXPORT_CUTAWAY_SEAL_PINHOLES, exp.cutawaySealPinholes)

            putFloat(KEY_TSDF_MIN_INTEGRATION_DEPTH_M, tsdf.minIntegrationDepthM)
            putBoolean(KEY_TSDF_MV_CONSISTENCY_ENABLED, tsdf.multiViewConsistencyEnabled)
            putInt(KEY_TSDF_CONSISTENCY_WINDOW_SIZE, tsdf.consistencyWindowSize)
            putInt(KEY_TSDF_MAX_SPATIAL_REF_BANK_SIZE, tsdf.maxSpatialRefBankSize)
            putFloat(KEY_TSDF_MAX_REL_DEPTH_DIFF, tsdf.maxRelativeDepthDiff)
            putFloat(KEY_TSDF_FAR_DEPTH_START_M, tsdf.consistencyFarDepthStartM)
            putFloat(KEY_TSDF_FAR_DEPTH_SLOPE_PER_M, tsdf.consistencyFarDepthSlopePerM)
            putFloat(KEY_TSDF_FAR_DEPTH_MAX_BOOST, tsdf.consistencyFarDepthMaxBoost)
            putInt(KEY_TSDF_EXTRACT_WEIGHT_LOW_KF_THR, tsdf.extractWeightLowKfThreshold)
            putInt(KEY_TSDF_EXTRACT_WEIGHT_MID_KF_THR, tsdf.extractWeightMidKfThreshold)
            putFloat(KEY_TSDF_EXTRACT_WEIGHT_LOW_KF, tsdf.extractWeightLowKf)
            putFloat(KEY_TSDF_EXTRACT_WEIGHT_MID_KF, tsdf.extractWeightMidKf)
            putFloat(KEY_TSDF_EXTRACT_WEIGHT_HIGH_KF, tsdf.extractWeightHighKf)
            putFloat(KEY_TSDF_EXTRACT_WEIGHT_LARGE_SCENE, tsdf.extractWeightLargeScene)

            putInt(KEY_PP_MAX_MESH_TRIANGLES, pp.maxMeshTriangles)
            putBoolean(KEY_PP_ENABLE_AREA_SCALED_BUDGET, pp.enableAreaScaledTriangleBudget)
            putFloat(KEY_PP_AREA_SCALE_MIN_M2, pp.areaScaleMinM2)
            putFloat(KEY_PP_AREA_SCALE_MAX_M2, pp.areaScaleMaxM2)
            putInt(KEY_PP_MAX_AREA_SCALED_TRIANGLES, pp.maxAreaScaledTriangles)
            putInt(KEY_PP_MIN_CLUSTER_REMOVAL_TRIS, pp.minClusterRemovalTriangles)
            putInt(KEY_PP_MAX_CLUSTER_REMOVAL_TRIS, pp.maxClusterRemovalTriangles)
            putInt(KEY_PP_CLUSTER_REMOVAL_MAX_TRI_DIV, pp.clusterRemovalMaxTriDivisor)
        }
    }
}

/**
 * Single source of truth for [ScanConfig], persisted in `SharedPreferences`
 * (`pocketscan_config`) and observed via [config].
 */
class ScanConfigRepository internal constructor(
    private val storage: ScanConfigStorage
) {
    private val _config = MutableStateFlow(ScanConfigPrefsCodec.load(storage))
    val config: StateFlow<ScanConfig> = _config.asStateFlow()

    @Synchronized
    fun update(transform: (ScanConfig) -> ScanConfig): ScanConfig {
        val next = transform(_config.value)
        _config.value = next
        ScanConfigPrefsCodec.save(storage, next)
        return next
    }

    @Synchronized
    fun resetAll(): ScanConfig {
        val defaults = ScanConfig()
        _config.value = defaults
        storage.edit { clear() }
        ScanConfigPrefsCodec.save(storage, defaults)
        return defaults
    }

    companion object {
        const val PREFS_NAME = "pocketscan_config"

        @Volatile
        private var instance: ScanConfigRepository? = null

        fun getInstance(context: Context): ScanConfigRepository {
            return instance ?: synchronized(this) {
                instance ?: ScanConfigRepository(
                    SharedPreferencesStorage(
                        context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
                    )
                ).also { instance = it }
            }
        }
    }
}
