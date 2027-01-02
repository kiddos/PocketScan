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
    private const val KEY_ACTIVE_PROFILE = "scan.active_profile"
    private const val KEY_QUALITY_PRESET = "scan.quality_preset"
    private const val KEY_DEPTH_MODEL = "scan.depth_model"
    private const val KEY_MAX_DEPTH_M = "scan.max_depth_m"
    private const val KEY_MIN_DEPTH_M = "scan.min_depth_m"
    private const val KEY_MAX_CACHED_KEYFRAMES = "scan.max_cached_keyframes"
    private const val KEY_PREVIEW_MAX_TRIANGLES = "display.preview_max_triangles"
    private const val KEY_PREVIEW_KF_INTERVAL = "display.preview_kf_interval"
    private const val KEY_PREVIEW_MIN_INTERVAL_MS = "display.preview_min_interval_ms"
    private const val KEY_MAX_SPATIAL_REF_BANK_SIZE = "mv.max_spatial_ref_bank_size"
    private const val KEY_SHOW_DEPTH_PIP = "display.show_depth_pip"
    private const val KEY_SHOW_MESH_PREVIEW = "display.show_mesh_preview"
    private const val KEY_RECORD_ALL_KEYFRAMES = "scan.record_all_keyframes"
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
    private const val KEY_BA_SURFACE_DEPTH_GATE_MIN_M = "ba.surface_depth_gate_min_m"
    private const val KEY_BA_SURFACE_DEPTH_GATE_REL = "ba.surface_depth_gate_rel"
    private const val KEY_BA_SURFACE_DEPTH_WEIGHT_REF_M = "ba.surface_depth_weight_ref_m"
    private const val KEY_BA_LOOP_SURFACE_MAX_ANGLE_DEG = "ba.loop_surface_max_angle_deg"
    private const val KEY_BA_LOOP_SURFACE_MIN_COVIS = "ba.loop_surface_min_covis"
    private const val KEY_BA_LOOP_SURFACE_MIN_ANCHORS = "ba.loop_surface_min_anchors"
    private const val KEY_BA_MIN_AFFINE_SCALE = "ba.min_affine_scale"
    private const val KEY_BA_MIN_INV_DEPTH_M = "ba.min_inv_depth_m"
    private const val KEY_BA_MAX_AFFINE_SCALE = "ba.max_affine_scale"
    private const val KEY_BA_METRIC_ANCHOR_SIGMA = "ba.metric_anchor_sigma"
    private const val KEY_BA_SURFACE_PLANE_SIGMA_M = "ba.surface_plane_sigma_m"
    private const val KEY_BA_SURFACE_INV_DEPTH_SIGMA = "ba.surface_inv_depth_sigma"
    private const val KEY_BA_SURFACE_HUBER_DELTA = "ba.surface_huber_delta"
    private const val KEY_BA_SURFACE_LOOP_DCS_DELTA = "ba.surface_loop_dcs_delta"
    private const val KEY_BA_SURFACE_MIN_NORMAL_COS = "ba.surface_min_normal_cos"
    private const val KEY_BA_LOCAL_SURFACE_MIN_COVIS = "ba.local_surface_min_covis"
    private const val KEY_BA_NON_ADJ_SURFACE_MIN_COVIS = "ba.non_adj_surface_min_covis"

    // SequentialIcpSettings (18 fields)
    private const val KEY_ICP_ENABLED = "icp.enabled"
    private const val KEY_ICP_USE_GICP = "icp.use_gicp"
    private const val KEY_ICP_REL_SCALE = "icp.rel_scale"
    private const val KEY_ICP_USE_CERES = "icp.use_ceres_solver"
    private const val KEY_ICP_CERES_CAUCHY = "icp.ceres_use_cauchy_loss"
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
    private const val KEY_ICP_MIN_DEPTH_M = "icp.min_depth_m"
    private const val KEY_ICP_ENABLE_LOOP = "icp.enable_loop_icp"
    private const val KEY_ICP_LOOP_MAX_DEPTH_RMSE_M = "icp.loop_max_depth_rmse_m"
    private const val KEY_ICP_LOOP_MAX_SAME_GATE_RATIO = "icp.loop_max_same_gate_ratio"
    private const val KEY_ICP_LOOP_MIN_DEPTH_INLIERS = "icp.loop_min_depth_inliers"
    private const val KEY_ICP_LOOP_MAX_DELTA_T_M = "icp.loop_max_delta_t_m"
    private const val KEY_ICP_LOOP_MAX_DELTA_R_DEG = "icp.loop_max_delta_r_deg"
    private const val KEY_ICP_LOOP_REFINED_EDGE_WEIGHT = "icp.loop_refined_edge_weight"
    private const val KEY_ICP_MIN_SIFT_DOFS = "icp.min_sift_dofs"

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
    private const val KEY_MV_MIN_VALID_DEPTH_M = "mv.min_valid_depth_m"
    private const val KEY_MV_CONT_DEPTH_REL_TOL = "mv.cont_depth_rel_tol"
    private const val KEY_MV_COVIS_OVERLAP_REL_TOL = "mv.covis_overlap_rel_tol"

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
    private const val KEY_EXPORT_POISSON_POINT_WEIGHT = "export.poisson_point_weight"
    private const val KEY_EXPORT_POISSON_SAMPLES_PER_NODE = "export.poisson_samples_per_node"
    private const val KEY_EXPORT_POISSON_SCALE = "export.poisson_scale"
    private const val KEY_EXPORT_POISSON_DIRICHLET = "export.poisson_dirichlet_boundary"
    private const val KEY_EXPORT_HOLE_FAIRING_ITERS = "export.hole_fairing_iters"

    fun load(storage: ScanConfigStorage): ScanConfig {
        val d = ScanConfig()
        val dBa = d.baSettings
        val dIcp = d.sequentialIcpSettings
        val dMv = d.exportMultiViewRefinement
        val dExp = d.exportOptions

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
            globalIterations = storage.getInt(KEY_BA_GLOBAL_ITERS, dBa.globalIterations),
            surfaceDepthGateMinM = storage.getFloat(KEY_BA_SURFACE_DEPTH_GATE_MIN_M, dBa.surfaceDepthGateMinM).coerceIn(0.05f, 0.50f),
            surfaceDepthGateRel = storage.getFloat(KEY_BA_SURFACE_DEPTH_GATE_REL, dBa.surfaceDepthGateRel).coerceIn(0.02f, 0.25f),
            surfaceDepthWeightRefM = storage.getFloat(KEY_BA_SURFACE_DEPTH_WEIGHT_REF_M, dBa.surfaceDepthWeightRefM).coerceIn(0.25f, 2.50f),
            loopSurfaceMaxAngleDeg = storage.getFloat(KEY_BA_LOOP_SURFACE_MAX_ANGLE_DEG, dBa.loopSurfaceMaxAngleDeg).coerceIn(15.0f, 90.0f),
            loopSurfaceMinCovisibility = storage.getFloat(KEY_BA_LOOP_SURFACE_MIN_COVIS, dBa.loopSurfaceMinCovisibility).coerceIn(0.10f, 0.80f),
            loopSurfaceMinAnchors = storage.getInt(KEY_BA_LOOP_SURFACE_MIN_ANCHORS, dBa.loopSurfaceMinAnchors).coerceIn(4, 50),
            minAffineScale = storage.getFloat(KEY_BA_MIN_AFFINE_SCALE, dBa.minAffineScale).coerceIn(0.10f, 0.80f),
            minInvDepthM = storage.getFloat(KEY_BA_MIN_INV_DEPTH_M, dBa.minInvDepthM).coerceIn(0.05f, 0.50f),
            maxAffineScale = storage.getFloat(KEY_BA_MAX_AFFINE_SCALE, dBa.maxAffineScale).coerceIn(1.0f, 4.0f),
            metricAnchorSigma = storage.getFloat(KEY_BA_METRIC_ANCHOR_SIGMA, dBa.metricAnchorSigma).coerceIn(0.01f, 0.25f),
            surfacePlaneSigmaM = storage.getFloat(KEY_BA_SURFACE_PLANE_SIGMA_M, dBa.surfacePlaneSigmaM).coerceIn(0.01f, 0.20f),
            surfaceInvDepthSigma = storage.getFloat(KEY_BA_SURFACE_INV_DEPTH_SIGMA, dBa.surfaceInvDepthSigma).coerceIn(0.01f, 0.25f),
            surfaceHuberDelta = storage.getFloat(KEY_BA_SURFACE_HUBER_DELTA, dBa.surfaceHuberDelta).coerceIn(0.01f, 0.30f),
            surfaceLoopDcsDelta = storage.getFloat(KEY_BA_SURFACE_LOOP_DCS_DELTA, dBa.surfaceLoopDcsDelta).coerceIn(0.01f, 0.40f),
            surfaceMinNormalCos = storage.getFloat(KEY_BA_SURFACE_MIN_NORMAL_COS, dBa.surfaceMinNormalCos).coerceIn(0.10f, 0.95f),
            localSurfaceMinCovisibility = storage.getFloat(KEY_BA_LOCAL_SURFACE_MIN_COVIS, dBa.localSurfaceMinCovisibility).coerceIn(0.05f, 0.80f),
            nonAdjacentSurfaceMinCovisibility = storage.getFloat(KEY_BA_NON_ADJ_SURFACE_MIN_COVIS, dBa.nonAdjacentSurfaceMinCovisibility).coerceIn(0.10f, 0.85f)
        )

        val icp = SequentialIcpSettings(
            enabled = storage.getBoolean(KEY_ICP_ENABLED, dIcp.enabled),
            usePlaneToPlaneGicp = storage.getBoolean(KEY_ICP_USE_GICP, dIcp.usePlaneToPlaneGicp),
            enableRelativeDepthScale = storage.getBoolean(KEY_ICP_REL_SCALE, dIcp.enableRelativeDepthScale),
            useCeresSolver = storage.getBoolean(KEY_ICP_USE_CERES, dIcp.useCeresSolver),
            ceresUseCauchyLoss = storage.getBoolean(KEY_ICP_CERES_CAUCHY, dIcp.ceresUseCauchyLoss),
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
            edgeWeight = storage.getFloat(KEY_ICP_EDGE_WEIGHT, dIcp.edgeWeight),
            minIcpDepthM = storage.getFloat(KEY_ICP_MIN_DEPTH_M, dIcp.minIcpDepthM).coerceIn(0.02f, 0.50f),
            enableLoopIcp = storage.getBoolean(KEY_ICP_ENABLE_LOOP, dIcp.enableLoopIcp),
            loopMaxDepthRmseM = storage.getFloat(KEY_ICP_LOOP_MAX_DEPTH_RMSE_M, dIcp.loopMaxDepthRmseM).coerceIn(0.005f, 0.050f),
            loopMaxSameGateRmseRatio = storage.getFloat(KEY_ICP_LOOP_MAX_SAME_GATE_RATIO, dIcp.loopMaxSameGateRmseRatio).coerceIn(0.40f, 1.00f),
            loopMinDepthInliers = storage.getInt(KEY_ICP_LOOP_MIN_DEPTH_INLIERS, dIcp.loopMinDepthInliers).coerceIn(20, 200),
            loopMaxDeltaTranslationM = storage.getFloat(KEY_ICP_LOOP_MAX_DELTA_T_M, dIcp.loopMaxDeltaTranslationM).coerceIn(0.01f, 0.20f),
            loopMaxDeltaRotationDeg = storage.getFloat(KEY_ICP_LOOP_MAX_DELTA_R_DEG, dIcp.loopMaxDeltaRotationDeg).coerceIn(1.0f, 20.0f),
            loopRefinedEdgeWeight = storage.getFloat(KEY_ICP_LOOP_REFINED_EDGE_WEIGHT, dIcp.loopRefinedEdgeWeight).coerceIn(0.1f, 5.0f),
            minSiftWellConstrainedDofs = storage.getInt(KEY_ICP_MIN_SIFT_DOFS, dIcp.minSiftWellConstrainedDofs).coerceIn(1, 6)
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
            maxFusionShiftRel = storage.getFloat(KEY_MV_MAX_FUSION_SHIFT_REL, dMv.maxFusionShiftRel),
            minValidDepthM = storage.getFloat(KEY_MV_MIN_VALID_DEPTH_M, dMv.minValidDepthM).coerceIn(0.01f, 0.50f),
            contDepthRelTol = storage.getFloat(KEY_MV_CONT_DEPTH_REL_TOL, dMv.contDepthRelTol).coerceIn(0.02f, 0.40f),
            covisOverlapRelTol = storage.getFloat(KEY_MV_COVIS_OVERLAP_REL_TOL, dMv.covisOverlapRelTol).coerceIn(0.05f, 0.60f)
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
            cutawaySealPinholes = storage.getBoolean(KEY_EXPORT_CUTAWAY_SEAL_PINHOLES, dExp.cutawaySealPinholes),
            poissonPointWeight = storage.getFloat(KEY_EXPORT_POISSON_POINT_WEIGHT, dExp.poissonPointWeight).coerceIn(0.0f, 16.0f),
            poissonSamplesPerNode = storage.getFloat(KEY_EXPORT_POISSON_SAMPLES_PER_NODE, dExp.poissonSamplesPerNode).coerceIn(1.0f, 8.0f),
            poissonScale = storage.getFloat(KEY_EXPORT_POISSON_SCALE, dExp.poissonScale).coerceIn(1.01f, 1.50f),
            poissonDirichletBoundary = storage.getBoolean(KEY_EXPORT_POISSON_DIRICHLET, dExp.poissonDirichletBoundary),
            holeFairingIterations = storage.getInt(KEY_EXPORT_HOLE_FAIRING_ITERS, dExp.holeFairingIterations).coerceIn(0, 10)
        )

        val maxDepthM = storage.getFloat(KEY_MAX_DEPTH_M, d.maxDepthMeters).coerceIn(1.0f, 10.0f)
        val minDepthM = storage.getFloat(KEY_MIN_DEPTH_M, d.minDepthMeters).coerceIn(0.05f, (maxDepthM - 0.10f).coerceAtLeast(0.05f))

        return ScanConfig(
            activeProfile = ScanProfile.fromOrdinal(
                storage.getInt(KEY_ACTIVE_PROFILE, d.activeProfile.ordinal)
            ),
            qualityPreset = VoxelQualityPreset.fromOrdinal(
                storage.getInt(KEY_QUALITY_PRESET, d.qualityPreset.ordinal)
            ),
            depthModel = DepthModelType.fromOrdinal(
                storage.getInt(KEY_DEPTH_MODEL, d.depthModel.ordinal)
            ),
            maxDepthMeters = maxDepthM,
            minDepthMeters = minDepthM,
            maxCachedKeyframesForReintegration = storage.getInt(KEY_MAX_CACHED_KEYFRAMES, d.maxCachedKeyframesForReintegration).coerceIn(30, 600),
            previewMeshMaxTriangles = storage.getInt(KEY_PREVIEW_MAX_TRIANGLES, d.previewMeshMaxTriangles).coerceIn(5000, 150000),
            previewMeshKeyframeInterval = storage.getInt(KEY_PREVIEW_KF_INTERVAL, d.previewMeshKeyframeInterval).coerceIn(1, 20),
            previewMeshMinIntervalMs = storage.getInt(KEY_PREVIEW_MIN_INTERVAL_MS, d.previewMeshMinIntervalMs).coerceIn(250, 10000),
            maxSpatialRefBankSize = storage.getInt(KEY_MAX_SPATIAL_REF_BANK_SIZE, d.maxSpatialRefBankSize).coerceIn(4, 64),
            roiBox = d.roiBox,
            showDepthPip = storage.getBoolean(KEY_SHOW_DEPTH_PIP, d.showDepthPip),
            showMeshPreview = storage.getBoolean(KEY_SHOW_MESH_PREVIEW, d.showMeshPreview),
            recordAllKeyframes = storage.getBoolean(KEY_RECORD_ALL_KEYFRAMES, d.recordAllKeyframes),
            depthRefinementMode = DepthRefinementMode.fromOrdinal(
                storage.getInt(KEY_DEPTH_REFINEMENT_MODE, d.depthRefinementMode.ordinal)
            ),
            meshSmoothingMode = MeshSmoothingMode.fromOrdinal(
                storage.getInt(KEY_MESH_SMOOTHING_MODE, d.meshSmoothingMode.ordinal)
            ),
            exportOptions = exp,
            baSettings = ba,
            sequentialIcpSettings = icp,
            exportMultiViewRefinement = mv
        )
    }

    fun save(storage: ScanConfigStorage, config: ScanConfig) {
        val ba = config.baSettings
        val icp = config.sequentialIcpSettings
        val mv = config.exportMultiViewRefinement
        val exp = config.exportOptions

        storage.edit {
            putInt(KEY_ACTIVE_PROFILE, config.activeProfile.ordinal)
            putInt(KEY_QUALITY_PRESET, config.qualityPreset.ordinal)
            putInt(KEY_DEPTH_MODEL, config.depthModel.ordinal)
            putFloat(KEY_MAX_DEPTH_M, config.maxDepthMeters)
            putFloat(KEY_MIN_DEPTH_M, config.minDepthMeters)
            putInt(KEY_MAX_CACHED_KEYFRAMES, config.maxCachedKeyframesForReintegration)
            putInt(KEY_PREVIEW_MAX_TRIANGLES, config.previewMeshMaxTriangles)
            putInt(KEY_PREVIEW_KF_INTERVAL, config.previewMeshKeyframeInterval)
            putInt(KEY_PREVIEW_MIN_INTERVAL_MS, config.previewMeshMinIntervalMs)
            putInt(KEY_MAX_SPATIAL_REF_BANK_SIZE, config.maxSpatialRefBankSize)
            putBoolean(KEY_SHOW_DEPTH_PIP, config.showDepthPip)
            putBoolean(KEY_SHOW_MESH_PREVIEW, config.showMeshPreview)
            putBoolean(KEY_RECORD_ALL_KEYFRAMES, config.recordAllKeyframes)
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
            putFloat(KEY_BA_SURFACE_DEPTH_GATE_MIN_M, ba.surfaceDepthGateMinM)
            putFloat(KEY_BA_SURFACE_DEPTH_GATE_REL, ba.surfaceDepthGateRel)
            putFloat(KEY_BA_SURFACE_DEPTH_WEIGHT_REF_M, ba.surfaceDepthWeightRefM)
            putFloat(KEY_BA_LOOP_SURFACE_MAX_ANGLE_DEG, ba.loopSurfaceMaxAngleDeg)
            putFloat(KEY_BA_LOOP_SURFACE_MIN_COVIS, ba.loopSurfaceMinCovisibility)
            putInt(KEY_BA_LOOP_SURFACE_MIN_ANCHORS, ba.loopSurfaceMinAnchors)
            putFloat(KEY_BA_MIN_AFFINE_SCALE, ba.minAffineScale)
            putFloat(KEY_BA_MIN_INV_DEPTH_M, ba.minInvDepthM)
            putFloat(KEY_BA_MAX_AFFINE_SCALE, ba.maxAffineScale)
            putFloat(KEY_BA_METRIC_ANCHOR_SIGMA, ba.metricAnchorSigma)
            putFloat(KEY_BA_SURFACE_PLANE_SIGMA_M, ba.surfacePlaneSigmaM)
            putFloat(KEY_BA_SURFACE_INV_DEPTH_SIGMA, ba.surfaceInvDepthSigma)
            putFloat(KEY_BA_SURFACE_HUBER_DELTA, ba.surfaceHuberDelta)
            putFloat(KEY_BA_SURFACE_LOOP_DCS_DELTA, ba.surfaceLoopDcsDelta)
            putFloat(KEY_BA_SURFACE_MIN_NORMAL_COS, ba.surfaceMinNormalCos)
            putFloat(KEY_BA_LOCAL_SURFACE_MIN_COVIS, ba.localSurfaceMinCovisibility)
            putFloat(KEY_BA_NON_ADJ_SURFACE_MIN_COVIS, ba.nonAdjacentSurfaceMinCovisibility)

            putBoolean(KEY_ICP_ENABLED, icp.enabled)
            putBoolean(KEY_ICP_USE_GICP, icp.usePlaneToPlaneGicp)
            putBoolean(KEY_ICP_REL_SCALE, icp.enableRelativeDepthScale)
            putBoolean(KEY_ICP_USE_CERES, icp.useCeresSolver)
            putBoolean(KEY_ICP_CERES_CAUCHY, icp.ceresUseCauchyLoss)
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
            putFloat(KEY_ICP_MIN_DEPTH_M, icp.minIcpDepthM)
            putBoolean(KEY_ICP_ENABLE_LOOP, icp.enableLoopIcp)
            putFloat(KEY_ICP_LOOP_MAX_DEPTH_RMSE_M, icp.loopMaxDepthRmseM)
            putFloat(KEY_ICP_LOOP_MAX_SAME_GATE_RATIO, icp.loopMaxSameGateRmseRatio)
            putInt(KEY_ICP_LOOP_MIN_DEPTH_INLIERS, icp.loopMinDepthInliers)
            putFloat(KEY_ICP_LOOP_MAX_DELTA_T_M, icp.loopMaxDeltaTranslationM)
            putFloat(KEY_ICP_LOOP_MAX_DELTA_R_DEG, icp.loopMaxDeltaRotationDeg)
            putFloat(KEY_ICP_LOOP_REFINED_EDGE_WEIGHT, icp.loopRefinedEdgeWeight)
            putInt(KEY_ICP_MIN_SIFT_DOFS, icp.minSiftWellConstrainedDofs)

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
            putFloat(KEY_MV_MIN_VALID_DEPTH_M, mv.minValidDepthM)
            putFloat(KEY_MV_CONT_DEPTH_REL_TOL, mv.contDepthRelTol)
            putFloat(KEY_MV_COVIS_OVERLAP_REL_TOL, mv.covisOverlapRelTol)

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
            putFloat(KEY_EXPORT_POISSON_POINT_WEIGHT, exp.poissonPointWeight)
            putFloat(KEY_EXPORT_POISSON_SAMPLES_PER_NODE, exp.poissonSamplesPerNode)
            putFloat(KEY_EXPORT_POISSON_SCALE, exp.poissonScale)
            putBoolean(KEY_EXPORT_POISSON_DIRICHLET, exp.poissonDirichletBoundary)
            putInt(KEY_EXPORT_HOLE_FAIRING_ITERS, exp.holeFairingIterations)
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
    fun applyProfile(profile: ScanProfile): ScanConfig =
        update { profile.applyTo(it) }

    @Synchronized
    fun resetToActiveProfile(): ScanConfig =
        update { it.activeProfile.applyTo(it) }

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
