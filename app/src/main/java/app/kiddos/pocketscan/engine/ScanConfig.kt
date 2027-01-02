package app.kiddos.pocketscan.engine

import kotlin.math.max
import kotlin.math.min

/**
 * Voxel resolution presets for Open3D `ScalableTSDFVolume` integration (Phase 5.3.1).
 *
 * - [HIGH_DETAIL]: 4.0 mm voxel size, 20.0 mm truncation distance
 * - [BALANCED]: 6.0 mm voxel size, 30.0 mm truncation distance
 * - [FAST]: 10.0 mm voxel size, 50.0 mm truncation distance
 * - [LARGE_SCALE]: 20.0 mm voxel size, 100.0 mm truncation distance
 */
enum class VoxelQualityPreset(
    val displayName: String,
    val voxelSizeMeters: Float,
    val sdfTruncMeters: Float
) {
    HIGH_DETAIL(
        displayName = "High Detail (4.0 mm)",
        voxelSizeMeters = 0.0040f,
        sdfTruncMeters = 0.0200f
    ),
    BALANCED(
        displayName = "Balanced (6.0 mm)",
        voxelSizeMeters = 0.0060f,
        sdfTruncMeters = 0.0300f
    ),
    FAST(
        displayName = "Fast (10.0 mm)",
        voxelSizeMeters = 0.0100f,
        sdfTruncMeters = 0.0500f
    ),
    LARGE_SCALE(
        displayName = "Large Scale (20.0 mm)",
        voxelSizeMeters = 0.0200f,
        sdfTruncMeters = 0.1000f
    );

    companion object {
        fun fromOrdinal(index: Int): VoxelQualityPreset =
            entries.getOrElse(index) { BALANCED }
    }
}

/**
 * On-device monocular depth estimation model selector (Phase 5.3.1).
 */
enum class DepthModelType(
    val displayName: String,
    val assetPath: String,
    val inputResolution: Int
) {
    DEPTH_ANYTHING_V2_SMALL(
        displayName = "Depth Anything V2 Small (High-Detail, 518px)",
        assetPath = "models/depth_anything_v2_small_fp16.tflite",
        inputResolution = 518
    ),
    DISTILL_ANY_DEPTH_SMALL(
        displayName = "Distill-Any-Depth Small (Sharp, 518px)",
        assetPath = "models/distill_any_depth_small_fp16.tflite",
        inputResolution = 518
    ),
    MOGE_2_VITS(
        displayName = "MoGe-2 ViT-S (Metric Geometry, 448px)",
        assetPath = "models/moge_2_vits_normal.tflite",
        inputResolution = 448
    ),
    DEPTH_PRO_2_SMALL(
        displayName = "Depth Pro 2 Small (512px, Research)",
        assetPath = "models/depth_pro_2_small_512.tflite",
        inputResolution = 512
    ),
    DEPTH_ANYTHING_3_SMALL(
        displayName = "Depth Anything 3 Small (504px, Direct Depth)",
        assetPath = "models/da3_small_504.tflite",
        inputResolution = 504
    ),
    ARCORE_HARDWARE_DEPTH(
        displayName = "ARCore Native Depth (Hardware 30 FPS, ~0ms)",
        assetPath = "arcore_hardware_depth",
        inputResolution = 256
    );

    companion object {
        fun fromOrdinal(index: Int): DepthModelType =
            entries.getOrElse(index) { DEPTH_ANYTHING_V2_SMALL }
    }
}

/**
 * 3D Region-of-Interest (ROI) axis-aligned bounding box in world coordinates (meters).
 */
data class RoiBoundingBox(
    val minX: Float = -2.50f,
    val minY: Float = -2.00f,
    val minZ: Float = -1.50f,
    val maxX: Float = 2.50f,
    val maxY: Float = 2.00f,
    val maxZ: Float = 4.50f
) {
    val widthMeters: Float get() = max(0.05f, maxX - minX)
    val heightMeters: Float get() = max(0.05f, maxY - minY)
    val depthMeters: Float get() = max(0.05f, maxZ - minZ)

    fun scaledUniformly(scaleFactor: Float, minHalfExtent: Float = 0.25f, maxHalfExtent: Float = 3.50f): RoiBoundingBox {
        val cx = 0.5f * (minX + maxX)
        val cy = 0.5f * (minY + maxY)
        val cz = 0.5f * (minZ + maxZ)
        val hx = (0.5f * widthMeters * scaleFactor).coerceIn(minHalfExtent, maxHalfExtent)
        val hy = (0.5f * heightMeters * scaleFactor).coerceIn(minHalfExtent, maxHalfExtent)
        val hz = (0.5f * depthMeters * scaleFactor).coerceIn(minHalfExtent, maxHalfExtent)
        return RoiBoundingBox(
            minX = cx - hx,
            minY = cy - hy,
            minZ = cz - hz,
            maxX = cx + hx,
            maxY = cy + hy,
            maxZ = cz + hz
        )
    }

    companion object {
        fun fromHalfExtents(
            halfWidthX: Float,
            halfHeightY: Float,
            halfDepthZ: Float,
            centerX: Float = 0.0f,
            centerY: Float = 0.0f,
            centerZ: Float = 0.0f
        ): RoiBoundingBox {
            val hx = max(0.10f, min(1.50f, halfWidthX))
            val hy = max(0.10f, min(1.50f, halfHeightY))
            val hz = max(0.10f, min(1.50f, halfDepthZ))
            return RoiBoundingBox(
                minX = centerX - hx,
                minY = centerY - hy,
                minZ = centerZ - hz,
                maxX = centerX + hx,
                maxY = centerY + hy,
                maxZ = centerZ + hz
            )
        }
    }
}

enum class DepthRefinementMode(val displayName: String) {
    JOINT_BILATERAL("Joint Bilateral (5×5)"),
    SURFACE_BEND("3D Surface Bend (Color-Gated)"),
    NONE("None");

    companion object {
        fun fromOrdinal(index: Int): DepthRefinementMode =
            entries.getOrElse(index) { SURFACE_BEND }
    }
}

enum class MeshSmoothingMode(val displayName: String) {
    TAUBIN("Taubin (Volume-Preserving)"),
    BI_LAPLACIAN("Bi-Laplacian (Kobbelt)"),
    SD_NORMAL_FILTER("SD Normal Filter (Sharp Edges)");

    companion object {
        fun fromOrdinal(index: Int): MeshSmoothingMode =
            entries.getOrElse(index) { BI_LAPLACIAN }
    }
}

enum class MeshExportMode(val displayName: String, val subtitle: String) {
    STANDARD_TSDF(
        displayName = "Standard TSDF",
        subtitle = "Fast open surface mesh with smoothing & decimation"
    ),
    TABLETOP_SOLID(
        displayName = "Tabletop Solid (3D Print)",
        subtitle = "Auto-removes table, visibility-constrained watertight solid with flat base"
    ),
    SOLIDIFIED_SHELL(
        displayName = "Solidified Shell (Partial Scans)",
        subtitle = "Watertight thickened shell for open walls, desks & partial rooms"
    ),
    CUTAWAY_SOLID(
        displayName = "Cutaway Solid (Room/Desk Diorama)",
        subtitle = "Solid cutaway block clipped to ROI with flat sides & bottom"
    );

    companion object {
        fun fromOrdinal(index: Int): MeshExportMode =
            entries.getOrElse(index) { STANDARD_TSDF }
    }
}

enum class PoissonQualityPreset(val displayName: String, val depth: Int) {
    FAST("Fast (Depth 8)", 8),
    BALANCED("Balanced (Depth 9)", 9),
    HIGH("High (Depth 10)", 10);

    companion object {
        fun fromOrdinal(index: Int): PoissonQualityPreset =
            entries.getOrElse(index) { BALANCED }

        fun fromDepth(depth: Int): PoissonQualityPreset = when {
            depth <= 8 -> FAST
            depth >= 10 -> HIGH
            else -> BALANCED
        }
    }
}

enum class MeshExtractionMethod(val displayName: String) {
    SURFACE_NETS("Surface Nets (Fast, Smooth)"),
    MARCHING_CUBES("Marching Cubes (Clean Manifold)");

    companion object {
        fun fromOrdinal(index: Int): MeshExtractionMethod =
            entries.getOrElse(index) { MARCHING_CUBES }
    }
}

data class MeshExportOptions(
    val mode: MeshExportMode = MeshExportMode.STANDARD_TSDF,
    val planeCutHeightRatio: Float = 0.01f,
    val maxHoleBoundaryEdges: Int = 500,
    val forceWatertight: Boolean = false,
    val poissonQuality: PoissonQualityPreset = PoissonQualityPreset.BALANCED,
    val poissonFlatBaseCut: Boolean = true,
    val extractionMethod: MeshExtractionMethod = MeshExtractionMethod.MARCHING_CUBES,
    val autoRemoveTabletop: Boolean = true,
    val shellThicknessMm: Float = 12f,
    val shellClosingRadiusMm: Float = 6f,
    val cutawayPaddingMm: Float = 20f,
    val cutawaySealPinholes: Boolean = true,
    val poissonPointWeight: Float = 4.0f,
    val poissonSamplesPerNode: Float = 1.5f,
    val poissonScale: Float = 1.10f,
    val poissonDirichletBoundary: Boolean = false,
    val holeFairingIterations: Int = 5
)

/**
 * Runtime g2o Bundle Adjustment parameters editable from the scanner BA Settings panel.
 */
data class BaSettings(
    val enabled: Boolean = true,
    val enableGlobalBa: Boolean = true,
    val lockDepthShift: Boolean = true,
    val useCovisibilityLocalBa: Boolean = false,
    val allowUnverifiedSurfacePoseDrift: Boolean = false,
    val maxScaleDeviation: Float = 0.25f,
    val surfaceWeightScale: Float = 1.0f,
    val vioPriorScale: Float = 1.0f,
    val slidingWindowInterval: Int = 5,
    val slidingWindowSize: Int = 8,
    val globalIterations: Int = 15,
    val surfaceDepthGateMinM: Float = 0.15f,
    val surfaceDepthGateRel: Float = 0.08f,
    val surfaceDepthWeightRefM: Float = 0.85f,
    val loopSurfaceMaxAngleDeg: Float = 45.0f,
    val loopSurfaceMinCovisibility: Float = 0.38f,
    val loopSurfaceMinAnchors: Int = 12,
    val minAffineScale: Float = 0.4f,
    val minInvDepthM: Float = 0.18f,
    val maxAffineScale: Float = 2.5f,
    val metricAnchorSigma: Float = 0.05f,
    val surfacePlaneSigmaM: Float = 0.04f,
    val surfaceInvDepthSigma: Float = 0.06f,
    val surfaceHuberDelta: Float = 0.05f,
    val surfaceLoopDcsDelta: Float = 0.08f,
    val surfaceMinNormalCos: Float = 0.5f,
    val localSurfaceMinCovisibility: Float = 0.25f,
    val nonAdjacentSurfaceMinCovisibility: Float = 0.35f
)

/**
 * Runtime export-time all-view multi-view depth refinement parameters matching C++
 * `pocketscan::ExportMultiViewRefinementConfig`.
 */
data class ExportMultiViewRefinementSettings(
    val enabled: Boolean = true,
    val maxNeighbors: Int = 6,
    val minBaselineM: Float = 0.03f,
    val maxNeighborDistM: Float = 2.5f,
    val minViewCos: Float = 0.25f,
    val fsvRelTol: Float = 0.065f,
    val consistRelTol: Float = 0.075f,
    val reprojPxTol256: Float = 2.5f,
    val minFsvRejectViews: Int = 2,
    val minUnsupportedObsViews: Int = 3,
    val enableConsensusFusion: Boolean = true,
    val maxFusionShiftRel: Float = 0.06f,
    val minValidDepthM: Float = 0.05f,
    val contDepthRelTol: Float = 0.12f,
    val covisOverlapRelTol: Float = 0.25f
)

/**
 * Runtime sequential projective ICP edge-refinement gates editable from the scanner Settings panel.
 */
data class SequentialIcpSettings(
    val enabled: Boolean = true,
    val usePlaneToPlaneGicp: Boolean = true,
    val enableRelativeDepthScale: Boolean = true,
    val useCeresSolver: Boolean = true,
    val ceresUseCauchyLoss: Boolean = true,
    val enableSiftRansac: Boolean = false,
    val enableLoopSiftRansac: Boolean = true,
    val useAcRansac: Boolean = true,
    val siftReprojWeight: Float = 6.0f,
    val maxCorrespondenceDistM: Float = 0.05f,
    val maxRmseM: Float = 0.005f,
    val maxSameGateRmseRatio: Float = 0.70f,
    val minInliers: Int = 100,
    val minWellConstrainedDofs: Int = 3,
    val maxDeltaTranslationM: Float = 0.050f,
    val maxDeltaRotationDeg: Float = 5.0f,
    val edgeWeight: Float = 1.5f,
    val minIcpDepthM: Float = 0.08f,
    val enableLoopIcp: Boolean = true,
    val loopMaxDepthRmseM: Float = 0.015f,
    val loopMaxSameGateRmseRatio: Float = 0.75f,
    val loopMinDepthInliers: Int = 60,
    val loopMaxDeltaTranslationM: Float = 0.05f,
    val loopMaxDeltaRotationDeg: Float = 8.0f,
    val loopRefinedEdgeWeight: Float = 0.5f,
    val minSiftWellConstrainedDofs: Int = 2
)

/**
 * Pre-tuned scanning profiles that configure voxel, depth range, BA, ICP, multi-view,
 * preview throttling, and mesh export defaults while preserving user preferences
 * (`depthModel`, `showMeshPreview`, `showDepthPip`, and `roiBox`).
 */
enum class ScanProfile(
    val displayName: String,
    val description: String,
    val highlights: String
) {
    SINGLE_OBJECT(
        displayName = "Single Object",
        description = "Close-range 360° scan of a single tabletop object",
        highlights = "4 mm voxels · 1.5 m depth · Tabletop Solid"
    ),
    SMALL_SCENE(
        displayName = "Small Scene",
        description = "Desk, workbench, or contained environment",
        highlights = "6 mm voxels · 3.0 m depth · Standard TSDF"
    ),
    SINGLE_ROOM(
        displayName = "Single Room",
        description = "Full room scan with walls, floor, and furniture",
        highlights = "10 mm voxels · 4.5 m depth · Covisibility BA"
    ),
    MULTI_ROOM(
        displayName = "Multiple Rooms",
        description = "Large multi-room floorplans and corridors",
        highlights = "20 mm voxels · 5.5 m depth · SIFT RANSAC"
    );

    fun applyTo(base: ScanConfig): ScanConfig = when (this) {
        SINGLE_OBJECT -> base.copy(
            activeProfile = SINGLE_OBJECT,
            qualityPreset = VoxelQualityPreset.HIGH_DETAIL,
            maxDepthMeters = 1.5f,
            minDepthMeters = 0.08f,
            maxCachedKeyframesForReintegration = 180,
            depthRefinementMode = DepthRefinementMode.SURFACE_BEND,
            previewMeshMaxTriangles = 60000,
            previewMeshKeyframeInterval = 2,
            previewMeshMinIntervalMs = 1500,
            maxSpatialRefBankSize = 16,
            meshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN,
            baSettings = BaSettings(
                useCovisibilityLocalBa = false,
                slidingWindowInterval = 4,
                slidingWindowSize = 8,
                globalIterations = 18,
                surfaceDepthGateMinM = 0.08f,
                surfaceDepthGateRel = 0.06f,
                surfaceDepthWeightRefM = 0.50f,
                surfacePlaneSigmaM = 0.02f,
                loopSurfaceMaxAngleDeg = 45.0f,
                loopSurfaceMinCovisibility = 0.35f,
                loopSurfaceMinAnchors = 10
            ),
            sequentialIcpSettings = SequentialIcpSettings(
                enableSiftRansac = false,
                enableLoopSiftRansac = true,
                maxCorrespondenceDistM = 0.03f,
                maxRmseM = 0.004f,
                minIcpDepthM = 0.06f,
                maxDeltaTranslationM = 0.030f,
                maxDeltaRotationDeg = 4.0f,
                loopMaxDepthRmseM = 0.010f,
                loopMaxDeltaTranslationM = 0.035f,
                loopMaxDeltaRotationDeg = 6.0f
            ),
            exportMultiViewRefinement = ExportMultiViewRefinementSettings(
                maxNeighbors = 6,
                minBaselineM = 0.02f,
                maxNeighborDistM = 1.2f,
                fsvRelTol = 0.055f,
                consistRelTol = 0.065f,
                minValidDepthM = 0.05f
            ),
            exportOptions = MeshExportOptions(
                mode = MeshExportMode.TABLETOP_SOLID,
                extractionMethod = MeshExtractionMethod.MARCHING_CUBES,
                poissonQuality = PoissonQualityPreset.HIGH,
                autoRemoveTabletop = true,
                poissonFlatBaseCut = true
            )
        )

        SMALL_SCENE -> base.copy(
            activeProfile = SMALL_SCENE,
            qualityPreset = VoxelQualityPreset.BALANCED,
            maxDepthMeters = 3.0f,
            minDepthMeters = 0.10f,
            maxCachedKeyframesForReintegration = 240,
            depthRefinementMode = DepthRefinementMode.SURFACE_BEND,
            previewMeshMaxTriangles = 50000,
            previewMeshKeyframeInterval = 3,
            previewMeshMinIntervalMs = 2000,
            maxSpatialRefBankSize = 24,
            meshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN,
            baSettings = BaSettings(),
            sequentialIcpSettings = SequentialIcpSettings(),
            exportMultiViewRefinement = ExportMultiViewRefinementSettings(),
            exportOptions = MeshExportOptions()
        )

        SINGLE_ROOM -> base.copy(
            activeProfile = SINGLE_ROOM,
            qualityPreset = VoxelQualityPreset.FAST,
            maxDepthMeters = 4.5f,
            minDepthMeters = 0.15f,
            maxCachedKeyframesForReintegration = 360,
            depthRefinementMode = DepthRefinementMode.SURFACE_BEND,
            previewMeshMaxTriangles = 40000,
            previewMeshKeyframeInterval = 5,
            previewMeshMinIntervalMs = 2500,
            maxSpatialRefBankSize = 36,
            meshSmoothingMode = MeshSmoothingMode.TAUBIN,
            baSettings = BaSettings(
                useCovisibilityLocalBa = true,
                slidingWindowInterval = 6,
                slidingWindowSize = 10,
                globalIterations = 20,
                surfaceDepthGateMinM = 0.18f,
                surfaceDepthGateRel = 0.09f,
                surfaceDepthWeightRefM = 1.20f,
                loopSurfaceMaxAngleDeg = 50.0f,
                loopSurfaceMinCovisibility = 0.32f,
                loopSurfaceMinAnchors = 10
            ),
            sequentialIcpSettings = SequentialIcpSettings(
                enableSiftRansac = false,
                enableLoopSiftRansac = true,
                maxCorrespondenceDistM = 0.07f,
                maxRmseM = 0.008f,
                minIcpDepthM = 0.12f,
                maxDeltaTranslationM = 0.060f,
                maxDeltaRotationDeg = 6.0f,
                loopMaxDepthRmseM = 0.020f,
                loopMaxDeltaTranslationM = 0.080f,
                loopMaxDeltaRotationDeg = 10.0f,
                loopRefinedEdgeWeight = 0.8f
            ),
            exportMultiViewRefinement = ExportMultiViewRefinementSettings(
                maxNeighbors = 6,
                minBaselineM = 0.05f,
                maxNeighborDistM = 3.5f,
                fsvRelTol = 0.075f,
                consistRelTol = 0.085f
            ),
            exportOptions = MeshExportOptions(
                mode = MeshExportMode.STANDARD_TSDF,
                extractionMethod = MeshExtractionMethod.SURFACE_NETS,
                maxHoleBoundaryEdges = 300
            )
        )

        MULTI_ROOM -> base.copy(
            activeProfile = MULTI_ROOM,
            qualityPreset = VoxelQualityPreset.LARGE_SCALE,
            maxDepthMeters = 5.5f,
            minDepthMeters = 0.20f,
            maxCachedKeyframesForReintegration = 500,
            depthRefinementMode = DepthRefinementMode.JOINT_BILATERAL,
            previewMeshMaxTriangles = 30000,
            previewMeshKeyframeInterval = 8,
            previewMeshMinIntervalMs = 3500,
            maxSpatialRefBankSize = 48,
            meshSmoothingMode = MeshSmoothingMode.TAUBIN,
            baSettings = BaSettings(
                useCovisibilityLocalBa = true,
                vioPriorScale = 0.8f,
                slidingWindowInterval = 8,
                slidingWindowSize = 12,
                globalIterations = 25,
                surfaceDepthGateMinM = 0.22f,
                surfaceDepthGateRel = 0.10f,
                surfaceDepthWeightRefM = 1.50f,
                surfacePlaneSigmaM = 0.06f,
                loopSurfaceMaxAngleDeg = 55.0f,
                loopSurfaceMinCovisibility = 0.28f,
                loopSurfaceMinAnchors = 8
            ),
            sequentialIcpSettings = SequentialIcpSettings(
                enableSiftRansac = true,
                enableLoopSiftRansac = true,
                useAcRansac = true,
                siftReprojWeight = 7.0f,
                maxCorrespondenceDistM = 0.10f,
                maxRmseM = 0.012f,
                minWellConstrainedDofs = 2,
                minIcpDepthM = 0.15f,
                maxDeltaTranslationM = 0.080f,
                maxDeltaRotationDeg = 8.0f,
                loopMaxDepthRmseM = 0.025f,
                loopMinDepthInliers = 45,
                loopMaxDeltaTranslationM = 0.150f,
                loopMaxDeltaRotationDeg = 15.0f,
                loopRefinedEdgeWeight = 1.2f
            ),
            exportMultiViewRefinement = ExportMultiViewRefinementSettings(
                maxNeighbors = 5,
                minBaselineM = 0.08f,
                maxNeighborDistM = 4.5f,
                fsvRelTol = 0.085f,
                consistRelTol = 0.095f,
                reprojPxTol256 = 3.0f
            ),
            exportOptions = MeshExportOptions(
                mode = MeshExportMode.STANDARD_TSDF,
                extractionMethod = MeshExtractionMethod.SURFACE_NETS,
                maxHoleBoundaryEdges = 200,
                holeFairingIterations = 3
            )
        )
    }

    companion object {
        fun fromOrdinal(index: Int): ScanProfile =
            entries.getOrElse(index) { SMALL_SCENE }
    }
}

/**
 * Immutable scan configuration state holding the active profile, voxel quality preset,
 * depth estimation model, 3D ROI bounding box, PiP heatmap visibility flag,
 * g2o Bundle Adjustment parameters, and sequential ICP refinement gates.
 */
data class ScanConfig(
    val activeProfile: ScanProfile = ScanProfile.SMALL_SCENE,
    val qualityPreset: VoxelQualityPreset = VoxelQualityPreset.BALANCED,
    val depthModel: DepthModelType = DepthModelType.DEPTH_ANYTHING_V2_SMALL,
    val maxDepthMeters: Float = 3.0f,
    val minDepthMeters: Float = 0.10f,
    val maxCachedKeyframesForReintegration: Int = 240,
    val previewMeshMaxTriangles: Int = 50000,
    val previewMeshKeyframeInterval: Int = 3,
    val previewMeshMinIntervalMs: Int = 2000,
    val maxSpatialRefBankSize: Int = 24,
    val roiBox: RoiBoundingBox = RoiBoundingBox(),
    val showDepthPip: Boolean = true,
    val showMeshPreview: Boolean = true,
    val depthRefinementMode: DepthRefinementMode = DepthRefinementMode.SURFACE_BEND,
    val meshSmoothingMode: MeshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN,
    val exportOptions: MeshExportOptions = MeshExportOptions(),
    val baSettings: BaSettings = BaSettings(),
    val sequentialIcpSettings: SequentialIcpSettings = SequentialIcpSettings(),
    val exportMultiViewRefinement: ExportMultiViewRefinementSettings = ExportMultiViewRefinementSettings()
) {
    val voxelSizeMeters: Float get() = qualityPreset.voxelSizeMeters
    val sdfTruncMeters: Float get() = qualityPreset.sdfTruncMeters
    val modelAssetPath: String get() = depthModel.assetPath
    val isProfileModified: Boolean get() = activeProfile.applyTo(this) != this
}
