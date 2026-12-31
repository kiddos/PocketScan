package app.kiddos.pocketscan.engine

import android.content.res.AssetManager
import android.util.Log
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock

data class ScanProgress(
    val keyframeCount: Int,
    val lastInferenceMs: Float,
    val lastScaleFactor: Float,
    val matchedSparsePoints: Int,
    val trackingState: Int,
    val posX: Float = 0f,
    val posY: Float = 0f,
    val posZ: Float = 0f,
    val transX: Float = 0f,
    val transY: Float = 0f,
    val transZ: Float = 0f,
    val transDistance: Float = 0f,
    val liveArcorePoints: Int = 0,
    val liveSiftPoints: Int = 0,
    val tsdfMemoryMb: Float = 0f,
    val tsdfMemoryLimitMb: Float = 0f,
    val processRssMb: Float = 0f,
    val tsdfMemoryBudgetReached: Boolean = false
) {
    constructor(
        keyframeCount: Int,
        lastInferenceMs: Float,
        lastScaleFactor: Float,
        matchedSparsePoints: Int,
        trackingState: Int
    ) : this(
        keyframeCount,
        lastInferenceMs,
        lastScaleFactor,
        matchedSparsePoints,
        trackingState,
        0f, 0f, 0f, 0f, 0f, 0f, 0f, 0, 0, 0f, 0f, 0f, false
    )

    companion object {
        const val TRACKING_STATE_TRACKING = 0
        const val TRACKING_STATE_PAUSED = 1
        const val TRACKING_STATE_STOPPED = 2
    }
}

data class MeshExportSummary(
    val success: Boolean,
    val vertexCount: Int,
    val triangleCount: Int,
    val glbPath: String,
    val objPath: String,
    val errorMessage: String,
    val isWatertight: Boolean = false,
    val boundaryEdgeCount: Int = 0
)

class NativeReconstructionEngine {
    private val rwLock = ReentrantReadWriteLock()
    private val readLock = rwLock.readLock()
    private val writeLock = rwLock.writeLock()

    @Volatile
    private var nativeHandle: Long = 0L

    val isInitialized: Boolean
        get() = readLock.withLock { nativeHandle != 0L }

    val handle: Long
        get() = readLock.withLock { nativeHandle }

    fun init(
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String = "models/depth_anything_v2_small_fp16.tflite",
        voxelSizeMeters: Float = 0.0025f,
        sdfTruncMeters: Float = 0.010f
    ): Boolean {
        writeLock.withLock {
            if (nativeHandle != 0L) {
                val oldHandle = nativeHandle
                nativeHandle = 0L
                nativeDestroyEngine(oldHandle)
            }
            nativeHandle = nativeCreateEngine(
                assetManager, cacheDir, modelAssetPath, voxelSizeMeters, sdfTruncMeters
            )
            return nativeHandle != 0L
        }
    }

    fun init(
        assetManager: AssetManager,
        cacheDir: String,
        config: ScanConfig
    ): Boolean {
        val ok = init(
            assetManager = assetManager,
            cacheDir = cacheDir,
            modelAssetPath = config.modelAssetPath,
            voxelSizeMeters = config.voxelSizeMeters,
            sdfTruncMeters = config.sdfTruncMeters
        )
        if (ok) {
            setRoiClippingEnabled(false)
            setMaxDepthMeters(config.maxDepthMeters)
            setBaConfig(config.baSettings)
            setSequentialIcpConfig(config.sequentialIcpSettings)
            setExportMultiViewRefinementConfig(config.exportMultiViewRefinement)
            setTsdfVolumeConfig(config.tsdfVolumeSettings)
            setMeshPostProcessSettings(config.meshPostProcessSettings)
            setExportOptions(config.exportOptions)
        }
        return ok
    }

    /**
     * Dynamically reconfigures the depth estimation model and/or TSDF volume parameters
     * on the active running pipeline without tearing down the ARCore session or OpenGL surface.
     */
    fun reconfigure(
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String = "models/depth_anything_v2_small_fp16.tflite",
        voxelSizeMeters: Float = 0.0025f,
        sdfTruncMeters: Float = 0.010f
    ): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L) return false
            return nativeReconfigure(
                nativeHandle,
                assetManager,
                cacheDir,
                modelAssetPath,
                voxelSizeMeters,
                sdfTruncMeters
            )
        }
    }

    fun reconfigure(
        assetManager: AssetManager,
        cacheDir: String,
        config: ScanConfig
    ): Boolean {
        val ok = reconfigure(
            assetManager = assetManager,
            cacheDir = cacheDir,
            modelAssetPath = config.modelAssetPath,
            voxelSizeMeters = config.voxelSizeMeters,
            sdfTruncMeters = config.sdfTruncMeters
        )
        if (ok) {
            setRoiClippingEnabled(false)
            setMaxDepthMeters(config.maxDepthMeters)
            setBaConfig(config.baSettings)
            setSequentialIcpConfig(config.sequentialIcpSettings)
            setExportMultiViewRefinementConfig(config.exportMultiViewRefinement)
            setTsdfVolumeConfig(config.tsdfVolumeSettings)
            setMeshPostProcessSettings(config.meshPostProcessSettings)
            setExportOptions(config.exportOptions)
        }
        return ok
    }

    fun onResume(appContext: Any, activity: Any): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L) return false
            return nativeOnResume(nativeHandle, appContext, activity)
        }
    }

    fun onPause() {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeOnPause(nativeHandle)
            }
        }
    }

    fun onSurfaceChanged(displayRotation: Int, width: Int, height: Int) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeOnSurfaceChanged(nativeHandle, displayRotation, width, height)
            }
        }
    }

    fun setRoiBoundingBox(roiBox: RoiBoundingBox) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetRoiBoundingBox(
                    nativeHandle,
                    roiBox.minX, roiBox.minY, roiBox.minZ,
                    roiBox.maxX, roiBox.maxY, roiBox.maxZ
                )
            }
        }
    }

    fun setRoiBoundingBox(
        minX: Float, minY: Float, minZ: Float,
        maxX: Float, maxY: Float, maxZ: Float
    ) {
        setRoiBoundingBox(RoiBoundingBox(minX, minY, minZ, maxX, maxY, maxZ))
    }

    fun onDrawFrame(cameraTextureId: Int): ScanProgress {
        readLock.withLock {
            if (nativeHandle == 0L) {
                return ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
            }
            return nativeOnDrawFrame(nativeHandle, cameraTextureId)
        }
    }

    fun resetVolume() {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeResetVolume(nativeHandle)
            }
        }
    }

    fun extractAndExportMesh(outputGlbPath: String, outputObjPath: String): MeshExportSummary {
        readLock.withLock {
            if (nativeHandle == 0L) {
                Log.e(TAG, "extractAndExportMesh: engine not initialized (glb=$outputGlbPath)")
                return MeshExportSummary(
                    success = false,
                    vertexCount = 0,
                    triangleCount = 0,
                    glbPath = outputGlbPath,
                    objPath = outputObjPath,
                    errorMessage = "Engine not initialized"
                )
            }
            val t0 = System.nanoTime()
            Log.i(TAG, "extractAndExportMesh start: glb=$outputGlbPath, obj=$outputObjPath")
            val summary = nativeExtractAndExportMesh(nativeHandle, outputGlbPath, outputObjPath)
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "extractAndExportMesh done in %.1fms: success=${summary.success}, verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, boundary=${summary.boundaryEdgeCount}, err=\"${summary.errorMessage}\"".format(elapsedMs))
            return summary
        }
    }

    fun extractAndExportMeshWithCache(
        outputGlbPath: String,
        outputObjPath: String,
        rawMeshCachePath: String
    ): MeshExportSummary {
        readLock.withLock {
            if (nativeHandle == 0L) {
                Log.e(TAG, "extractAndExportMeshWithCache: engine not initialized (glb=$outputGlbPath, raw=$rawMeshCachePath)")
                return MeshExportSummary(
                    success = false,
                    vertexCount = 0,
                    triangleCount = 0,
                    glbPath = outputGlbPath,
                    objPath = outputObjPath,
                    errorMessage = "Engine not initialized"
                )
            }
            val t0 = System.nanoTime()
            Log.i(TAG, "extractAndExportMeshWithCache start: glb=$outputGlbPath, obj=$outputObjPath, raw=$rawMeshCachePath")
            val summary = nativeExtractAndExportMeshWithCache(
                nativeHandle,
                outputGlbPath,
                outputObjPath,
                rawMeshCachePath
            )
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "extractAndExportMeshWithCache done in %.1fms: success=${summary.success}, verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, boundary=${summary.boundaryEdgeCount}, err=\"${summary.errorMessage}\"".format(elapsedMs))
            return summary
        }
    }

    fun flushQueues(timeoutMs: Int = 10_000): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L) return false
            return nativeFlushQueues(nativeHandle, timeoutMs)
        }
    }

    fun getScanProgress(): ScanProgress {
        readLock.withLock {
            if (nativeHandle == 0L) {
                return ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
            }
            return nativeGetScanProgress(nativeHandle)
        }
    }

    fun getLatestDepthHeatmapRgba(width: Int, height: Int): ByteArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetLatestDepthHeatmapRgba(nativeHandle, width, height)
        }
    }

    fun getLatestSparsePoints(maxPoints: Int = 256): FloatArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetLatestSparsePoints(nativeHandle, maxPoints)
        }
    }

    fun getLatestSiftPoints(maxPoints: Int = 512): FloatArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetLatestSiftPoints(nativeHandle, maxPoints)
        }
    }

    fun getRoiWireframeVertices(): FloatArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetRoiWireframeVertices(nativeHandle)
        }
    }

    fun getCameraTextureUvs(outUvs: FloatArray): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L || outUvs.size < 8) return false
            return nativeGetCameraTextureUvs(nativeHandle, outUvs)
        }
    }

    fun getCpuImageTextureUvs(outUvs: FloatArray): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L || outUvs.size < 8) return false
            return nativeGetCpuImageTextureUvs(nativeHandle, outUvs)
        }
    }

    fun getCameraViewProjectionMatrix(outMatrix: FloatArray): Boolean {
        readLock.withLock {
            if (nativeHandle == 0L || outMatrix.size < 16) return false
            return nativeGetCameraViewProjectionMatrix(nativeHandle, outMatrix)
        }
    }

    fun setMeshPreviewEnabled(enabled: Boolean) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetMeshPreviewEnabled(nativeHandle, enabled)
            }
        }
    }

    fun setCaptureEnabled(enabled: Boolean) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetCaptureEnabled(nativeHandle, enabled)
            }
        }
    }

    fun stopDepthInferenceForReconstruction() {
        readLock.withLock {
            if (nativeHandle == 0L) {
                Log.w(TAG, "stopDepthInferenceForReconstruction: engine not initialized")
                return
            }
            val t0 = System.nanoTime()
            Log.i(TAG, "stopDepthInferenceForReconstruction start")
            nativeStopDepthInferenceForReconstruction(nativeHandle)
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "stopDepthInferenceForReconstruction done in %.1fms".format(elapsedMs))
        }
    }

    fun setRoiClippingEnabled(enabled: Boolean) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetRoiClippingEnabled(nativeHandle, enabled)
            }
        }
    }

    fun setMaxDepthMeters(maxDepthMeters: Float) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetMaxDepthMeters(nativeHandle, maxDepthMeters)
            }
        }
    }

    fun getPreviewMeshVersion(): Long {
        readLock.withLock {
            if (nativeHandle == 0L) return 0L
            return nativeGetPreviewMeshVersion(nativeHandle)
        }
    }

    fun getPreviewMeshVertices(): FloatArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetPreviewMeshVertices(nativeHandle)
        }
    }

    fun getPreviewMeshIndices(): IntArray? {
        readLock.withLock {
            if (nativeHandle == 0L) return null
            return nativeGetPreviewMeshIndices(nativeHandle)
        }
    }

    fun setBaConfig(settings: BaSettings) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetBaConfig(
                    nativeHandle,
                    settings.enabled,
                    settings.enableGlobalBa,
                    settings.lockDepthShift,
                    settings.useCovisibilityLocalBa,
                    settings.allowUnverifiedSurfacePoseDrift,
                    settings.maxScaleDeviation,
                    settings.surfaceWeightScale,
                    settings.vioPriorScale,
                    settings.slidingWindowInterval,
                    settings.slidingWindowSize,
                    settings.globalIterations
                )
            }
        }
    }

    fun setExportMultiViewRefinementConfig(settings: ExportMultiViewRefinementSettings) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetExportMultiViewRefinementConfig(
                    nativeHandle,
                    settings.enabled,
                    settings.maxNeighbors,
                    settings.minBaselineM,
                    settings.maxNeighborDistM,
                    settings.minViewCos,
                    settings.fsvRelTol,
                    settings.consistRelTol,
                    settings.reprojPxTol256,
                    settings.minFsvRejectViews,
                    settings.minUnsupportedObsViews,
                    settings.enableConsensusFusion,
                    settings.maxFusionShiftRel
                )
            }
        }
    }

    fun setSequentialIcpConfig(settings: SequentialIcpSettings) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetSequentialIcpConfig(
                    nativeHandle,
                    settings.enabled,
                    settings.usePlaneToPlaneGicp,
                    settings.enableRelativeDepthScale,
                    settings.enableSiftRansac,
                    settings.enableLoopSiftRansac,
                    settings.useAcRansac,
                    settings.siftReprojWeight,
                    settings.maxCorrespondenceDistM,
                    settings.maxRmseM,
                    settings.maxSameGateRmseRatio,
                    settings.minInliers,
                    settings.minWellConstrainedDofs,
                    settings.maxDeltaTranslationM,
                    settings.maxDeltaRotationDeg,
                    settings.edgeWeight
                )
            }
        }
    }

    fun setDepthRefinementMode(mode: DepthRefinementMode) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetDepthRefinementMode(nativeHandle, mode.ordinal)
            }
        }
    }

    fun setMeshSmoothingMode(mode: MeshSmoothingMode) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetMeshSmoothingMode(nativeHandle, mode.ordinal)
            }
        }
    }

    fun setExportOptions(options: MeshExportOptions) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetExportOptions(
                    nativeHandle,
                    options.mode.ordinal,
                    options.planeCutHeightRatio,
                    options.maxHoleBoundaryEdges,
                    options.forceWatertight,
                    options.poissonQuality.depth,
                    options.poissonFlatBaseCut,
                    options.extractionMethod.ordinal,
                    options.autoRemoveTabletop,
                    options.shellThicknessMm,
                    options.shellClosingRadiusMm,
                    options.cutawayPaddingMm,
                    options.cutawaySealPinholes
                )
            }
        }
    }

    fun setTsdfVolumeConfig(settings: TsdfVolumeSettings) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetTsdfVolumeConfig(
                    nativeHandle,
                    settings.minIntegrationDepthM,
                    settings.multiViewConsistencyEnabled,
                    settings.consistencyWindowSize,
                    settings.maxSpatialRefBankSize,
                    settings.maxRelativeDepthDiff,
                    settings.consistencyFarDepthStartM,
                    settings.consistencyFarDepthSlopePerM,
                    settings.consistencyFarDepthMaxBoost,
                    settings.extractWeightLowKfThreshold,
                    settings.extractWeightMidKfThreshold,
                    settings.extractWeightLowKf,
                    settings.extractWeightMidKf,
                    settings.extractWeightHighKf,
                    settings.extractWeightLargeScene
                )
            }
        }
    }

    fun setMeshPostProcessSettings(settings: MeshPostProcessSettings) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetPostProcessSettings(
                    nativeHandle,
                    settings.maxMeshTriangles,
                    settings.enableAreaScaledTriangleBudget,
                    settings.areaScaleMinM2,
                    settings.areaScaleMaxM2,
                    settings.maxAreaScaledTriangles,
                    settings.minClusterRemovalTriangles,
                    settings.maxClusterRemovalTriangles,
                    settings.clusterRemovalMaxTriDivisor
                )
            }
        }
    }

    fun destroy() {
        writeLock.withLock {
            if (nativeHandle != 0L) {
                val h = nativeHandle
                nativeHandle = 0L
                nativeDestroyEngine(h)
            }
        }
    }

    external fun nativeCreateEngine(
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String,
        voxelSizeMeters: Float,
        sdfTruncMeters: Float
    ): Long

    external fun nativeReconfigure(
        handle: Long,
        assetManager: AssetManager,
        cacheDir: String,
        modelAssetPath: String,
        voxelSizeMeters: Float,
        sdfTruncMeters: Float
    ): Boolean

    external fun nativeOnResume(handle: Long, appContext: Any, activity: Any): Boolean
    external fun nativeOnPause(handle: Long)
    external fun nativeOnSurfaceChanged(handle: Long, displayRotation: Int, width: Int, height: Int)
    external fun nativeSetRoiBoundingBox(
        handle: Long,
        minX: Float, minY: Float, minZ: Float,
        maxX: Float, maxY: Float, maxZ: Float
    )
    external fun nativeOnDrawFrame(handle: Long, cameraTextureId: Int): ScanProgress
    external fun nativeResetVolume(handle: Long)
    external fun nativeExtractAndExportMesh(
        handle: Long,
        outputGlbPath: String,
        outputObjPath: String
    ): MeshExportSummary
    external fun nativeExtractAndExportMeshWithCache(
        handle: Long,
        outputGlbPath: String,
        outputObjPath: String,
        rawMeshCachePath: String
    ): MeshExportSummary
    external fun nativeDestroyEngine(handle: Long)

    external fun nativeFlushQueues(handle: Long, timeoutMs: Int): Boolean
    external fun nativeGetScanProgress(handle: Long): ScanProgress
    external fun nativeGetLatestDepthHeatmapRgba(handle: Long, width: Int, height: Int): ByteArray?
    external fun nativeGetLatestSparsePoints(handle: Long, maxPoints: Int): FloatArray?
    external fun nativeGetLatestSiftPoints(handle: Long, maxPoints: Int): FloatArray?
    external fun nativeGetRoiWireframeVertices(handle: Long): FloatArray?
    external fun nativeGetCameraTextureUvs(handle: Long, outUvs: FloatArray): Boolean
    external fun nativeGetCpuImageTextureUvs(handle: Long, outUvs: FloatArray): Boolean
    external fun nativeGetCameraViewProjectionMatrix(handle: Long, outMatrix: FloatArray): Boolean
    external fun nativeSetMeshPreviewEnabled(handle: Long, enabled: Boolean)
    external fun nativeSetCaptureEnabled(handle: Long, enabled: Boolean)
    external fun nativeStopDepthInferenceForReconstruction(handle: Long)
    external fun nativeSetRoiClippingEnabled(handle: Long, enabled: Boolean)
    external fun nativeSetMaxDepthMeters(handle: Long, maxDepthMeters: Float)
    external fun nativeGetPreviewMeshVersion(handle: Long): Long
    external fun nativeGetPreviewMeshVertices(handle: Long): FloatArray?
    external fun nativeGetPreviewMeshIndices(handle: Long): IntArray?
    external fun nativeSetBaConfig(
        handle: Long,
        enabled: Boolean,
        enableGlobalBa: Boolean,
        lockDepthShift: Boolean,
        useCovisibilityLocalBa: Boolean,
        allowUnverifiedSurfacePoseDrift: Boolean,
        maxScaleDeviation: Float,
        surfaceWeightScale: Float,
        vioPriorScale: Float,
        slidingWindowInterval: Int,
        slidingWindowSize: Int,
        globalIterations: Int
    )

    external fun nativeSetExportMultiViewRefinementConfig(
        handle: Long,
        enabled: Boolean,
        maxNeighbors: Int,
        minBaselineM: Float,
        maxNeighborDistM: Float,
        minViewCos: Float,
        fsvRelTol: Float,
        consistRelTol: Float,
        reprojPxTol256: Float,
        minFsvRejectViews: Int,
        minUnsupportedObsViews: Int,
        enableConsensusFusion: Boolean,
        maxFusionShiftRel: Float
    )

    external fun nativeSetSequentialIcpConfig(
        handle: Long,
        enabled: Boolean,
        usePlaneToPlaneGicp: Boolean,
        enableRelativeDepthScale: Boolean,
        enableSiftRansac: Boolean,
        enableLoopSiftRansac: Boolean,
        useAcRansac: Boolean,
        siftReprojWeight: Float,
        maxCorrespondenceDistM: Float,
        maxRmseM: Float,
        maxSameGateRmseRatio: Float,
        minInliers: Int,
        minWellConstrainedDofs: Int,
        maxDeltaTranslationM: Float,
        maxDeltaRotationDeg: Float,
        edgeWeight: Float
    )

    external fun nativeSetDepthRefinementMode(handle: Long, modeOrdinal: Int)
    external fun nativeSetMeshSmoothingMode(handle: Long, modeOrdinal: Int)
    external fun nativeSetExportOptions(
        handle: Long,
        exportMode: Int,
        planeCutRatio: Float,
        maxHoleEdges: Int,
        forceWatertight: Boolean,
        poissonDepth: Int,
        poissonFlatBaseCut: Boolean,
        extractionMethod: Int,
        autoRemoveTabletop: Boolean,
        shellThicknessMm: Float,
        shellClosingRadiusMm: Float,
        cutawayPaddingMm: Float,
        cutawaySealPinholes: Boolean
    )
    external fun nativeSetTsdfVolumeConfig(
        handle: Long,
        minIntegrationDepthM: Float,
        multiViewConsistencyEnabled: Boolean,
        consistencyWindowSize: Int,
        maxSpatialRefBankSize: Int,
        maxRelDepthDiff: Float,
        consistencyFarDepthStartM: Float,
        consistencyFarDepthSlopePerM: Float,
        consistencyFarDepthMaxBoost: Float,
        extractWeightLowKfThreshold: Int,
        extractWeightMidKfThreshold: Int,
        extractWeightLowKf: Float,
        extractWeightMidKf: Float,
        extractWeightHighKf: Float,
        extractWeightLargeScene: Float
    )

    external fun nativeSetPostProcessSettings(
        handle: Long,
        maxMeshTriangles: Int,
        enableAreaScaledTriangleBudget: Boolean,
        areaScaleMinM2: Float,
        areaScaleMaxM2: Float,
        maxAreaScaledTriangles: Int,
        minClusterRemovalTriangles: Int,
        maxClusterRemovalTriangles: Int,
        clusterRemovalMaxTriDivisor: Int
    )

    external fun nativeReprocessMesh(
        rawMeshPath: String,
        outputGlbPath: String,
        outputObjPath: String,
        smoothingMode: Int,
        exportMode: Int,
        planeCutRatio: Float,
        maxHoleEdges: Int,
        forceWatertight: Boolean,
        poissonDepth: Int,
        poissonFlatBaseCut: Boolean,
        autoRemoveTabletop: Boolean,
        shellThicknessMm: Float,
        shellClosingRadiusMm: Float,
        cutawayPaddingMm: Float,
        cutawaySealPinholes: Boolean,
        maxMeshTriangles: Int,
        enableAreaScaledTriangleBudget: Boolean,
        areaScaleMinM2: Float,
        areaScaleMaxM2: Float,
        maxAreaScaledTriangles: Int,
        minClusterRemovalTriangles: Int,
        maxClusterRemovalTriangles: Int,
        clusterRemovalMaxTriDivisor: Int
    ): MeshExportSummary

    companion object {
        private const val TAG = "PocketScanEngine"

        init {
            System.loadLibrary("pocketscan")
        }

        fun reprocessMesh(
            rawMeshPath: String,
            outputGlbPath: String,
            outputObjPath: String,
            smoothingMode: MeshSmoothingMode,
            options: MeshExportOptions,
            postProcessSettings: MeshPostProcessSettings = MeshPostProcessSettings()
        ): MeshExportSummary {
            val t0 = System.nanoTime()
            Log.i(TAG, "reprocessMesh start: raw=$rawMeshPath, glb=$outputGlbPath, mode=${options.mode}, smooth=$smoothingMode, maxTris=${postProcessSettings.maxMeshTriangles}")
            val summary = NativeReconstructionEngine().nativeReprocessMesh(
                rawMeshPath = rawMeshPath,
                outputGlbPath = outputGlbPath,
                outputObjPath = outputObjPath,
                smoothingMode = smoothingMode.ordinal,
                exportMode = options.mode.ordinal,
                planeCutRatio = options.planeCutHeightRatio,
                maxHoleEdges = options.maxHoleBoundaryEdges,
                forceWatertight = options.forceWatertight,
                poissonDepth = options.poissonQuality.depth,
                poissonFlatBaseCut = options.poissonFlatBaseCut,
                autoRemoveTabletop = options.autoRemoveTabletop,
                shellThicknessMm = options.shellThicknessMm,
                shellClosingRadiusMm = options.shellClosingRadiusMm,
                cutawayPaddingMm = options.cutawayPaddingMm,
                cutawaySealPinholes = options.cutawaySealPinholes,
                maxMeshTriangles = postProcessSettings.maxMeshTriangles,
                enableAreaScaledTriangleBudget = postProcessSettings.enableAreaScaledTriangleBudget,
                areaScaleMinM2 = postProcessSettings.areaScaleMinM2,
                areaScaleMaxM2 = postProcessSettings.areaScaleMaxM2,
                maxAreaScaledTriangles = postProcessSettings.maxAreaScaledTriangles,
                minClusterRemovalTriangles = postProcessSettings.minClusterRemovalTriangles,
                maxClusterRemovalTriangles = postProcessSettings.maxClusterRemovalTriangles,
                clusterRemovalMaxTriDivisor = postProcessSettings.clusterRemovalMaxTriDivisor
            )
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i(TAG, "reprocessMesh done in %.1fms: success=${summary.success}, verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, boundary=${summary.boundaryEdgeCount}, err=\"${summary.errorMessage}\"".format(elapsedMs))
            return summary
        }
    }
}
