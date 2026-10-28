package app.kiddos.pocketscan.engine

import android.content.res.AssetManager
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.concurrent.withLock

data class ScanProgress(
    val keyframeCount: Int,
    val lastInferenceMs: Float,
    val lastScaleFactor: Float,
    val matchedSparsePoints: Int,
    val trackingState: Int
) {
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
    val errorMessage: String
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
            setRoiBoundingBox(config.roiBox)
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
            setRoiBoundingBox(config.roiBox)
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
                return MeshExportSummary(
                    success = false,
                    vertexCount = 0,
                    triangleCount = 0,
                    glbPath = outputGlbPath,
                    objPath = outputObjPath,
                    errorMessage = "Engine not initialized"
                )
            }
            return nativeExtractAndExportMesh(nativeHandle, outputGlbPath, outputObjPath)
        }
    }

    fun setSyntheticScanEnabled(enabled: Boolean) {
        readLock.withLock {
            if (nativeHandle != 0L) {
                nativeSetSyntheticScanEnabled(nativeHandle, enabled)
            }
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
    external fun nativeDestroyEngine(handle: Long)

    external fun nativeSetSyntheticScanEnabled(handle: Long, enabled: Boolean)
    external fun nativeGetLatestDepthHeatmapRgba(handle: Long, width: Int, height: Int): ByteArray?
    external fun nativeGetLatestSparsePoints(handle: Long, maxPoints: Int): FloatArray?
    external fun nativeGetRoiWireframeVertices(handle: Long): FloatArray?
    external fun nativeGetCameraTextureUvs(handle: Long, outUvs: FloatArray): Boolean

    companion object {
        init {
            System.loadLibrary("pocketscan")
        }
    }
}
