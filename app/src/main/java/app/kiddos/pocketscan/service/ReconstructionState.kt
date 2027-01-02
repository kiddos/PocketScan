package app.kiddos.pocketscan.service

import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.ScanProgress

enum class EngineLifecycleState {
    UNINITIALIZED,
    INITIALIZING,
    READY,
    RECONFIGURING,
    ERROR
}

sealed class ReconstructionJobState {
    object Idle : ReconstructionJobState()

    data class Running(
        val jobId: String,
        val isReprocess: Boolean,
        val statusText: String,
        val startedAtMs: Long
    ) : ReconstructionJobState()

    data class Completed(
        val jobId: String,
        val isReprocess: Boolean,
        val scanId: String,
        val summary: MeshExportSummary,
        val rawMeshPath: String,
        val exportOptions: MeshExportOptions,
        val smoothingMode: MeshSmoothingMode,
        val consumed: Boolean = false
    ) : ReconstructionJobState()

    data class Failed(
        val jobId: String,
        val isReprocess: Boolean,
        val errorMessage: String,
        val consumed: Boolean = false
    ) : ReconstructionJobState()

    fun markConsumed(targetJobId: String): ReconstructionJobState {
        return when (this) {
            is Completed -> if (jobId == targetJobId && !consumed) copy(consumed = true) else this
            is Failed -> if (jobId == targetJobId && !consumed) copy(consumed = true) else this
            else -> this
        }
    }
}

/**
 * Throttles high-frequency (60 FPS) [ScanProgress] updates from the GL thread
 * down to ~10 Hz while still forwarding discrete state transitions immediately.
 */
class ProgressThrottle(
    private val minIntervalMs: Long = DEFAULT_INTERVAL_MS
) {
    private var hasPublished = false
    private var lastPublishTimeMs = 0L
    private var lastKeyframeCount = 0
    private var lastTrackingState = ScanProgress.TRACKING_STATE_PAUSED
    private var lastMemoryBudgetReached = false

    @Synchronized
    fun shouldPublish(progress: ScanProgress, nowMs: Long): Boolean {
        val stateChanged = !hasPublished ||
            progress.keyframeCount != lastKeyframeCount ||
            progress.trackingState != lastTrackingState ||
            progress.tsdfMemoryBudgetReached != lastMemoryBudgetReached
        val intervalElapsed = (nowMs - lastPublishTimeMs) >= minIntervalMs

        if (!stateChanged && !intervalElapsed) {
            return false
        }

        hasPublished = true
        lastPublishTimeMs = nowMs
        lastKeyframeCount = progress.keyframeCount
        lastTrackingState = progress.trackingState
        lastMemoryBudgetReached = progress.tsdfMemoryBudgetReached
        return true
    }

    @Synchronized
    fun reset() {
        hasPublished = false
        lastPublishTimeMs = 0L
        lastKeyframeCount = 0
        lastTrackingState = ScanProgress.TRACKING_STATE_PAUSED
        lastMemoryBudgetReached = false
    }

    companion object {
        const val DEFAULT_INTERVAL_MS = 100L
    }
}
