package app.kiddos.pocketscan.service

import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.ScanProgress
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ReconstructionStateTest {

    @Test
    fun progressThrottle_publishesFirstAndDropsWithinInterval() {
        val throttle = ProgressThrottle(minIntervalMs = 100L)
        val p1 = ScanProgress(0, 10f, 1f, 5, ScanProgress.TRACKING_STATE_TRACKING)

        assertTrue(throttle.shouldPublish(p1, nowMs = 1000L))
        assertFalse(throttle.shouldPublish(p1.copy(lastInferenceMs = 12f), nowMs = 1016L))
        assertFalse(throttle.shouldPublish(p1.copy(lastInferenceMs = 15f), nowMs = 1099L))
        assertTrue(throttle.shouldPublish(p1.copy(lastInferenceMs = 18f), nowMs = 1100L))
    }

    @Test
    fun progressThrottle_publishesImmediatelyOnDiscreteStateChange() {
        val throttle = ProgressThrottle(minIntervalMs = 100L)
        val base = ScanProgress(1, 10f, 1f, 5, ScanProgress.TRACKING_STATE_TRACKING)

        assertTrue(throttle.shouldPublish(base, nowMs = 1000L))
        // Keyframe count change
        assertTrue(throttle.shouldPublish(base.copy(keyframeCount = 2), nowMs = 1010L))
        // Tracking state change
        assertTrue(
            throttle.shouldPublish(
                base.copy(keyframeCount = 2, trackingState = ScanProgress.TRACKING_STATE_PAUSED),
                nowMs = 1020L
            )
        )
        // Memory budget flag change
        assertTrue(
            throttle.shouldPublish(
                base.copy(
                    keyframeCount = 2,
                    trackingState = ScanProgress.TRACKING_STATE_PAUSED,
                    tsdfMemoryBudgetReached = true
                ),
                nowMs = 1030L
            )
        )
    }

    @Test
    fun progressThrottle_resetAllowsImmediatePublish() {
        val throttle = ProgressThrottle(minIntervalMs = 100L)
        val p = ScanProgress(0, 10f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)

        assertTrue(throttle.shouldPublish(p, nowMs = 500L))
        assertFalse(throttle.shouldPublish(p, nowMs = 510L))
        throttle.reset()
        assertTrue(throttle.shouldPublish(p, nowMs = 510L))
    }

    @Test
    fun jobState_markConsumedOnlyAffectsMatchingJob() {
        val summary = MeshExportSummary(
            success = true,
            vertexCount = 100,
            triangleCount = 200,
            glbPath = "/tmp/model.glb",
            objPath = "/tmp/model.obj",
            errorMessage = ""
        )
        val completed = ReconstructionJobState.Completed(
            jobId = "job_1",
            isReprocess = false,
            scanId = "scan_1",
            summary = summary,
            rawMeshPath = "/tmp/raw.bin",
            exportOptions = MeshExportOptions(),
            smoothingMode = MeshSmoothingMode.BI_LAPLACIAN,
            consumed = false
        )

        val unchanged = completed.markConsumed("job_other") as ReconstructionJobState.Completed
        assertFalse(unchanged.consumed)

        val consumed = completed.markConsumed("job_1") as ReconstructionJobState.Completed
        assertTrue(consumed.consumed)

        val failed = ReconstructionJobState.Failed(
            jobId = "job_2",
            isReprocess = true,
            errorMessage = "boom",
            consumed = false
        )
        assertFalse((failed.markConsumed("job_1") as ReconstructionJobState.Failed).consumed)
        assertTrue((failed.markConsumed("job_2") as ReconstructionJobState.Failed).consumed)
        assertEquals(ReconstructionJobState.Idle, ReconstructionJobState.Idle.markConsumed("job_1"))
    }
}
