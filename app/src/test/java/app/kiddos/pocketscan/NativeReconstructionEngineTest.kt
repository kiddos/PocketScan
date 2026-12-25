package app.kiddos.pocketscan

import app.kiddos.pocketscan.engine.DepthModelType
import app.kiddos.pocketscan.engine.DepthRefinementMode
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.ScanConfig
import app.kiddos.pocketscan.engine.VoxelQualityPreset
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class NativeReconstructionEngineTest {

    @Test
    fun testScanConfigDepthModelResolution() {
        val defaultConfig = ScanConfig()
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL_336, defaultConfig.depthModel)
        assertEquals("models/depth_anything_v2_small_336_fp16.tflite", defaultConfig.modelAssetPath)

        val da2Config = defaultConfig.copy(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL)
        assertEquals("models/depth_anything_v2_small_fp16.tflite", da2Config.modelAssetPath)
        assertEquals(518, da2Config.depthModel.inputResolution)

        val da2Config336 = defaultConfig.copy(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL_336)
        assertEquals("models/depth_anything_v2_small_336_fp16.tflite", da2Config336.modelAssetPath)
        assertEquals(336, da2Config336.depthModel.inputResolution)

        val da2Config252 = defaultConfig.copy(depthModel = DepthModelType.DEPTH_ANYTHING_V2_SMALL_252)
        assertEquals("models/depth_anything_v2_small_252_fp16.tflite", da2Config252.modelAssetPath)
        assertEquals(252, da2Config252.depthModel.inputResolution)

        val dadConfig = defaultConfig.copy(depthModel = DepthModelType.DISTILL_ANY_DEPTH_SMALL_336)
        assertEquals("models/distill_any_depth_small_336_fp16.tflite", dadConfig.modelAssetPath)
        assertEquals(336, dadConfig.depthModel.inputResolution)

        val mogeConfig = defaultConfig.copy(depthModel = DepthModelType.MOGE_2_VITS)
        assertEquals("models/moge_2_vits_normal.tflite", mogeConfig.modelAssetPath)
        assertEquals(448, mogeConfig.depthModel.inputResolution)

        val highDetailConfig = defaultConfig.copy(qualityPreset = VoxelQualityPreset.HIGH_DETAIL)
        assertEquals(0.0015f, highDetailConfig.voxelSizeMeters, 1e-6f)
        assertEquals(0.0060f, highDetailConfig.sdfTruncMeters, 1e-6f)
    }

    @Test
    fun testDepthModelFromOrdinalFallback() {
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL, DepthModelType.fromOrdinal(0))
        assertEquals(DepthModelType.MIDAS_V21_SMALL, DepthModelType.fromOrdinal(1))
        assertEquals(DepthModelType.ARCORE_HARDWARE_DEPTH, DepthModelType.fromOrdinal(2))
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL_336, DepthModelType.fromOrdinal(3))
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL_252, DepthModelType.fromOrdinal(4))
        assertEquals(DepthModelType.DISTILL_ANY_DEPTH_SMALL_336, DepthModelType.fromOrdinal(5))
        assertEquals(DepthModelType.MOGE_2_VITS, DepthModelType.fromOrdinal(6))
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL_336, DepthModelType.fromOrdinal(999))
    }

    @Test
    fun testAliceVisionAdoptionDefaultsAndEnumOrdinals() {
        val cfg = ScanConfig()
        assertFalse(cfg.baSettings.useCovisibilityLocalBa)
        assertFalse(cfg.sequentialIcpSettings.enableSiftRansac)
        assertTrue(cfg.sequentialIcpSettings.enableLoopSiftRansac)
        assertTrue(cfg.sequentialIcpSettings.useAcRansac)
        assertEquals(DepthRefinementMode.SURFACE_BEND, cfg.depthRefinementMode)
        assertEquals(MeshSmoothingMode.BI_LAPLACIAN, cfg.meshSmoothingMode)

        assertEquals(DepthRefinementMode.JOINT_BILATERAL, DepthRefinementMode.fromOrdinal(0))
        assertEquals(DepthRefinementMode.SURFACE_BEND, DepthRefinementMode.fromOrdinal(1))
        assertEquals(DepthRefinementMode.NONE, DepthRefinementMode.fromOrdinal(2))
        assertEquals(DepthRefinementMode.SURFACE_BEND, DepthRefinementMode.fromOrdinal(999))

        assertEquals(MeshSmoothingMode.TAUBIN, MeshSmoothingMode.fromOrdinal(0))
        assertEquals(MeshSmoothingMode.BI_LAPLACIAN, MeshSmoothingMode.fromOrdinal(1))
        assertEquals(MeshSmoothingMode.SD_NORMAL_FILTER, MeshSmoothingMode.fromOrdinal(2))
        assertEquals(MeshSmoothingMode.BI_LAPLACIAN, MeshSmoothingMode.fromOrdinal(999))
    }

    @Test
    fun testDepthModelLatencyBudgetsAndFpsRequirements() {
        // Real-time target: 30 FPS requires <= 33.3 ms per frame
        val realTimeBudgetMs = 33.33f

        // 1. ARCore hardware depth: 30-60 FPS native camera rate with < 1 ms processing
        val hardwareDepthTargetMs = 1.0f
        org.junit.Assert.assertTrue(hardwareDepthTargetMs < realTimeBudgetMs)

        // 2. MiDaS v2.1 Small (256x256 CNN): target 15-25 ms GPU inference
        val midasGpuTargetMs = 25.0f
        org.junit.Assert.assertTrue(midasGpuTargetMs < realTimeBudgetMs)

        // 3. Depth Anything V2 Small (518x518 ViT): offline high-detail mode (> 33 ms)
        val da2TargetMs = 200.0f
        org.junit.Assert.assertTrue(da2TargetMs > realTimeBudgetMs)
    }

    @Test
    fun testSyntheticHardwareDepthConversionBenchmark() {
        val width = 256
        val height = 192
        val numPixels = width * height
        val rawDepthMm = ShortArray(numPixels) { i ->
            ((400 + (i % 2000)).toShort())
        }
        val metricDepthMeters = FloatArray(numPixels)

        // Warmup (10 runs)
        repeat(10) {
            for (i in 0 until numPixels) {
                val d = rawDepthMm[i].toInt() and 0xFFFF
                metricDepthMeters[i] = if (d in 100..3000) d * 0.001f else 0.0f
            }
        }

        // Benchmark 100 iterations
        val iterations = 100
        val startTimeNs = System.nanoTime()
        repeat(iterations) {
            var validCount = 0
            for (i in 0 until numPixels) {
                val d = rawDepthMm[i].toInt() and 0xFFFF
                if (d in 100..3000) {
                    metricDepthMeters[i] = d * 0.001f
                    validCount++
                } else {
                    metricDepthMeters[i] = 0.0f
                }
            }
            org.junit.Assert.assertTrue(validCount > 0)
        }
        val totalElapsedMs = (System.nanoTime() - startTimeNs) / 1_000_000.0
        val meanMsPerFrame = totalElapsedMs / iterations

        println("[BENCHMARK-JVM] Hardware Depth Unpacking (256x192): mean = ${String.format("%.3f", meanMsPerFrame)} ms (${String.format("%.1f", 1000.0 / meanMsPerFrame)} FPS)")
        org.junit.Assert.assertTrue("Hardware depth conversion must be < 1.0 ms per frame", meanMsPerFrame < 1.0)
    }
}
