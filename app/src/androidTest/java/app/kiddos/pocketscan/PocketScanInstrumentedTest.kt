package app.kiddos.pocketscan

import androidx.test.core.app.ActivityScenario
import androidx.test.espresso.Espresso.onView
import androidx.test.espresso.assertion.ViewAssertions.matches
import androidx.test.espresso.matcher.ViewMatchers.isDisplayed
import androidx.test.espresso.matcher.ViewMatchers.withId
import androidx.test.espresso.matcher.ViewMatchers.withText
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import org.hamcrest.CoreMatchers.containsString
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

@RunWith(AndroidJUnit4::class)
class PocketScanInstrumentedTest {

    @Test
    fun testAppContextPackageName() {
        val appContext = InstrumentationRegistry.getInstrumentation().targetContext
        assertEquals("app.kiddos.pocketscan", appContext.packageName)
    }

    @Test
    fun testNativeLibraryAndDiagnostics() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val diagnostics = activity.stringFromJNI()
                assertNotNull("Native diagnostic string must not be null", diagnostics)

                assertTrue(
                    "Expected 'PocketScan Native Ready', got: $diagnostics",
                    diagnostics.contains("PocketScan Native Ready")
                )
                assertTrue(
                    "Expected 'Eigen 3.4.0 (det=1)', got: $diagnostics",
                    diagnostics.contains("Eigen 3.4.0 (det=1)")
                )
                assertTrue(
                    "Expected 'LiteRT', got: $diagnostics",
                    diagnostics.contains("LiteRT v2.19.0")
                )
                assertTrue(
                    "Expected 'Open3D ScalableTSDFVolume initialized', got: $diagnostics",
                    diagnostics.contains("Open3D ScalableTSDFVolume initialized")
                )
                assertTrue(
                    "Expected 'ARCore C SDK linked', got: $diagnostics",
                    diagnostics.contains("ARCore C SDK linked")
                )
                assertTrue(
                    "Expected 'ReconstructionPipeline & JNI Bridge active', got: $diagnostics",
                    diagnostics.contains("ReconstructionPipeline & JNI Bridge active")
                )
            }
        }
    }

    @Test
    fun testModelAssetsUncompressedAndMmappable() {
        val appContext = InstrumentationRegistry.getInstrumentation().targetContext
        val assetManager = appContext.assets

        // 1. Verify Depth Anything V2 Small FP16 model
        val depthModelFd = assetManager.openFd("models/depth_anything_v2_small_fp16.tflite")
        assertNotNull("Depth Anything model AssetFileDescriptor must not be null", depthModelFd)
        assertTrue(
            "Depth Anything model size must be > 10MB, was: ${depthModelFd.length}",
            depthModelFd.length > 10_000_000
        )
        depthModelFd.close()

        // 2. Verify Distill-Any-Depth Small FP16 model
        val dadModelFd = assetManager.openFd("models/distill_any_depth_small_fp16.tflite")
        assertNotNull("Distill-Any-Depth model AssetFileDescriptor must not be null", dadModelFd)
        assertTrue(
            "Distill-Any-Depth model size must be > 10MB, was: ${dadModelFd.length}",
            dadModelFd.length > 10_000_000
        )
        dadModelFd.close()
    }

    @Test
    fun testNativeReconstructionEngineLifecycle() {
        val appContext = InstrumentationRegistry.getInstrumentation().targetContext
        val cacheDir = appContext.cacheDir.absolutePath
        val engine = NativeReconstructionEngine()

        // 1. Initialize native pipeline engine
        val initialized = engine.init(
            assetManager = appContext.assets,
            cacheDir = cacheDir,
            modelAssetPath = "models/depth_anything_v2_small_fp16.tflite",
            voxelSizeMeters = 0.0025f,
            sdfTruncMeters = 0.010f
        )
        assertTrue("Engine must successfully initialize", initialized)
        assertTrue("Engine handle must be valid", engine.isInitialized)

        // 2. Set ROI bounding box
        engine.setRoiBoundingBox(-0.3f, -0.3f, -0.3f, 0.3f, 0.3f, 0.3f)

        // 3. Reset TSDF volume
        engine.resetVolume()

        // 4. Export mesh on empty/reset volume
        val outGlb = File(appContext.cacheDir, "test_export.glb").absolutePath
        val outObj = File(appContext.cacheDir, "test_export.obj").absolutePath
        val summary = engine.extractAndExportMesh(outGlb, outObj)
        assertNotNull("Mesh export summary must not be null", summary)
        // Empty volume produces 0 vertices cleanly without crashing
        assertEquals(0, summary.vertexCount)
        assertEquals(0, summary.triangleCount)

        // 5. Clean teardown
        engine.destroy()
        assertEquals(0L, engine.handle)
    }

    @Test
    fun testMainActivityScenarioDisplaysDiagnostics() {
        val targetPackage = InstrumentationRegistry.getInstrumentation().targetContext.packageName
        InstrumentationRegistry.getInstrumentation().uiAutomation.grantRuntimePermission(
            targetPackage,
            android.Manifest.permission.CAMERA
        )
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val diagnostics = activity.stringFromJNI()
                assertTrue(diagnostics.contains("PocketScan Native Ready"))
                assertTrue(diagnostics.contains("LiteRT"))
                assertTrue(diagnostics.contains("Open3D ScalableTSDFVolume"))
            }
            onView(withId(R.id.fragmentContainer))
                .check(matches(isDisplayed()))
        }
    }
}
