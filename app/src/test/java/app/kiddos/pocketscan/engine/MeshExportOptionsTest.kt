package app.kiddos.pocketscan.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MeshExportOptionsTest {

    @Test
    fun `enum ordinals and defaults match native C++ expectations`() {
        assertEquals(0, MeshExportMode.STANDARD_TSDF.ordinal)
        assertEquals(1, MeshExportMode.TABLETOP_SOLID.ordinal)
        assertEquals(2, MeshExportMode.SOLIDIFIED_SHELL.ordinal)
        assertEquals(3, MeshExportMode.CUTAWAY_SOLID.ordinal)

        assertEquals(8, PoissonQualityPreset.FAST.depth)
        assertEquals(9, PoissonQualityPreset.BALANCED.depth)
        assertEquals(10, PoissonQualityPreset.HIGH.depth)
        assertEquals(PoissonQualityPreset.FAST, PoissonQualityPreset.fromDepth(7))
        assertEquals(PoissonQualityPreset.BALANCED, PoissonQualityPreset.fromDepth(9))
        assertEquals(PoissonQualityPreset.HIGH, PoissonQualityPreset.fromDepth(11))

        assertEquals(0, MeshExtractionMethod.SURFACE_NETS.ordinal)
        assertEquals(1, MeshExtractionMethod.MARCHING_CUBES.ordinal)
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, MeshExtractionMethod.fromOrdinal(-1))
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, MeshExtractionMethod.fromOrdinal(1))
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, MeshExtractionMethod.fromOrdinal(99))

        val defaults = MeshExportOptions()
        assertEquals(MeshExportMode.STANDARD_TSDF, defaults.mode)
        assertEquals(0.01f, defaults.planeCutHeightRatio, 1e-6f)
        assertEquals(500, defaults.maxHoleBoundaryEdges)
        assertFalse(defaults.forceWatertight)
        assertEquals(PoissonQualityPreset.BALANCED, defaults.poissonQuality)
        assertTrue(defaults.poissonFlatBaseCut)
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, defaults.extractionMethod)
        assertTrue(defaults.autoRemoveTabletop)
        assertEquals(12f, defaults.shellThicknessMm, 1e-6f)
        assertEquals(6f, defaults.shellClosingRadiusMm, 1e-6f)
        assertEquals(20f, defaults.cutawayPaddingMm, 1e-6f)
        assertTrue(defaults.cutawaySealPinholes)
        assertEquals(4.0f, defaults.poissonPointWeight, 1e-6f)
        assertEquals(1.5f, defaults.poissonSamplesPerNode, 1e-6f)
        assertEquals(1.10f, defaults.poissonScale, 1e-6f)
        assertFalse(defaults.poissonDirichletBoundary)
        assertEquals(5, defaults.holeFairingIterations)
    }

    @Test
    fun `MeshExportSummary preserves watertightness metadata and default args`() {
        val legacy = MeshExportSummary(
            success = true,
            vertexCount = 100,
            triangleCount = 180,
            glbPath = "/tmp/model.glb",
            objPath = "/tmp/model.obj",
            errorMessage = ""
        )
        assertFalse(legacy.isWatertight)
        assertEquals(0, legacy.boundaryEdgeCount)

        val watertight = MeshExportSummary(
            success = true,
            vertexCount = 200,
            triangleCount = 396,
            glbPath = "/tmp/model.glb",
            objPath = "/tmp/model.obj",
            errorMessage = "",
            isWatertight = true,
            boundaryEdgeCount = 0
        )
        assertTrue(watertight.isWatertight)
        assertEquals(0, watertight.boundaryEdgeCount)
    }

    @Test
    fun `BaSettings and ExportMultiViewRefinementSettings defaults match native C++ expectations`() {
        val ba = BaSettings()
        assertTrue(ba.enabled)
        assertTrue(ba.enableGlobalBa)
        assertTrue(ba.lockDepthShift)
        assertFalse(ba.useCovisibilityLocalBa)
        assertFalse(ba.allowUnverifiedSurfacePoseDrift)

        val mv = ExportMultiViewRefinementSettings()
        assertTrue(mv.enabled)
        assertEquals(6, mv.maxNeighbors)
        assertEquals(0.03f, mv.minBaselineM, 1e-6f)
        assertEquals(2.5f, mv.maxNeighborDistM, 1e-6f)
        assertEquals(0.25f, mv.minViewCos, 1e-6f)
        assertEquals(0.065f, mv.fsvRelTol, 1e-6f)
        assertEquals(0.075f, mv.consistRelTol, 1e-6f)
        assertEquals(2.5f, mv.reprojPxTol256, 1e-6f)
        assertEquals(2, mv.minFsvRejectViews)
        assertEquals(3, mv.minUnsupportedObsViews)
        assertTrue(mv.enableConsensusFusion)
        assertEquals(0.06f, mv.maxFusionShiftRel, 1e-6f)
    }
}
