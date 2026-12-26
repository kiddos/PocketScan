package app.kiddos.pocketscan.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class MeshExportOptionsTest {

    @Test
    fun `enum ordinals and defaults match native C++ expectations`() {
        assertEquals(0, MeshExportMode.STANDARD_TSDF.ordinal)
        assertEquals(1, MeshExportMode.PLANE_CUT_CAP_FILL.ordinal)
        assertEquals(2, MeshExportMode.SCREENED_POISSON.ordinal)
        assertEquals(3, MeshExportMode.TABLETOP_SOLID.ordinal)
        assertEquals(4, MeshExportMode.SOLIDIFIED_SHELL.ordinal)
        assertEquals(5, MeshExportMode.CUTAWAY_SOLID.ordinal)

        assertEquals(8, PoissonQualityPreset.FAST.depth)
        assertEquals(9, PoissonQualityPreset.BALANCED.depth)
        assertEquals(10, PoissonQualityPreset.HIGH.depth)
        assertEquals(PoissonQualityPreset.FAST, PoissonQualityPreset.fromDepth(7))
        assertEquals(PoissonQualityPreset.BALANCED, PoissonQualityPreset.fromDepth(9))
        assertEquals(PoissonQualityPreset.HIGH, PoissonQualityPreset.fromDepth(11))

        assertEquals(0, MeshExtractionMethod.SURFACE_NETS.ordinal)
        assertEquals(1, MeshExtractionMethod.MARCHING_CUBES.ordinal)
        assertEquals(MeshExtractionMethod.SURFACE_NETS, MeshExtractionMethod.fromOrdinal(-1))
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, MeshExtractionMethod.fromOrdinal(1))
        assertEquals(MeshExtractionMethod.SURFACE_NETS, MeshExtractionMethod.fromOrdinal(99))

        val defaults = MeshExportOptions()
        assertEquals(MeshExportMode.STANDARD_TSDF, defaults.mode)
        assertEquals(0.01f, defaults.planeCutHeightRatio, 1e-6f)
        assertEquals(500, defaults.maxHoleBoundaryEdges)
        assertFalse(defaults.forceWatertight)
        assertEquals(PoissonQualityPreset.BALANCED, defaults.poissonQuality)
        assertTrue(defaults.poissonFlatBaseCut)
        assertEquals(MeshExtractionMethod.SURFACE_NETS, defaults.extractionMethod)
        assertTrue(defaults.autoRemoveTabletop)
        assertEquals(12f, defaults.shellThicknessMm, 1e-6f)
        assertEquals(6f, defaults.shellClosingRadiusMm, 1e-6f)
        assertEquals(20f, defaults.cutawayPaddingMm, 1e-6f)
        assertTrue(defaults.cutawaySealPinholes)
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
}
