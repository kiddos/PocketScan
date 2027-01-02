package app.kiddos.pocketscan.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

private class InMemoryScanConfigStorage : ScanConfigStorage {
    private val map = mutableMapOf<String, Any>()

    override fun getBoolean(key: String, defaultValue: Boolean): Boolean =
        map[key] as? Boolean ?: defaultValue

    override fun getInt(key: String, defaultValue: Int): Int =
        map[key] as? Int ?: defaultValue

    override fun getFloat(key: String, defaultValue: Float): Float =
        map[key] as? Float ?: defaultValue

    override fun edit(block: ScanConfigStorage.Editor.() -> Unit) {
        val editor = object : ScanConfigStorage.Editor {
            override fun putBoolean(key: String, value: Boolean) {
                map[key] = value
            }

            override fun putInt(key: String, value: Int) {
                map[key] = value
            }

            override fun putFloat(key: String, value: Float) {
                map[key] = value
            }

            override fun clear() {
                map.clear()
            }
        }
        editor.block()
    }
}

class ScanConfigRepositoryTest {

    @Test
    fun `empty storage loads default ScanConfig`() {
        val storage = InMemoryScanConfigStorage()
        val repo = ScanConfigRepository(storage)
        assertEquals(ScanConfig(), repo.config.value)
    }

    @Test
    fun `all configurable fields round-trip across repository instances`() {
        val storage = InMemoryScanConfigStorage()
        val repo = ScanConfigRepository(storage)

        val custom = ScanConfig(
            qualityPreset = VoxelQualityPreset.HIGH_DETAIL,
            depthModel = DepthModelType.MOGE_2_VITS,
            maxDepthMeters = 2.4f,
            minDepthMeters = 0.22f,
            maxCachedKeyframesForReintegration = 180,
            previewMeshMaxTriangles = 35000,
            previewMeshKeyframeInterval = 5,
            previewMeshMinIntervalMs = 3000,
            maxSpatialRefBankSize = 36,
            showDepthPip = false,
            showMeshPreview = false,
            depthRefinementMode = DepthRefinementMode.JOINT_BILATERAL,
            meshSmoothingMode = MeshSmoothingMode.SD_NORMAL_FILTER,
            baSettings = BaSettings(
                enabled = false,
                enableGlobalBa = false,
                lockDepthShift = false,
                useCovisibilityLocalBa = true,
                allowUnverifiedSurfacePoseDrift = true,
                maxScaleDeviation = 0.42f,
                surfaceWeightScale = 1.9f,
                vioPriorScale = 3.2f,
                slidingWindowInterval = 12,
                slidingWindowSize = 14,
                globalIterations = 24,
                surfaceDepthGateMinM = 0.22f,
                surfaceDepthGateRel = 0.14f,
                surfaceDepthWeightRefM = 1.25f,
                loopSurfaceMaxAngleDeg = 60.0f,
                loopSurfaceMinCovisibility = 0.44f,
                loopSurfaceMinAnchors = 18,
                minAffineScale = 0.30f,
                minInvDepthM = 0.25f,
                maxAffineScale = 3.10f,
                metricAnchorSigma = 0.09f,
                surfacePlaneSigmaM = 0.06f,
                surfaceInvDepthSigma = 0.11f,
                surfaceHuberDelta = 0.08f,
                surfaceLoopDcsDelta = 0.15f,
                surfaceMinNormalCos = 0.70f,
                localSurfaceMinCovisibility = 0.35f,
                nonAdjacentSurfaceMinCovisibility = 0.50f
            ),
            sequentialIcpSettings = SequentialIcpSettings(
                enabled = false,
                usePlaneToPlaneGicp = false,
                enableRelativeDepthScale = false,
                useCeresSolver = false,
                ceresUseCauchyLoss = false,
                enableSiftRansac = true,
                enableLoopSiftRansac = false,
                useAcRansac = false,
                siftReprojWeight = 4.5f,
                maxCorrespondenceDistM = 0.09f,
                maxRmseM = 0.014f,
                maxSameGateRmseRatio = 0.85f,
                minInliers = 160,
                minWellConstrainedDofs = 5,
                maxDeltaTranslationM = 0.035f,
                maxDeltaRotationDeg = 6.5f,
                edgeWeight = 2.3f,
                minIcpDepthM = 0.14f,
                enableLoopIcp = false,
                loopMaxDepthRmseM = 0.022f,
                loopMaxSameGateRmseRatio = 0.82f,
                loopMinDepthInliers = 85,
                loopMaxDeltaTranslationM = 0.085f,
                loopMaxDeltaRotationDeg = 12.5f,
                loopRefinedEdgeWeight = 1.4f,
                minSiftWellConstrainedDofs = 4
            ),
            exportMultiViewRefinement = ExportMultiViewRefinementSettings(
                enabled = false,
                maxNeighbors = 10,
                minBaselineM = 0.07f,
                maxNeighborDistM = 3.8f,
                minViewCos = 0.55f,
                fsvRelTol = 0.095f,
                consistRelTol = 0.11f,
                reprojPxTol256 = 4.5f,
                minFsvRejectViews = 4,
                minUnsupportedObsViews = 5,
                enableConsensusFusion = false,
                maxFusionShiftRel = 0.09f,
                minValidDepthM = 0.08f,
                contDepthRelTol = 0.16f,
                covisOverlapRelTol = 0.32f
            ),
            exportOptions = MeshExportOptions(
                mode = MeshExportMode.CUTAWAY_SOLID,
                planeCutHeightRatio = 0.15f,
                maxHoleBoundaryEdges = 750,
                forceWatertight = true,
                poissonQuality = PoissonQualityPreset.HIGH,
                poissonFlatBaseCut = false,
                extractionMethod = MeshExtractionMethod.SURFACE_NETS,
                autoRemoveTabletop = false,
                shellThicknessMm = 18f,
                shellClosingRadiusMm = 11f,
                cutawayPaddingMm = 45f,
                cutawaySealPinholes = false,
                poissonPointWeight = 6.5f,
                poissonSamplesPerNode = 3.0f,
                poissonScale = 1.25f,
                poissonDirichletBoundary = true,
                holeFairingIterations = 8
            )
        )

        repo.update { custom }

        val reloaded = ScanConfigRepository(storage).config.value
        assertEquals(custom, reloaded)
    }

    @Test
    fun `resetAll restores and persists default ScanConfig`() {
        val storage = InMemoryScanConfigStorage()
        val repo = ScanConfigRepository(storage)

        repo.update {
            it.copy(
                qualityPreset = VoxelQualityPreset.FAST,
                depthModel = DepthModelType.DEPTH_PRO_2_SMALL,
                showDepthPip = false,
                showMeshPreview = false,
                baSettings = it.baSettings.copy(enabled = false, globalIterations = 29),
                exportMultiViewRefinement = it.exportMultiViewRefinement.copy(enabled = false, maxNeighbors = 11)
            )
        }

        val reset = repo.resetAll()
        assertEquals(ScanConfig(), reset)
        assertEquals(ScanConfig(), ScanConfigRepository(storage).config.value)
        assertTrue(reset.showDepthPip)
        assertTrue(reset.baSettings.enabled)
        assertFalse(reset.baSettings.useCovisibilityLocalBa)
    }

    @Test
    fun `out of range enum ordinals fall back safely to defaults`() {
        val storage = InMemoryScanConfigStorage()
        storage.edit {
            putInt("scan.quality_preset", 99)
            putInt("scan.depth_model", -3)
            putInt("scan.depth_refinement_mode", 42)
            putInt("mesh.smoothing_mode", -1)
            putInt("export.mode", 100)
            putInt("export.poisson_quality", -5)
            putInt("export.extraction_method", 88)
        }

        val loaded = ScanConfigPrefsCodec.load(storage)
        assertEquals(VoxelQualityPreset.BALANCED, loaded.qualityPreset)
        assertEquals(DepthModelType.DEPTH_ANYTHING_V2_SMALL, loaded.depthModel)
        assertEquals(DepthRefinementMode.SURFACE_BEND, loaded.depthRefinementMode)
        assertEquals(MeshSmoothingMode.BI_LAPLACIAN, loaded.meshSmoothingMode)
        assertEquals(MeshExportMode.STANDARD_TSDF, loaded.exportOptions.mode)
        assertEquals(PoissonQualityPreset.BALANCED, loaded.exportOptions.poissonQuality)
        assertEquals(MeshExtractionMethod.MARCHING_CUBES, loaded.exportOptions.extractionMethod)
    }

    @Test
    fun `maxDepthMeters supports 10m and clamps above 10m`() {
        val storage = InMemoryScanConfigStorage()
        val repo = ScanConfigRepository(storage)

        repo.update { it.copy(maxDepthMeters = 10.0f) }
        assertEquals(10.0f, ScanConfigRepository(storage).config.value.maxDepthMeters, 1e-5f)

        storage.edit {
            putFloat("scan.max_depth_m", 12.5f)
        }
        assertEquals(10.0f, ScanConfigPrefsCodec.load(storage).maxDepthMeters, 1e-5f)
    }
}
