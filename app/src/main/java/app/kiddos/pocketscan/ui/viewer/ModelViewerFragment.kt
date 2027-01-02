package app.kiddos.pocketscan.ui.viewer

import android.annotation.SuppressLint
import android.content.ClipData
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.os.Bundle
import android.text.Editable
import android.text.InputType
import android.text.TextWatcher
import android.util.Log
import android.view.Choreographer
import android.view.GestureDetector
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.core.content.FileProvider
import androidx.fragment.app.Fragment
import androidx.lifecycle.lifecycleScope
import app.kiddos.pocketscan.MainActivity
import app.kiddos.pocketscan.databinding.FragmentModelViewerBinding
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExtractionMethod
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.PoissonQualityPreset
import app.kiddos.pocketscan.engine.ScanArchivePackager
import app.kiddos.pocketscan.service.ReconstructionJobState
import app.kiddos.pocketscan.service.ReconstructionService
import app.kiddos.pocketscan.ui.common.ExportMeshOptionsSheet
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import com.google.android.filament.Box
import com.google.android.filament.Engine
import com.google.android.filament.EntityManager
import com.google.android.filament.IndexBuffer
import com.google.android.filament.LightManager
import com.google.android.filament.MaterialInstance
import com.google.android.filament.RenderableManager
import com.google.android.filament.Skybox
import com.google.android.filament.VertexBuffer
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.textfield.TextInputEditText
import com.google.android.material.textfield.TextInputLayout
import io.github.sceneview.SceneView
import io.github.sceneview.math.Direction
import io.github.sceneview.math.Position
import io.github.sceneview.math.Rotation
import io.github.sceneview.math.Scale
import io.github.sceneview.math.colorOf
import io.github.sceneview.node.LightNode
import io.github.sceneview.node.ModelNode
import io.github.sceneview.node.Node
import io.github.sceneview.node.RenderableNode
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Filament PBR 3D Mesh Viewer Fragment (`io.github.sceneview.SceneView`).
 *
 * Features:
 *  - Real mesh shading modes: Shaded, Shaded + Wireframe, Wireframe-only, and Matte Clay.
 *  - 3-point studio lighting (key, fill, rim) + indirect IBL.
 *  - Toggleable ground reference grid at y = 0 and Dark/Light studio backdrop.
 *  - Smart grounded auto-framing, metric W x H x D (cm) dimensions badge, Reset View
 *    (button & double-tap), and smooth turntable auto-rotation.
 */
class ModelViewerFragment : Fragment() {

    enum class ViewerShadingMode(val label: String) {
        SHADED("Shaded"),
        SHADED_WIREFRAME("Shaded+Wire"),
        WIREFRAME("Wireframe"),
        CLAY("Clay")
    }

    private var _binding: FragmentModelViewerBinding? = null
    private val binding get() = _binding!!

    private var scanId: String = ""
    private var vertexCount: Int = 0
    private var triangleCount: Int = 0
    private var glbPathArg: String = ""
    private var objPathArg: String = ""
    private var rawMeshPathArg: String = ""
    private var currentExportOptions: MeshExportOptions = MeshExportOptions()
    private var currentSmoothingMode: MeshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN
    private var isWatertight: Boolean = false
    private var boundaryEdgeCount: Int = 0
    private var isReprocessing: Boolean = false
    private var serviceObserversJob: Job? = null
    private var lastShareBaseName: String = DEFAULT_SHARE_BASE_NAME

    private var shadingMode: ViewerShadingMode = ViewerShadingMode.SHADED
    private var isGridVisible: Boolean = true
    private var isLightTheme: Boolean = false
    private var isAutoRotateEnabled: Boolean = false
    private var isUserTouchingScene: Boolean = false

    private var turntableRootNode: Node? = null
    private var modelNode: ModelNode? = null
    private var wireframeNode: RenderableNode? = null
    private var gridNode: RenderableNode? = null
    private var fillLightNode: LightNode? = null
    private var rimLightNode: LightNode? = null

    private var originalMaterialInstances: List<List<MaterialInstance>>? = null
    private var clayMaterialInstance: MaterialInstance? = null
    private var wireframeMaterialInstance: MaterialInstance? = null
    private var gridMaterialInstance: MaterialInstance? = null
    private var customSkybox: Skybox? = null

    private var wireframeVertexBuffer: VertexBuffer? = null
    private var wireframeIndexBuffer: IndexBuffer? = null
    private var gridVertexBuffer: VertexBuffer? = null
    private var gridIndexBuffer: IndexBuffer? = null

    private var homeCameraPos = Position(0.0f, 0.55f, 1.55f)
    private var homeTargetPos = Position(0.0f, 0.25f, 0.0f)
    private var modelBaseScale: Float = 1.0f
    private var modelBasePosition = Position(0f, 0f, 0f)

    private var turntableYawDeg: Float = 0.0f
    private var lastFrameTimeNanos: Long = 0L

    private val turntableFrameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            if (!isAutoRotateEnabled || _binding == null) {
                lastFrameTimeNanos = 0L
                return
            }
            if (lastFrameTimeNanos != 0L && !isUserTouchingScene) {
                val dtSec = ((frameTimeNanos - lastFrameTimeNanos) / 1_000_000_000.0f)
                    .coerceIn(0.0f, 0.1f)
                turntableYawDeg = (turntableYawDeg + dtSec * 24.0f) % 360.0f
                turntableRootNode?.rotation = Rotation(0.0f, turntableYawDeg, 0.0f)
            }
            lastFrameTimeNanos = frameTimeNanos
            Choreographer.getInstance().postFrameCallback(this)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        arguments?.let { args ->
            scanId = args.getString(ARG_SCAN_ID, "")
            vertexCount = args.getInt(ARG_VERTEX_COUNT, 0)
            triangleCount = args.getInt(ARG_TRIANGLE_COUNT, 0)
            glbPathArg = args.getString(ARG_GLB_PATH, "")
            objPathArg = args.getString(ARG_OBJ_PATH, "")
            rawMeshPathArg = args.getString(ARG_RAW_MESH_PATH, "")
            isWatertight = args.getBoolean(ARG_IS_WATERTIGHT, false)
            boundaryEdgeCount = args.getInt(ARG_BOUNDARY_EDGE_COUNT, 0)
            currentSmoothingMode = MeshSmoothingMode.fromOrdinal(args.getInt(ARG_SMOOTHING_MODE, MeshSmoothingMode.BI_LAPLACIAN.ordinal))
            currentExportOptions = MeshExportOptions(
                mode = MeshExportMode.fromOrdinal(args.getInt(ARG_EXPORT_MODE, 0)),
                planeCutHeightRatio = args.getFloat(ARG_PLANE_CUT_RATIO, 0.01f),
                maxHoleBoundaryEdges = args.getInt(ARG_MAX_HOLE_EDGES, 500),
                forceWatertight = args.getBoolean(ARG_FORCE_WATERTIGHT, false),
                poissonQuality = PoissonQualityPreset.fromDepth(args.getInt(ARG_POISSON_DEPTH, 9)),
                poissonFlatBaseCut = args.getBoolean(ARG_POISSON_FLAT_BASE, true),
                extractionMethod = MeshExtractionMethod.fromOrdinal(args.getInt(ARG_EXTRACTION_METHOD, MeshExtractionMethod.MARCHING_CUBES.ordinal)),
                autoRemoveTabletop = args.getBoolean(ARG_AUTO_REMOVE_TABLETOP, true),
                shellThicknessMm = args.getFloat(ARG_SHELL_THICKNESS_MM, 12f),
                shellClosingRadiusMm = args.getFloat(ARG_SHELL_CLOSING_MM, 6f),
                cutawayPaddingMm = args.getFloat(ARG_CUTAWAY_PADDING_MM, 20f),
                cutawaySealPinholes = args.getBoolean(ARG_CUTAWAY_SEAL_PINHOLES, true)
            )
        }
    }

    override fun onCreateView(
        inflater: LayoutInflater,
        container: ViewGroup?,
        savedInstanceState: Bundle?
    ): View {
        _binding = FragmentModelViewerBinding.inflate(inflater, container, false)
        return binding.root
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        updateStatsBadge()
        updateWatertightBadge()
        setupControls()
        setupSceneTouchGestures()
        loadAndFitModelInSceneView()
        updateControlVisualStates()
        observeReconstructionService()
    }

    override fun onResume() {
        super.onResume()
        if (isAutoRotateEnabled) {
            startTurntableLoop()
        }
    }

    override fun onPause() {
        stopTurntableLoop()
        super.onPause()
    }

    override fun onDestroyView() {
        serviceObserversJob?.cancel()
        serviceObserversJob = null
        stopTurntableLoop()
        cleanupFilamentResources()
        modelNode = null
        wireframeNode = null
        gridNode = null
        turntableRootNode = null
        fillLightNode = null
        rimLightNode = null
        originalMaterialInstances = null
        _binding = null
        super.onDestroyView()
    }

    private fun resolveGlbFile(): File {
        val canonicalFile = File(requireContext().filesDir, "scans/$scanId/model.glb")
        if (canonicalFile.exists()) return canonicalFile
        if (glbPathArg.isNotEmpty()) {
            val fallback = File(glbPathArg)
            if (fallback.exists()) return fallback
        }
        return canonicalFile
    }

    private fun resolveObjFile(): File {
        val canonicalFile = File(requireContext().filesDir, "scans/$scanId/model.obj")
        if (canonicalFile.exists()) return canonicalFile
        if (objPathArg.isNotEmpty()) {
            val fallback = File(objPathArg)
            if (fallback.exists()) return fallback
        }
        return canonicalFile
    }

    private fun resolveRawMeshFile(): File {
        val canonicalFile = File(requireContext().filesDir, "scans/$scanId/raw_mesh.bin")
        if (canonicalFile.exists()) return canonicalFile
        if (rawMeshPathArg.isNotEmpty()) {
            val fallback = File(rawMeshPathArg)
            if (fallback.exists()) return fallback
        }
        return canonicalFile
    }

    private fun clearLoadedModelNodes() {
        val sceneView = _binding?.sceneView
        if (sceneView != null && sceneView.isAttachedToWindow) {
            val engine: Engine = sceneView.engine
            runCatching {
                modelNode?.let {
                    turntableRootNode?.removeChildNode(it)
                    it.destroy()
                }
                wireframeNode?.let {
                    turntableRootNode?.removeChildNode(it)
                    it.destroy()
                }
                wireframeVertexBuffer?.let { engine.destroyVertexBuffer(it) }
                wireframeIndexBuffer?.let { engine.destroyIndexBuffer(it) }
                clayMaterialInstance?.let { engine.destroyMaterialInstance(it) }
            }
        }
        modelNode = null
        wireframeNode = null
        wireframeVertexBuffer = null
        wireframeIndexBuffer = null
        clayMaterialInstance = null
        originalMaterialInstances = null
    }

    private fun loadModelIntoRoot(sceneView: SceneView, root: Node, glbFile: File) {
        binding.tvModelFilePath.text = "${glbFile.name} (${glbFile.length() / 1024} KB)"
        val geometryData = GlbGeometryExtractor.extract(glbFile)
        updateDimensionsBadge(geometryData)

        // Load exported .glb without auto-scaling so we can apply exact grounded framing
        val instance = sceneView.modelLoader.createModelInstance(glbFile)
        val node = ModelNode(
            modelInstance = instance,
            autoAnimate = false
        )

        // Compute grounded scale & centered horizontal position from metric bounds
        val minX = geometryData?.minX ?: (node.center.x - node.extents.x)
        val maxX = geometryData?.maxX ?: (node.center.x + node.extents.x)
        val minY = geometryData?.minY ?: (node.center.y - node.extents.y)
        val maxY = geometryData?.maxY ?: (node.center.y + node.extents.y)
        val minZ = geometryData?.minZ ?: (node.center.z - node.extents.z)
        val maxZ = geometryData?.maxZ ?: (node.center.z + node.extents.z)

        val sizeX = max(1e-4f, maxX - minX)
        val sizeY = max(1e-4f, maxY - minY)
        val sizeZ = max(1e-4f, maxZ - minZ)
        val maxDim = max(sizeX, max(sizeY, sizeZ))

        val fitScale = TARGET_NORMALIZED_EXTENT / maxDim
        val centerX = (minX + maxX) * 0.5f
        val centerZ = (minZ + maxZ) * 0.5f

        modelBaseScale = fitScale
        modelBasePosition = Position(
            x = -centerX * fitScale,
            y = -minY * fitScale,
            z = -centerZ * fitScale
        )

        node.scale = Scale(fitScale)
        node.position = modelBasePosition
        root.addChildNode(node)
        modelNode = node

        originalMaterialInstances = node.materialInstances
        clayMaterialInstance = sceneView.materialLoader.createColorInstance(
            color = colorOf(0.76f, 0.78f, 0.82f, 1.0f),
            metallic = 0.0f,
            roughness = 0.72f
        )

        if (geometryData != null && geometryData.edgeIndices.isNotEmpty()) {
            buildWireframeNode(sceneView, root, geometryData)
        }

        // Frame camera comfortably around the grounded model
        val scaledH = sizeY * fitScale
        val scaledW = sizeX * fitScale
        val scaledD = sizeZ * fitScale
        val boundingRadius = 0.5f * sqrt(scaledW * scaledW + scaledH * scaledH + scaledD * scaledD)
        val dist = (boundingRadius * 2.45f).coerceIn(1.15f, 3.20f)

        homeTargetPos = Position(0.0f, scaledH * 0.45f, 0.0f)
        homeCameraPos = Position(dist * 0.35f, scaledH * 0.55f + dist * 0.38f, dist)
        resetCameraView()

        applyShadingMode(shadingMode)
    }

    private fun loadAndFitModelInSceneView() {
        val glbFile = resolveGlbFile()
        binding.tvModelFilePath.text = "${glbFile.name} (${glbFile.length() / 1024} KB)"

        if (!glbFile.exists()) {
            Toast.makeText(
                requireContext(),
                "GLB file not found: ${glbFile.absolutePath}",
                Toast.LENGTH_LONG
            ).show()
            return
        }

        runCatching {
            val sceneView = binding.sceneView
            val engine = sceneView.engine

            setupStudioLightingAndBackdrop(sceneView)

            val root = Node(engine)
            sceneView.addChildNode(root)
            turntableRootNode = root

            loadModelIntoRoot(sceneView, root, glbFile)
            buildGroundGridNode(sceneView)

            applyBackdropTheme(isLightTheme)
            gridNode?.isVisible = isGridVisible
        }.onFailure { err ->
            Toast.makeText(
                requireContext(),
                "SceneView load warning: ${err.message}",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun setupStudioLightingAndBackdrop(sceneView: SceneView) {
        val engine = sceneView.engine

        // Key light (warm studio directional)
        sceneView.mainLightNode?.apply {
            intensity = 110_000.0f
            color = colorOf(1.0f, 0.98f, 0.95f, 1.0f)
            lightDirection = Direction(0.40f, -0.80f, -0.45f)
        }
        sceneView.environment?.indirectLight?.intensity = 38_000.0f

        // Cool fill light from opposite side
        val fill = LightNode(
            engine = engine,
            type = LightManager.Type.DIRECTIONAL
        ) {}.apply {
            intensity = 45_000.0f
            color = colorOf(0.84f, 0.91f, 1.0f, 1.0f)
            lightDirection = Direction(-0.65f, -0.30f, -0.50f)
        }
        sceneView.addChildNode(fill)
        fillLightNode = fill

        // Rim / back light for crisp silhouette separation
        val rim = LightNode(
            engine = engine,
            type = LightManager.Type.DIRECTIONAL
        ) {}.apply {
            intensity = 55_000.0f
            color = colorOf(1.0f, 0.95f, 0.88f, 1.0f)
            lightDirection = Direction(0.0f, -0.35f, 0.90f)
        }
        sceneView.addChildNode(rim)
        rimLightNode = rim
    }

    private fun buildWireframeNode(
        sceneView: SceneView,
        parent: Node,
        geometry: GlbGeometryData
    ) {
        val engine = sceneView.engine
        val vertexCount = geometry.vertexCount
        val edgeIndexCount = geometry.edgeIndices.size

        val vbBuffer = ByteBuffer.allocateDirect(geometry.positions.size * 4)
            .order(ByteOrder.nativeOrder())
        vbBuffer.asFloatBuffer().put(geometry.positions)
        vbBuffer.rewind()

        val vb = VertexBuffer.Builder()
            .vertexCount(vertexCount)
            .bufferCount(1)
            .attribute(
                VertexBuffer.VertexAttribute.POSITION,
                0,
                VertexBuffer.AttributeType.FLOAT3,
                0,
                12
            )
            .build(engine)
        vb.setBufferAt(engine, 0, vbBuffer)
        wireframeVertexBuffer = vb

        val ibBuffer = ByteBuffer.allocateDirect(edgeIndexCount * 4)
            .order(ByteOrder.nativeOrder())
        ibBuffer.asIntBuffer().put(geometry.edgeIndices)
        ibBuffer.rewind()

        val ib = IndexBuffer.Builder()
            .indexCount(edgeIndexCount)
            .bufferType(IndexBuffer.Builder.IndexType.UINT)
            .build(engine)
        ib.setBuffer(engine, ibBuffer)
        wireframeIndexBuffer = ib

        val wireMat = sceneView.materialLoader.createColorInstance(
            color = colorOf(0.18f, 0.88f, 0.82f, 1.0f),
            metallic = 0.0f,
            roughness = 1.0f
        )
        wireframeMaterialInstance = wireMat

        val box = Box(
            (geometry.minX + geometry.maxX) * 0.5f,
            (geometry.minY + geometry.maxY) * 0.5f,
            (geometry.minZ + geometry.maxZ) * 0.5f,
            max(1e-3f, geometry.widthMeters * 0.5f),
            max(1e-3f, geometry.heightMeters * 0.5f),
            max(1e-3f, geometry.depthMeters * 0.5f)
        )

        val entity = EntityManager.get().create()
        val node = RenderableNode(
            engine = engine,
            entity = entity,
            primitiveCount = 1,
            boundingBox = box,
            materialInstances = listOf(wireMat)
        ) {
            geometry(0, RenderableManager.PrimitiveType.LINES, vb, ib, 0, edgeIndexCount)
            culling(false)
            castShadows(false)
            receiveShadows(false)
        }
        node.scale = Scale(modelBaseScale)
        node.position = modelBasePosition
        node.isVisible = false
        parent.addChildNode(node)
        wireframeNode = node
    }

    private fun buildGroundGridNode(sceneView: SceneView) {
        val engine = sceneView.engine
        val halfExtent = 0.85f
        val divisions = 16
        val linesPerAxis = divisions + 1
        val totalLines = linesPerAxis * 2
        val vertCount = totalLines * 2

        val positions = FloatArray(vertCount * 3)
        val indices = IntArray(vertCount)
        var pIdx = 0
        var vIdx = 0

        for (i in 0..divisions) {
            val t = -halfExtent + (2.0f * halfExtent * i) / divisions
            // Line parallel to Z
            positions[pIdx++] = t
            positions[pIdx++] = 0.0f
            positions[pIdx++] = -halfExtent
            indices[vIdx] = vIdx++

            positions[pIdx++] = t
            positions[pIdx++] = 0.0f
            positions[pIdx++] = halfExtent
            indices[vIdx] = vIdx++

            // Line parallel to X
            positions[pIdx++] = -halfExtent
            positions[pIdx++] = 0.0f
            positions[pIdx++] = t
            indices[vIdx] = vIdx++

            positions[pIdx++] = halfExtent
            positions[pIdx++] = 0.0f
            positions[pIdx++] = t
            indices[vIdx] = vIdx++
        }

        val vbBuffer = ByteBuffer.allocateDirect(positions.size * 4).order(ByteOrder.nativeOrder())
        vbBuffer.asFloatBuffer().put(positions)
        vbBuffer.rewind()

        val vb = VertexBuffer.Builder()
            .vertexCount(vertCount)
            .bufferCount(1)
            .attribute(
                VertexBuffer.VertexAttribute.POSITION,
                0,
                VertexBuffer.AttributeType.FLOAT3,
                0,
                12
            )
            .build(engine)
        vb.setBufferAt(engine, 0, vbBuffer)
        gridVertexBuffer = vb

        val ibBuffer = ByteBuffer.allocateDirect(indices.size * 4).order(ByteOrder.nativeOrder())
        ibBuffer.asIntBuffer().put(indices)
        ibBuffer.rewind()

        val ib = IndexBuffer.Builder()
            .indexCount(indices.size)
            .bufferType(IndexBuffer.Builder.IndexType.UINT)
            .build(engine)
        ib.setBuffer(engine, ibBuffer)
        gridIndexBuffer = ib

        val gridMat = sceneView.materialLoader.createColorInstance(
            color = colorOf(0.32f, 0.38f, 0.48f, 0.55f),
            metallic = 0.0f,
            roughness = 1.0f
        )
        gridMaterialInstance = gridMat

        val entity = EntityManager.get().create()
        val node = RenderableNode(
            engine = engine,
            entity = entity,
            primitiveCount = 1,
            boundingBox = Box(0f, 0f, 0f, halfExtent, 0.01f, halfExtent),
            materialInstances = listOf(gridMat)
        ) {
            geometry(0, RenderableManager.PrimitiveType.LINES, vb, ib, 0, indices.size)
            culling(false)
            castShadows(false)
            receiveShadows(false)
        }
        sceneView.addChildNode(node)
        gridNode = node
    }

    private fun setupControls() {
        binding.btnBackToScanner.setOnClickListener {
            stopTurntableLoop()
            cleanupFilamentResources()
            (activity as? MainActivity)?.navigateBackToScanner()
        }

        binding.btnModeShaded.setOnClickListener { selectShadingMode(ViewerShadingMode.SHADED) }
        binding.btnModeShadedWire.setOnClickListener { selectShadingMode(ViewerShadingMode.SHADED_WIREFRAME) }
        binding.btnModeWireframe.setOnClickListener { selectShadingMode(ViewerShadingMode.WIREFRAME) }
        binding.btnModeClay.setOnClickListener { selectShadingMode(ViewerShadingMode.CLAY) }

        binding.btnToggleGrid.setOnClickListener {
            isGridVisible = !isGridVisible
            gridNode?.isVisible = isGridVisible
            updateControlVisualStates()
        }

        binding.btnToggleTheme.setOnClickListener {
            isLightTheme = !isLightTheme
            applyBackdropTheme(isLightTheme)
            updateControlVisualStates()
        }

        binding.btnToggleRotate.setOnClickListener {
            isAutoRotateEnabled = !isAutoRotateEnabled
            if (isAutoRotateEnabled) {
                startTurntableLoop()
            } else {
                stopTurntableLoop()
            }
            updateControlVisualStates()
        }

        binding.btnResetView.setOnClickListener {
            resetCameraView()
        }

        val rawFile = resolveRawMeshFile()
        if (!rawFile.exists()) {
            binding.btnMeshMode.visibility = View.GONE
        }
        binding.btnMeshMode.setOnClickListener {
            if (isReprocessing || !rawFile.exists()) return@setOnClickListener
            ExportMeshOptionsSheet.show(
                context = requireContext(),
                initialOptions = currentExportOptions,
                title = "Rebuild 3D Mesh",
                confirmLabel = "Apply & Rebuild",
                showExtractionMethod = false
            ) { selectedOptions ->
                reprocessMeshInViewer(rawFile, selectedOptions)
            }
        }

        binding.btnShareGlb.setOnClickListener {
            showShareFileNameDialog(
                file = resolveGlbFile(),
                mimeType = "model/gltf-binary",
                chooserTitle = "Share 3D Model (.GLB)",
                extension = ".glb"
            )
        }

        binding.btnShareObj.setOnClickListener {
            showShareFileNameDialog(
                file = resolveObjFile(),
                mimeType = "model/obj",
                chooserTitle = "Share 3D Mesh (.OBJ)",
                extension = ".obj"
            )
        }

        binding.btnShareBundle.setOnClickListener {
            showShareBundleDialog()
        }
    }

    private fun observeReconstructionService() {
        val mainActivity = activity as? MainActivity ?: return
        viewLifecycleOwner.lifecycleScope.launch {
            mainActivity.reconstructionServiceFlow.collectLatest { svc ->
                serviceObserversJob?.cancel()
                if (svc == null) return@collectLatest
                serviceObserversJob = viewLifecycleOwner.lifecycleScope.launch {
                    svc.jobState.collect { job ->
                        if (_binding == null) return@collect
                        handleReprocessJobState(svc, job)
                    }
                }
            }
        }
    }

    private fun handleReprocessJobState(svc: ReconstructionService, job: ReconstructionJobState) {
        when (job) {
            is ReconstructionJobState.Running -> {
                if (job.isReprocess) {
                    isReprocessing = true
                    binding.viewerProgressOverlay.visibility = View.VISIBLE
                    binding.tvViewerProgressStatus.text = job.statusText
                    binding.btnMeshMode.isEnabled = false
                    binding.btnShareGlb.isEnabled = false
                    binding.btnShareObj.isEnabled = false
                    binding.btnShareBundle.isEnabled = false
                }
            }
            is ReconstructionJobState.Completed -> {
                if (job.isReprocess && !job.consumed) {
                    svc.markJobResultConsumed(job.jobId)
                    isReprocessing = false
                    binding.viewerProgressOverlay.visibility = View.GONE
                    binding.btnMeshMode.isEnabled = true
                    binding.btnShareGlb.isEnabled = true
                    binding.btnShareObj.isEnabled = true
                    binding.btnShareBundle.isEnabled = true

                    val glbFile = resolveGlbFile()
                    if (job.scanId == scanId && glbFile.exists()) {
                        currentExportOptions = job.exportOptions
                        vertexCount = job.summary.vertexCount
                        triangleCount = job.summary.triangleCount
                        isWatertight = job.summary.isWatertight
                        boundaryEdgeCount = job.summary.boundaryEdgeCount
                        updateStatsBadge()
                        updateWatertightBadge()

                        val root = turntableRootNode
                        if (root != null) {
                            clearLoadedModelNodes()
                            runCatching {
                                loadModelIntoRoot(binding.sceneView, root, glbFile)
                                applyBackdropTheme(isLightTheme)
                            }.onFailure { err ->
                                Log.e("PocketScanViewer", "Failed to reload reprocessed GLB: ${glbFile.absolutePath}", err)
                            }
                        }
                    }
                }
            }
            is ReconstructionJobState.Failed -> {
                if (job.isReprocess && !job.consumed) {
                    svc.markJobResultConsumed(job.jobId)
                    isReprocessing = false
                    binding.viewerProgressOverlay.visibility = View.GONE
                    binding.btnMeshMode.isEnabled = true
                    binding.btnShareGlb.isEnabled = true
                    binding.btnShareObj.isEnabled = true
                    binding.btnShareBundle.isEnabled = true
                    Log.w("PocketScanViewer", "reprocessMeshInViewer failed: ${job.errorMessage}")
                    Toast.makeText(
                        requireContext(),
                        "Rebuild failed: ${job.errorMessage}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
            ReconstructionJobState.Idle -> Unit
        }
    }

    private fun reprocessMeshInViewer(rawFile: File, options: MeshExportOptions) {
        if (isReprocessing) return
        val glbFile = resolveGlbFile()
        val objFile = resolveObjFile()
        val mainActivity = activity as? MainActivity
        val svc = mainActivity?.reconstructionServiceFlow?.value

        if (svc != null) {
            currentExportOptions = options
            mainActivity.requestNotificationPermissionIfNeeded()
            svc.startMeshReprocess(
                scanId = scanId,
                rawMeshPath = rawFile.absolutePath,
                glbPath = glbFile.absolutePath,
                objPath = objFile.absolutePath,
                smoothingMode = currentSmoothingMode,
                options = options
            )
            return
        }

        // Fallback if service is momentarily unbound
        isReprocessing = true
        currentExportOptions = options

        binding.viewerProgressOverlay.visibility = View.VISIBLE
        binding.tvViewerProgressStatus.text = when (options.mode) {
            MeshExportMode.CUTAWAY_SOLID -> "Building Cutaway Solid Mesh..."
            MeshExportMode.SOLIDIFIED_SHELL -> "Building Solidified Shell Mesh..."
            MeshExportMode.TABLETOP_SOLID -> "Building Tabletop Solid Mesh..."
            MeshExportMode.STANDARD_TSDF -> "Rebuilding Standard TSDF Mesh..."
        }
        binding.btnMeshMode.isEnabled = false
        binding.btnShareGlb.isEnabled = false
        binding.btnShareObj.isEnabled = false
        binding.btnShareBundle.isEnabled = false

        viewLifecycleOwner.lifecycleScope.launch(Dispatchers.IO) {
            val tStart = System.nanoTime()
            val rawBytes = if (rawFile.exists()) rawFile.length() else -1L
            Log.i("PocketScanViewer", "reprocessMeshInViewer start: raw=${rawFile.absolutePath} (${rawBytes}B), mode=${options.mode}, smooth=$currentSmoothingMode")
            val summary = NativeReconstructionEngine.reprocessMesh(
                rawMeshPath = rawFile.absolutePath,
                outputGlbPath = glbFile.absolutePath,
                outputObjPath = objFile.absolutePath,
                smoothingMode = currentSmoothingMode,
                options = options
            )
            val elapsedMs = (System.nanoTime() - tStart) / 1_000_000.0
            val glbExists = glbFile.exists()
            val glbBytes = if (glbExists) glbFile.length() else 0L
            Log.i("PocketScanViewer", "reprocessMeshInViewer done in %.1fms: success=${summary.success}, glbExists=$glbExists (${glbBytes}B), verts=${summary.vertexCount}, tris=${summary.triangleCount}, wt=${summary.isWatertight}, boundary=${summary.boundaryEdgeCount}, err=\"${summary.errorMessage}\"".format(elapsedMs))

            withContext(Dispatchers.Main) {
                isReprocessing = false
                if (_binding == null) return@withContext
                binding.viewerProgressOverlay.visibility = View.GONE
                binding.btnMeshMode.isEnabled = true
                binding.btnShareGlb.isEnabled = true
                binding.btnShareObj.isEnabled = true
                binding.btnShareBundle.isEnabled = true

                if (summary.success && glbFile.exists()) {
                    vertexCount = summary.vertexCount
                    triangleCount = summary.triangleCount
                    isWatertight = summary.isWatertight
                    boundaryEdgeCount = summary.boundaryEdgeCount
                    updateStatsBadge()
                    updateWatertightBadge()

                    val root = turntableRootNode
                    if (root != null) {
                        clearLoadedModelNodes()
                        runCatching {
                            loadModelIntoRoot(binding.sceneView, root, glbFile)
                            applyBackdropTheme(isLightTheme)
                        }.onFailure { err ->
                            Log.e("PocketScanViewer", "Failed to reload reprocessed GLB: ${glbFile.absolutePath}", err)
                        }
                    }
                } else {
                    Log.w("PocketScanViewer", "reprocessMeshInViewer failed: ${summary.errorMessage}")
                    Toast.makeText(
                        requireContext(),
                        "Rebuild failed: ${summary.errorMessage}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun setupSceneTouchGestures() {
        val gestureDetector = GestureDetector(
            requireContext(),
            object : GestureDetector.SimpleOnGestureListener() {
                override fun onDoubleTap(e: MotionEvent): Boolean {
                    resetCameraView()
                    return true
                }
            }
        )

        binding.sceneView.setOnTouchListener { _, event ->
            gestureDetector.onTouchEvent(event)
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> isUserTouchingScene = true
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> isUserTouchingScene = false
            }
            // Return false so SceneView's camera manipulator handles orbit, pan, and pinch-zoom
            false
        }
    }

    private fun selectShadingMode(mode: ViewerShadingMode) {
        shadingMode = mode
        applyShadingMode(mode)
        updateStatsBadge()
        updateControlVisualStates()
    }

    private fun applyShadingMode(mode: ViewerShadingMode) {
        val mNode = modelNode ?: return
        val wNode = wireframeNode

        when (mode) {
            ViewerShadingMode.SHADED -> {
                restoreOriginalMaterials(mNode)
                setModelNodeVisible(mNode, true)
                wNode?.isVisible = false
            }
            ViewerShadingMode.SHADED_WIREFRAME -> {
                restoreOriginalMaterials(mNode)
                setModelNodeVisible(mNode, true)
                wNode?.let {
                    it.scale = Scale(modelBaseScale * 1.0015f)
                    it.isVisible = true
                }
            }
            ViewerShadingMode.WIREFRAME -> {
                setModelNodeVisible(mNode, false)
                wNode?.let {
                    it.scale = Scale(modelBaseScale)
                    it.isVisible = true
                }
            }
            ViewerShadingMode.CLAY -> {
                clayMaterialInstance?.let { clayMat ->
                    mNode.setMaterialInstance(clayMat)
                }
                setModelNodeVisible(mNode, true)
                wNode?.isVisible = false
            }
        }
    }

    private fun restoreOriginalMaterials(node: ModelNode) {
        val originals = originalMaterialInstances ?: return
        node.materialInstances = originals
    }

    private fun setModelNodeVisible(node: ModelNode, visible: Boolean) {
        node.isVisible = visible
        node.setLayerVisible(visible)
    }

    private fun applyBackdropTheme(light: Boolean) {
        val sceneView = _binding?.sceneView ?: return
        val engine = sceneView.engine

        val newSkybox = if (light) {
            Skybox.Builder().color(0.92f, 0.94f, 0.96f, 1.0f).build(engine)
        } else {
            Skybox.Builder().color(0.055f, 0.075f, 0.115f, 1.0f).build(engine)
        }
        val oldSkybox = customSkybox
        sceneView.scene.skybox = newSkybox
        customSkybox = newSkybox
        oldSkybox?.let { runCatching { engine.destroySkybox(it) } }

        // Adapt wireframe and grid colors for high contrast on dark vs light studio backdrop
        wireframeMaterialInstance?.let { mat ->
            val col = if (light) {
                floatArrayOf(0.07f, 0.18f, 0.36f, 1.0f)
            } else {
                floatArrayOf(0.18f, 0.88f, 0.82f, 1.0f)
            }
            runCatching { mat.setParameter("color", col[0], col[1], col[2], col[3]) }
        }
        gridMaterialInstance?.let { mat ->
            val col = if (light) {
                floatArrayOf(0.55f, 0.60f, 0.68f, 0.65f)
            } else {
                floatArrayOf(0.32f, 0.38f, 0.48f, 0.55f)
            }
            runCatching { mat.setParameter("color", col[0], col[1], col[2], col[3]) }
        }
    }

    private fun resetCameraView() {
        val sceneView = _binding?.sceneView ?: return
        turntableYawDeg = 0.0f
        turntableRootNode?.rotation = Rotation(0.0f, 0.0f, 0.0f)

        sceneView.cameraNode.position = homeCameraPos
        sceneView.cameraManipulator = SceneView.createDefaultCameraManipulator(
            orbitHomePosition = homeCameraPos,
            targetPosition = homeTargetPos
        )
    }

    private fun startTurntableLoop() {
        lastFrameTimeNanos = 0L
        Choreographer.getInstance().removeFrameCallback(turntableFrameCallback)
        Choreographer.getInstance().postFrameCallback(turntableFrameCallback)
    }

    private fun stopTurntableLoop() {
        lastFrameTimeNanos = 0L
        Choreographer.getInstance().removeFrameCallback(turntableFrameCallback)
    }

    private fun updateDimensionsBadge(data: GlbGeometryData?) {
        if (data == null) {
            binding.tvModelDimensions.text = "— cm"
            return
        }
        binding.tvModelDimensions.text = String.format(
            Locale.US,
            "%.1f × %.1f × %.1f cm",
            data.widthMeters * 100.0f,
            data.heightMeters * 100.0f,
            data.depthMeters * 100.0f
        )
    }

    private fun updateStatsBadge() {
        binding.tvMeshStatsBadge.text = String.format(
            Locale.US,
            "%,d verts • %,d tris • %s",
            vertexCount,
            triangleCount,
            shadingMode.label
        )
    }

    private fun updateWatertightBadge() {
        if (_binding == null) return
        if (isWatertight) {
            binding.tvWatertightBadge.text = "Watertight ✓"
            binding.tvWatertightBadge.setTextColor(Color.parseColor("#34D399"))
            binding.tvWatertightBadge.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#064E3B"))
        } else {
            binding.tvWatertightBadge.text = if (boundaryEdgeCount > 0) {
                "Open ($boundaryEdgeCount edges)"
            } else {
                "Open"
            }
            binding.tvWatertightBadge.setTextColor(Color.parseColor("#FBBF24"))
            binding.tvWatertightBadge.backgroundTintList =
                ColorStateList.valueOf(Color.parseColor("#1F2937"))
        }
    }

    private fun updateControlVisualStates() {
        if (_binding == null) return

        val activeChipBg = ColorStateList.valueOf(Color.parseColor("#2563EB"))
        val inactiveChipBg = ColorStateList.valueOf(Color.parseColor("#1F2937"))
        val activeText = Color.parseColor("#FFFFFF")
        val inactiveText = Color.parseColor("#D1D5DB")

        val modeButtons = listOf(
            binding.btnModeShaded to ViewerShadingMode.SHADED,
            binding.btnModeShadedWire to ViewerShadingMode.SHADED_WIREFRAME,
            binding.btnModeWireframe to ViewerShadingMode.WIREFRAME,
            binding.btnModeClay to ViewerShadingMode.CLAY
        )
        for ((btn, mode) in modeButtons) {
            val active = shadingMode == mode
            btn.backgroundTintList = if (active) activeChipBg else inactiveChipBg
            btn.setTextColor(if (active) activeText else inactiveText)
        }

        val onToggleBg = ColorStateList.valueOf(Color.parseColor("#0F766E"))
        val offToggleBg = ColorStateList.valueOf(Color.parseColor("#374151"))

        binding.btnToggleGrid.text = if (isGridVisible) "Grid: On" else "Grid: Off"
        binding.btnToggleGrid.backgroundTintList = if (isGridVisible) onToggleBg else offToggleBg

        binding.btnToggleTheme.text = if (isLightTheme) "Studio: Light" else "Studio: Dark"
        binding.btnToggleTheme.backgroundTintList =
            if (isLightTheme) ColorStateList.valueOf(Color.parseColor("#4F46E5")) else offToggleBg

        binding.btnToggleRotate.text = if (isAutoRotateEnabled) "Rotate: On" else "Rotate: Off"
        binding.btnToggleRotate.backgroundTintList = if (isAutoRotateEnabled) onToggleBg else offToggleBg
    }

    private fun cleanupFilamentResources() {
        val sceneView = _binding?.sceneView
        val canTouchFilament = sceneView != null && sceneView.isAttachedToWindow
        if (canTouchFilament) {
            val engine: Engine = sceneView!!.engine
            runCatching {
                modelNode?.let {
                    turntableRootNode?.removeChildNode(it)
                    it.destroy()
                }
                wireframeNode?.let {
                    turntableRootNode?.removeChildNode(it)
                    it.destroy()
                }
                gridNode?.let {
                    sceneView.removeChildNode(it)
                    it.destroy()
                }
                fillLightNode?.let {
                    sceneView.removeChildNode(it)
                    it.destroy()
                }
                rimLightNode?.let {
                    sceneView.removeChildNode(it)
                    it.destroy()
                }
                wireframeVertexBuffer?.let { engine.destroyVertexBuffer(it) }
                wireframeIndexBuffer?.let { engine.destroyIndexBuffer(it) }
                gridVertexBuffer?.let { engine.destroyVertexBuffer(it) }
                gridIndexBuffer?.let { engine.destroyIndexBuffer(it) }
                clayMaterialInstance?.let { engine.destroyMaterialInstance(it) }
                wireframeMaterialInstance?.let { engine.destroyMaterialInstance(it) }
                gridMaterialInstance?.let { engine.destroyMaterialInstance(it) }
                customSkybox?.let {
                    sceneView.scene.skybox = null
                    engine.destroySkybox(it)
                }
            }
        }
        modelNode = null
        wireframeNode = null
        gridNode = null
        turntableRootNode = null
        fillLightNode = null
        rimLightNode = null
        originalMaterialInstances = null
        wireframeVertexBuffer = null
        wireframeIndexBuffer = null
        gridVertexBuffer = null
        gridIndexBuffer = null
        clayMaterialInstance = null
        wireframeMaterialInstance = null
        gridMaterialInstance = null
        customSkybox = null
    }

    private fun showShareBundleDialog() {
        val scanDir = File(requireContext().filesDir, "scans/$scanId")
        if (!scanDir.exists() || !scanDir.isDirectory) {
            Toast.makeText(
                requireContext(),
                "Scan directory not found",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val ctx = requireContext()
        val horizontalMarginPx = (24 * resources.displayMetrics.density).toInt()
        val topMarginPx = (8 * resources.displayMetrics.density).toInt()

        val defaultName = if (scanId.isNotBlank()) scanId else lastShareBaseName
        val editText = TextInputEditText(ctx).apply {
            setText(defaultName)
            setSelection(0, defaultName.length)
            isSingleLine = true
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
        }
        val inputLayout = TextInputLayout(ctx).apply {
            hint = "Bundle name"
            suffixText = ".tar.gz"
            isErrorEnabled = true
            boxBackgroundMode = TextInputLayout.BOX_BACKGROUND_OUTLINE
            addView(editText)
        }
        val container = FrameLayout(ctx).apply {
            setPadding(horizontalMarginPx, topMarginPx, horizontalMarginPx, 0)
            addView(inputLayout)
        }

        val dialog = MaterialAlertDialogBuilder(ctx)
            .setTitle("Share Scan Bundle (.tar.gz)")
            .setMessage("Includes 3D mesh (.glb/.obj), logs, config, and recorded keyframes (if enabled).")
            .setView(container)
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Package & Share") { _, _ ->
                val baseName = editText.text?.toString()?.trim().orEmpty()
                if (validateShareBaseName(baseName) == null) {
                    lastShareBaseName = baseName
                    packageAndShareBundle(scanDir, "$baseName.tar.gz")
                }
            }
            .create()

        dialog.setOnShowListener {
            val positiveButton = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            fun updateValidationState(text: CharSequence?) {
                val error = validateShareBaseName(text?.toString().orEmpty())
                inputLayout.error = error
                positiveButton.isEnabled = (error == null)
            }
            updateValidationState(editText.text)
            editText.addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) {
                    updateValidationState(s)
                }
            })
        }

        dialog.show()
    }

    private fun packageAndShareBundle(scanDir: File, shareFileName: String) {
        if (isReprocessing) return
        val ctx = requireContext()
        val shareDir = File(ctx.cacheDir, "share").apply { mkdirs() }
        val outputTarGz = File(shareDir, shareFileName)

        binding.viewerProgressOverlay.visibility = View.VISIBLE
        binding.tvViewerProgressStatus.text = "Packaging scan bundle..."
        binding.btnMeshMode.isEnabled = false
        binding.btnShareGlb.isEnabled = false
        binding.btnShareObj.isEnabled = false
        binding.btnShareBundle.isEnabled = false

        viewLifecycleOwner.lifecycleScope.launch {
            val result = withContext(Dispatchers.IO) {
                ScanArchivePackager.createScanBundle(scanDir, outputTarGz)
            }
            if (_binding == null) return@launch
            binding.viewerProgressOverlay.visibility = View.GONE
            binding.btnMeshMode.isEnabled = true
            binding.btnShareGlb.isEnabled = true
            binding.btnShareObj.isEnabled = true
            binding.btnShareBundle.isEnabled = true

            if (result.success && outputTarGz.exists()) {
                shareModelFile(
                    file = outputTarGz,
                    mimeType = "application/gzip",
                    chooserTitle = "Share Scan Bundle (.tar.gz)",
                    shareFileName = shareFileName
                )
            } else {
                Toast.makeText(
                    requireContext(),
                    "Failed to create bundle: ${result.errorMessage}",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun showShareFileNameDialog(
        file: File,
        mimeType: String,
        chooserTitle: String,
        extension: String
    ) {
        if (!file.exists()) {
            Toast.makeText(
                requireContext(),
                "Exported file not found: ${file.name}",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        val ctx = requireContext()
        val horizontalMarginPx = (24 * resources.displayMetrics.density).toInt()
        val topMarginPx = (8 * resources.displayMetrics.density).toInt()

        val editText = TextInputEditText(ctx).apply {
            setText(lastShareBaseName)
            setSelection(0, lastShareBaseName.length)
            isSingleLine = true
            inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD
        }
        val inputLayout = TextInputLayout(ctx).apply {
            hint = "File name"
            suffixText = extension
            isErrorEnabled = true
            boxBackgroundMode = TextInputLayout.BOX_BACKGROUND_OUTLINE
            addView(editText)
        }
        val container = FrameLayout(ctx).apply {
            setPadding(horizontalMarginPx, topMarginPx, horizontalMarginPx, 0)
            addView(inputLayout)
        }

        val dialog = MaterialAlertDialogBuilder(ctx)
            .setTitle(chooserTitle)
            .setView(container)
            .setNegativeButton("Cancel", null)
            .setPositiveButton("Share") { _, _ ->
                val baseName = editText.text?.toString()?.trim().orEmpty()
                if (validateShareBaseName(baseName) == null) {
                    lastShareBaseName = baseName
                    shareModelFile(file, mimeType, chooserTitle, "$baseName$extension")
                }
            }
            .create()

        dialog.setOnShowListener {
            val positiveButton = dialog.getButton(AlertDialog.BUTTON_POSITIVE)
            fun updateValidationState(text: CharSequence?) {
                val error = validateShareBaseName(text?.toString().orEmpty())
                inputLayout.error = error
                positiveButton.isEnabled = (error == null)
            }
            updateValidationState(editText.text)
            editText.addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, start: Int, count: Int, after: Int) {}
                override fun onTextChanged(s: CharSequence?, start: Int, before: Int, count: Int) {}
                override fun afterTextChanged(s: Editable?) {
                    updateValidationState(s)
                }
            })
        }

        dialog.show()
    }

    private fun shareModelFile(
        file: File,
        mimeType: String,
        chooserTitle: String,
        shareFileName: String
    ) {
        if (!file.exists()) {
            Toast.makeText(
                requireContext(),
                "Exported file not found: ${file.name}",
                Toast.LENGTH_SHORT
            ).show()
            return
        }

        runCatching {
            val ctx = requireContext()
            val fileToShare = prepareFileForShare(file, ctx.cacheDir, shareFileName)
            val uri = FileProvider.getUriForFile(
                ctx,
                "${ctx.packageName}.fileprovider",
                fileToShare,
                shareFileName
            )
            val sendIntent = Intent(Intent.ACTION_SEND).apply {
                type = mimeType
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_TITLE, shareFileName)
                putExtra(Intent.EXTRA_SUBJECT, shareFileName)
                clipData = ClipData(shareFileName, arrayOf(mimeType), ClipData.Item(uri))
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            val chooserIntent = Intent.createChooser(sendIntent, chooserTitle)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)

            startActivity(chooserIntent)
        }.onFailure { err ->
            Toast.makeText(
                requireContext(),
                "Unable to share $shareFileName: ${err.message}",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    companion object {
        private const val ARG_SCAN_ID = "arg_scan_id"
        private const val ARG_VERTEX_COUNT = "arg_vertex_count"
        private const val ARG_TRIANGLE_COUNT = "arg_triangle_count"
        private const val ARG_GLB_PATH = "arg_glb_path"
        private const val ARG_OBJ_PATH = "arg_obj_path"
        private const val ARG_RAW_MESH_PATH = "arg_raw_mesh_path"
        private const val ARG_EXPORT_MODE = "arg_export_mode"
        private const val ARG_PLANE_CUT_RATIO = "arg_plane_cut_ratio"
        private const val ARG_MAX_HOLE_EDGES = "arg_max_hole_edges"
        private const val ARG_FORCE_WATERTIGHT = "arg_force_watertight"
        private const val ARG_POISSON_DEPTH = "arg_poisson_depth"
        private const val ARG_POISSON_FLAT_BASE = "arg_poisson_flat_base"
        private const val ARG_EXTRACTION_METHOD = "arg_extraction_method"
        private const val ARG_AUTO_REMOVE_TABLETOP = "arg_auto_remove_tabletop"
        private const val ARG_SHELL_THICKNESS_MM = "arg_shell_thickness_mm"
        private const val ARG_SHELL_CLOSING_MM = "arg_shell_closing_mm"
        private const val ARG_CUTAWAY_PADDING_MM = "arg_cutaway_padding_mm"
        private const val ARG_CUTAWAY_SEAL_PINHOLES = "arg_cutaway_seal_pinholes"
        private const val ARG_SMOOTHING_MODE = "arg_smoothing_mode"
        private const val ARG_IS_WATERTIGHT = "arg_is_watertight"
        private const val ARG_BOUNDARY_EDGE_COUNT = "arg_boundary_edge_count"
        private const val TARGET_NORMALIZED_EXTENT = 0.95f
        internal const val DEFAULT_SHARE_BASE_NAME = "model"
        private val INVALID_FILE_NAME_CHARS = Regex("[\\\\/:*?\"<>|\\u0000-\\u001F]")

        internal fun validateShareBaseName(rawInput: String): String? {
            val trimmed = rawInput.trim()
            if (trimmed.isEmpty()) return "Filename cannot be empty"
            if (trimmed == "." || trimmed == "..") return "Invalid filename"
            if (INVALID_FILE_NAME_CHARS.containsMatchIn(trimmed)) {
                return "Cannot contain / \\ : * ? \" < > |"
            }
            return null
        }

        internal fun prepareFileForShare(
            sourceFile: File,
            cacheDir: File,
            expectedFileName: String
        ): File {
            if (sourceFile.name == expectedFileName) {
                return sourceFile
            }
            val shareDir = File(cacheDir, "share").apply { mkdirs() }
            val stagedFile = File(shareDir, expectedFileName)
            sourceFile.copyTo(stagedFile, overwrite = true)
            return stagedFile
        }

        fun newInstance(
            scanId: String,
            vertexCount: Int,
            triangleCount: Int,
            glbPath: String,
            objPath: String,
            rawMeshPath: String = "",
            exportOptions: MeshExportOptions = MeshExportOptions(),
            smoothingMode: MeshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN,
            isWatertight: Boolean = false,
            boundaryEdgeCount: Int = 0
        ): ModelViewerFragment {
            return ModelViewerFragment().apply {
                arguments = Bundle().apply {
                    putString(ARG_SCAN_ID, scanId)
                    putInt(ARG_VERTEX_COUNT, vertexCount)
                    putInt(ARG_TRIANGLE_COUNT, triangleCount)
                    putString(ARG_GLB_PATH, glbPath)
                    putString(ARG_OBJ_PATH, objPath)
                    putString(ARG_RAW_MESH_PATH, rawMeshPath)
                    putInt(ARG_EXPORT_MODE, exportOptions.mode.ordinal)
                    putFloat(ARG_PLANE_CUT_RATIO, exportOptions.planeCutHeightRatio)
                    putInt(ARG_MAX_HOLE_EDGES, exportOptions.maxHoleBoundaryEdges)
                    putBoolean(ARG_FORCE_WATERTIGHT, exportOptions.forceWatertight)
                    putInt(ARG_POISSON_DEPTH, exportOptions.poissonQuality.depth)
                    putBoolean(ARG_POISSON_FLAT_BASE, exportOptions.poissonFlatBaseCut)
                    putInt(ARG_EXTRACTION_METHOD, exportOptions.extractionMethod.ordinal)
                    putBoolean(ARG_AUTO_REMOVE_TABLETOP, exportOptions.autoRemoveTabletop)
                    putFloat(ARG_SHELL_THICKNESS_MM, exportOptions.shellThicknessMm)
                    putFloat(ARG_SHELL_CLOSING_MM, exportOptions.shellClosingRadiusMm)
                    putFloat(ARG_CUTAWAY_PADDING_MM, exportOptions.cutawayPaddingMm)
                    putBoolean(ARG_CUTAWAY_SEAL_PINHOLES, exportOptions.cutawaySealPinholes)
                    putInt(ARG_SMOOTHING_MODE, smoothingMode.ordinal)
                    putBoolean(ARG_IS_WATERTIGHT, isWatertight)
                    putInt(ARG_BOUNDARY_EDGE_COUNT, boundaryEdgeCount)
                }
            }
        }
    }
}
