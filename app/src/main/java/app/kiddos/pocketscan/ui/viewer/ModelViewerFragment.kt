package app.kiddos.pocketscan.ui.viewer

import android.content.Intent
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Toast
import androidx.core.app.ShareCompat
import androidx.core.content.FileProvider
import androidx.fragment.app.Fragment
import app.kiddos.pocketscan.MainActivity
import app.kiddos.pocketscan.databinding.FragmentModelViewerBinding
import io.github.sceneview.SceneView
import io.github.sceneview.math.Direction
import io.github.sceneview.math.Position
import io.github.sceneview.node.CubeNode
import io.github.sceneview.node.ModelNode
import java.io.File
import java.util.Locale

/**
 * Phase 5.3.3: Filament PBR 3D Mesh Viewer Fragment (`io.github.sceneview.SceneView`).
 *
 * Responsibilities:
 *  - Embeds `io.github.sceneview.SceneView`.
 *  - Loads the exported `.glb` from `File(context.filesDir, "scans/<scan_id>/model.glb")`
 *    via `modelLoader.createModelInstance(file)`.
 *  - Centers and fits the model to the camera frustum with orbit/pan/zoom touch controls,
 *    directional + indirect IBL lighting, wireframe toggle, mesh statistics badge
 *    (`vertexCount`, `triangleCount`), and Android `ShareCompat` / `FileProvider` export
 *    for `.glb` and `.obj` files.
 */
class ModelViewerFragment : Fragment() {

    private var _binding: FragmentModelViewerBinding? = null
    private val binding get() = _binding!!

    private var scanId: String = ""
    private var vertexCount: Int = 0
    private var triangleCount: Int = 0
    private var glbPathArg: String = ""
    private var objPathArg: String = ""

    private var modelNode: ModelNode? = null
    private var wireframeOverlayNode: CubeNode? = null
    private var isWireframeEnabled: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        arguments?.let { args ->
            scanId = args.getString(ARG_SCAN_ID, "")
            vertexCount = args.getInt(ARG_VERTEX_COUNT, 0)
            triangleCount = args.getInt(ARG_TRIANGLE_COUNT, 0)
            glbPathArg = args.getString(ARG_GLB_PATH, "")
            objPathArg = args.getString(ARG_OBJ_PATH, "")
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
        setupToolbarButtons()
        loadAndFitModelInSceneView()
    }

    override fun onDestroyView() {
        modelNode = null
        wireframeOverlayNode = null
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

    private fun loadAndFitModelInSceneView() {
        val glbFile = resolveGlbFile()
        binding.tvModelFilePath.text = "scans/$scanId/${glbFile.name} (${glbFile.length() / 1024} KB)"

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

            // Configure directional + indirect IBL lighting and orbit camera manipulator
            sceneView.mainLightNode?.apply {
                intensity = 115_000.0f
                lightDirection = Direction(0.25f, -0.85f, -0.45f)
            }
            sceneView.environment?.indirectLight?.intensity = 35_000.0f

            sceneView.cameraNode.position = Position(x = 0.0f, y = 0.0f, z = 1.65f)
            sceneView.cameraManipulator = SceneView.createDefaultCameraManipulator(
                orbitHomePosition = Position(x = 0.0f, y = 0.0f, z = 1.65f),
                targetPosition = Position(x = 0.0f, y = 0.0f, z = 0.0f)
            )

            // Load exported .glb via modelLoader.createModelInstance(file)
            val instance = sceneView.modelLoader.createModelInstance(glbFile)
            val node = ModelNode(
                modelInstance = instance,
                autoAnimate = false,
                scaleToUnits = 0.58f,
                centerOrigin = Position(x = 0.0f, y = 0.0f, z = 0.0f)
            ).apply {
                // Translate by -center * scale so off-origin world-space scans sit at (0, 0, 0)
                position = Position(
                    x = -center.x * scale.x,
                    y = -center.y * scale.y,
                    z = -center.z * scale.z
                )
            }

            sceneView.addChildNode(node)
            modelNode = node
        }.onFailure { err ->
            Toast.makeText(
                requireContext(),
                "SceneView load warning: ${err.message}",
                Toast.LENGTH_SHORT
            ).show()
        }
    }

    private fun setupToolbarButtons() {
        binding.btnBackToScanner.setOnClickListener {
            (activity as? MainActivity)?.navigateBackToScanner()
        }

        binding.btnToggleWireframe.setOnClickListener {
            isWireframeEnabled = !isWireframeEnabled
            binding.btnToggleWireframe.text =
                if (isWireframeEnabled) "Wireframe: On" else "Wireframe: Off"
            applyWireframeState(isWireframeEnabled)
            updateStatsBadge()
        }

        binding.btnShareGlb.setOnClickListener {
            shareModelFile(resolveGlbFile(), "model/gltf-binary", "Share 3D Model (.GLB)")
        }

        binding.btnShareObj.setOnClickListener {
            shareModelFile(resolveObjFile(), "model/obj", "Share 3D Mesh (.OBJ)")
        }
    }

    private fun applyWireframeState(enabled: Boolean) {
        runCatching {
            val sceneView = binding.sceneView
            if (enabled) {
                if (wireframeOverlayNode == null) {
                    val mat = sceneView.materialLoader.createColorInstance(
                        color = io.github.sceneview.math.colorOf(0.0f, 0.90f, 0.78f, 0.28f),
                        metallic = 0.1f,
                        roughness = 0.8f
                    )
                    val boxSize = modelNode?.size ?: io.github.sceneview.math.Size(0.85f, 0.85f, 0.85f)
                    wireframeOverlayNode = CubeNode(
                        engine = sceneView.engine,
                        size = boxSize,
                        center = Position(0.0f, 0.0f, 0.0f),
                        materialInstance = mat
                    )
                }
                wireframeOverlayNode?.let { sceneView.addChildNode(it) }
            } else {
                wireframeOverlayNode?.let { sceneView.removeChildNode(it) }
            }
        }
    }

    private fun updateStatsBadge() {
        val modeLabel = if (isWireframeEnabled) "Wireframe + Bounds" else "PBR Shaded"
        binding.tvMeshStatsBadge.text = String.format(
            Locale.US,
            "Vertices: %,d | Triangles: %,d | %s",
            vertexCount,
            triangleCount,
            modeLabel
        )
    }

    private fun shareModelFile(file: File, mimeType: String, chooserTitle: String) {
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
            val uri = FileProvider.getUriForFile(
                ctx,
                "${ctx.packageName}.fileprovider",
                file
            )
            val shareIntent = ShareCompat.IntentBuilder(ctx)
                .setType(mimeType)
                .setStream(uri)
                .setSubject("PocketScan 3D Model (${file.name})")
                .setChooserTitle(chooserTitle)
                .createChooserIntent()
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)

            startActivity(shareIntent)
        }.onFailure { err ->
            Toast.makeText(
                requireContext(),
                "Unable to share ${file.name}: ${err.message}",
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

        fun newInstance(
            scanId: String,
            vertexCount: Int,
            triangleCount: Int,
            glbPath: String,
            objPath: String
        ): ModelViewerFragment {
            return ModelViewerFragment().apply {
                arguments = Bundle().apply {
                    putString(ARG_SCAN_ID, scanId)
                    putInt(ARG_VERTEX_COUNT, vertexCount)
                    putInt(ARG_TRIANGLE_COUNT, triangleCount)
                    putString(ARG_GLB_PATH, glbPath)
                    putString(ARG_OBJ_PATH, objPath)
                }
            }
        }
    }
}
