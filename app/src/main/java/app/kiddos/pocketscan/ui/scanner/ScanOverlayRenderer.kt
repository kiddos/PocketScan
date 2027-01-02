package app.kiddos.pocketscan.ui.scanner

import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.util.Log
import app.kiddos.pocketscan.engine.NativeReconstructionEngine
import app.kiddos.pocketscan.engine.ScanProgress
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.atomic.AtomicBoolean
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.cos
import kotlin.math.sin

/**
 * Phase 5.3.2: OpenGL ES 3.0 `GLSurfaceView.Renderer` for the live AR 3D scanner.
 *
 * Responsibilities:
 *  1. Allocates the `GL_TEXTURE_EXTERNAL_OES` camera texture passed to `ArSession_setCameraTextureName`.
 *  2. Renders the live 60 FPS camera background quad (or a spatial AR grid background when running on
 *     an emulator without hardware ARCore camera feed).
 *  3. Renders the wireframe 3D Region-of-Interest (ROI) bounding box (`GL_LINES`).
 *  4. Renders the sparse metric 3D feature points (`ArPointCloud` via `GL_POINTS`) colored by confidence.
 *  5. Optionally renders a Picture-in-Picture (PiP) debug metric depth heatmap in the corner.
 */
class ScanOverlayRenderer(
    @Volatile private var engine: NativeReconstructionEngine? = null,
    private val displayRotationProvider: () -> Int,
    private val onProgressUpdated: (ScanProgress) -> Unit
) : GLSurfaceView.Renderer {

    var cameraTextureId: Int = 0
        private set

    private var pipTextureId: Int = 0
    private var viewportWidth: Int = 1
    private var viewportHeight: Int = 1

    private val showPipHeatmap = AtomicBoolean(true)
    private val showMeshPreview = AtomicBoolean(true)
    private val isHardwareArActive = AtomicBoolean(false)

    private var bgExternalProgram = 0
    private var bgGridProgram = 0
    private var pointProgram = 0
    private var pipProgram = 0
    private var meshProgram = 0

    private var meshVboId = 0
    private var meshEboId = 0
    private var uploadedPreviewMeshVersion = -1L
    private var previewMeshIndexCount = 0
    private var meshVertexByteBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4096).order(ByteOrder.nativeOrder())
    private var meshIndexByteBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(4096).order(ByteOrder.nativeOrder())

    private val projMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val vpMatrix = FloatArray(16)
    private val cameraWorldPos = FloatArray(3)
    private var frameCount = 0L
    private var lastDisplayRotation = -1

    private val quadPositionsBuffer: FloatBuffer = createFloatBuffer(
        floatArrayOf(
            -1f, -1f,
             1f, -1f,
            -1f,  1f,
             1f,  1f
        )
    )

    private val cameraUvArray = FloatArray(8)
    private val cameraVpMatrix = FloatArray(16)
    private val pipUvArray = FloatArray(8)
    private val cameraUvBuffer: FloatBuffer = createFloatBuffer(
        floatArrayOf(
            0f, 1f,
            1f, 1f,
            0f, 0f,
            1f, 0f
        )
    )

    private val gridUvBuffer: FloatBuffer = createFloatBuffer(
        floatArrayOf(
            0f, 1f,
            1f, 1f,
            0f, 0f,
            1f, 0f
        )
    )

    private val pipUvBuffer: FloatBuffer = createFloatBuffer(
        floatArrayOf(
            0f, 1f,
            1f, 1f,
            0f, 0f,
            1f, 0f
        )
    )

    private val pipQuadVertices: FloatBuffer = createFloatBuffer(
        floatArrayOf(
            // Upper-right corner PiP quad below top HUD in NDC: x in [0.40, 0.92], y in [0.14, 0.48]
            0.40f, 0.14f, 0f, 1f,
            0.92f, 0.14f, 1f, 1f,
            0.40f, 0.48f, 0f, 0f,
            0.92f, 0.48f, 1f, 0f
        )
    )

    private var sparsePointsBuffer: FloatBuffer = createFloatBuffer(FloatArray(256 * 4))
    private var currentSparsePointCount = 0
    private var siftPointsBuffer: FloatBuffer = createFloatBuffer(FloatArray(512 * 4))
    private var currentSiftPointCount = 0
    private var hasValidPipTexture = false
    private val pipHeatmapByteBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(PIP_TEX_DIM * PIP_TEX_DIM * 4).order(ByteOrder.nativeOrder())

    fun attachEngine(newEngine: NativeReconstructionEngine?) {
        engine = newEngine
        uploadedPreviewMeshVersion = -1L
        previewMeshIndexCount = 0
        lastDisplayRotation = -1
    }

    fun setShowDepthPip(enabled: Boolean) {
        showPipHeatmap.set(enabled)
    }

    fun setShowMeshPreview(enabled: Boolean) {
        showMeshPreview.set(enabled)
    }

    fun setHardwareArActive(active: Boolean) {
        isHardwareArActive.set(active)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.05f, 0.07f, 0.11f, 1.0f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        cameraTextureId = createExternalOesTexture()
        pipTextureId = createPip2DTexture()

        bgExternalProgram = buildShaderProgram(QUAD_VERTEX_SHADER, EXTERNAL_OES_FRAGMENT_SHADER)
        bgGridProgram = buildShaderProgram(QUAD_VERTEX_SHADER, GRID_BG_FRAGMENT_SHADER)
        pointProgram = buildShaderProgram(POINT_VERTEX_SHADER, POINT_FRAGMENT_SHADER)
        pipProgram = buildShaderProgram(PIP_VERTEX_SHADER, PIP_HEATMAP_FRAGMENT_SHADER)
        meshProgram = buildShaderProgram(MESH_VERTEX_SHADER, MESH_FRAGMENT_SHADER)

        val buffers = IntArray(2)
        GLES30.glGenBuffers(2, buffers, 0)
        meshVboId = buffers[0]
        meshEboId = buffers[1]
        uploadedPreviewMeshVersion = -1L
        previewMeshIndexCount = 0
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = width.coerceAtLeast(1)
        viewportHeight = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)

        val aspect = viewportWidth.toFloat() / viewportHeight.toFloat()
        Matrix.perspectiveM(projMatrix, 0, 55.0f, aspect, 0.05f, 10.0f)

        val rotation = displayRotationProvider()
        lastDisplayRotation = rotation
        engine?.onSurfaceChanged(rotation, viewportWidth, viewportHeight)
    }

    override fun onDrawFrame(gl: GL10?) {
        frameCount++
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        val currentEngine = engine
        val currentRotation = displayRotationProvider()
        if (currentRotation != lastDisplayRotation && currentEngine != null) {
            lastDisplayRotation = currentRotation
            currentEngine.onSurfaceChanged(currentRotation, viewportWidth, viewportHeight)
        }

        // 1. Step native pipeline on GL thread and broadcast throttled telemetry
        val progress = currentEngine?.onDrawFrame(cameraTextureId)
            ?: ScanProgress(0, 0f, 1f, 0, ScanProgress.TRACKING_STATE_PAUSED)
        onProgressUpdated(progress)

        // 2. Render 60 FPS background quad
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        if (isHardwareArActive.get() && currentEngine != null) {
            drawExternalCameraBackground(currentEngine)
        } else {
            drawSpatialGridBackground()
        }
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)

        // 3. Compute view-projection matrix (AR camera VP matrix when tracking, gentle orbit in simulated mode)
        val hasRealCameraPose = isHardwareArActive.get() &&
            currentEngine != null &&
            currentEngine.getCameraViewProjectionMatrix(cameraVpMatrix)
        if (hasRealCameraPose) {
            System.arraycopy(cameraVpMatrix, 0, vpMatrix, 0, 16)
            cameraWorldPos[0] = progress.posX
            cameraWorldPos[1] = progress.posY
            cameraWorldPos[2] = progress.posZ
        } else {
            val cx = 0f
            val cy = 0f
            val cz = -0.5f
            val angle = (frameCount % 720L).toFloat() * (Math.PI.toFloat() / 360.0f)
            val eyeX = cx + 2.15f * sin(angle * 0.35f)
            val eyeY = cy + 0.95f
            val eyeZ = cz + 2.95f * cos(angle * 0.35f)
            cameraWorldPos[0] = eyeX
            cameraWorldPos[1] = eyeY
            cameraWorldPos[2] = eyeZ

            Matrix.setLookAtM(
                viewMatrix, 0,
                eyeX, eyeY, eyeZ,
                cx, cy, cz,
                0f, 1f, 0f
            )
            Matrix.multiplyMM(vpMatrix, 0, projMatrix, 0, viewMatrix, 0)
        }

        // 3.5. Render live semi-transparent 3D preview mesh in AR world space
        if (showMeshPreview.get() && currentEngine != null) {
            updateAndDrawPreviewMesh(currentEngine)
        }

        // 4. Render sparse metric 3D feature points (ArPointCloud) and extracted SIFT keypoints
        if (currentEngine != null) {
            drawSparseFeaturePoints(currentEngine)
            drawSiftFeaturePoints(currentEngine)
        }

        // 6. Render Picture-in-Picture (PiP) debug metric depth heatmap in the corner
        if (showPipHeatmap.get() && currentEngine != null) {
            updateAndDrawPipDepthHeatmap(currentEngine)
        }
    }

    private fun drawExternalCameraBackground(currentEngine: NativeReconstructionEngine) {
        if (bgExternalProgram == 0 || cameraTextureId == 0) return
        GLES30.glUseProgram(bgExternalProgram)

        if (currentEngine.getCameraTextureUvs(cameraUvArray)) {
            cameraUvBuffer.clear()
            cameraUvBuffer.put(cameraUvArray)
            cameraUvBuffer.position(0)
        }

        quadPositionsBuffer.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, quadPositionsBuffer)

        cameraUvBuffer.position(0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 8, cameraUvBuffer)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, cameraTextureId)
        val texLoc = GLES30.glGetUniformLocation(bgExternalProgram, "uCameraTex")
        GLES30.glUniform1i(texLoc, 0)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
    }

    private fun drawSpatialGridBackground() {
        if (bgGridProgram == 0) return
        GLES30.glUseProgram(bgGridProgram)

        quadPositionsBuffer.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 8, quadPositionsBuffer)

        gridUvBuffer.position(0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 8, gridUvBuffer)

        val timeLoc = GLES30.glGetUniformLocation(bgGridProgram, "uTime")
        GLES30.glUniform1f(timeLoc, (frameCount % 1000L) * 0.016f)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
    }

    private fun drawSparseFeaturePoints(currentEngine: NativeReconstructionEngine) {
        if (pointProgram == 0) return

        // Poll live sparse feature points on every frame for immediate visual feedback
        val pts = currentEngine.getLatestSparsePoints(512)
        if (pts != null && pts.size >= 4) {
            if (sparsePointsBuffer.capacity() < pts.size) {
                sparsePointsBuffer = createFloatBuffer(pts)
            } else {
                sparsePointsBuffer.clear()
                sparsePointsBuffer.put(pts)
                sparsePointsBuffer.position(0)
            }
            currentSparsePointCount = pts.size / 4
        } else {
            currentSparsePointCount = 0
        }

        if (currentSparsePointCount <= 0) return

        // Render keypoints directly on top of camera feed without depth occlusion
        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(pointProgram)
        val mvpLoc = GLES30.glGetUniformLocation(pointProgram, "uMvp")
        GLES30.glUniformMatrix4fv(mvpLoc, 1, false, vpMatrix, 0)
        val styleLoc = GLES30.glGetUniformLocation(pointProgram, "uPointStyle")
        if (styleLoc >= 0) {
            GLES30.glUniform1i(styleLoc, 0)
        }

        sparsePointsBuffer.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 4, GLES30.GL_FLOAT, false, 16, sparsePointsBuffer)
        GLES30.glDrawArrays(GLES30.GL_POINTS, 0, currentSparsePointCount)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun drawSiftFeaturePoints(currentEngine: NativeReconstructionEngine) {
        if (pointProgram == 0) return

        val pts = currentEngine.getLatestSiftPoints(512)
        if (pts != null && pts.size >= 4) {
            if (siftPointsBuffer.capacity() < pts.size) {
                siftPointsBuffer = createFloatBuffer(pts)
            } else {
                siftPointsBuffer.clear()
                siftPointsBuffer.put(pts)
                siftPointsBuffer.position(0)
            }
            currentSiftPointCount = pts.size / 4
        } else {
            currentSiftPointCount = 0
        }

        if (currentSiftPointCount <= 0) return

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(pointProgram)
        val mvpLoc = GLES30.glGetUniformLocation(pointProgram, "uMvp")
        GLES30.glUniformMatrix4fv(mvpLoc, 1, false, vpMatrix, 0)
        val styleLoc = GLES30.glGetUniformLocation(pointProgram, "uPointStyle")
        if (styleLoc >= 0) {
            GLES30.glUniform1i(styleLoc, 1)
        }

        siftPointsBuffer.position(0)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 4, GLES30.GL_FLOAT, false, 16, siftPointsBuffer)
        GLES30.glDrawArrays(GLES30.GL_POINTS, 0, currentSiftPointCount)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun updateAndDrawPreviewMesh(currentEngine: NativeReconstructionEngine) {
        if (meshProgram == 0 || meshVboId == 0 || meshEboId == 0) return

        val verBefore = currentEngine.getPreviewMeshVersion()
        if (verBefore != uploadedPreviewMeshVersion) {
            val vertices = currentEngine.getPreviewMeshVertices()
            val indices = currentEngine.getPreviewMeshIndices()
            val verAfter = currentEngine.getPreviewMeshVersion()
            if (verAfter != verBefore) {
                // Concurrent update occurred between vertex and index fetches; retry next frame
                return
            }
            if (vertices == null || indices == null ||
                vertices.isEmpty() || indices.isEmpty() ||
                vertices.size % 9 != 0 || indices.size % 3 != 0
            ) {
                previewMeshIndexCount = 0
                uploadedPreviewMeshVersion = verBefore
            } else {
                val vertexCount = vertices.size / 9
                var indicesValid = true
                for (idx in indices) {
                    if (idx < 0 || idx >= vertexCount) {
                        indicesValid = false
                        break
                    }
                }
                if (!indicesValid) return

                val vertexBytes = vertices.size * 4
                if (meshVertexByteBuffer.capacity() < vertexBytes) {
                    meshVertexByteBuffer =
                        ByteBuffer.allocateDirect(vertexBytes).order(ByteOrder.nativeOrder())
                }
                meshVertexByteBuffer.clear()
                meshVertexByteBuffer.asFloatBuffer().put(vertices)
                meshVertexByteBuffer.limit(vertexBytes)
                meshVertexByteBuffer.position(0)

                val indexBytes = indices.size * 4
                if (meshIndexByteBuffer.capacity() < indexBytes) {
                    meshIndexByteBuffer =
                        ByteBuffer.allocateDirect(indexBytes).order(ByteOrder.nativeOrder())
                }
                meshIndexByteBuffer.clear()
                meshIndexByteBuffer.asIntBuffer().put(indices)
                meshIndexByteBuffer.limit(indexBytes)
                meshIndexByteBuffer.position(0)

                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, meshVboId)
                GLES30.glBufferData(
                    GLES30.GL_ARRAY_BUFFER,
                    vertexBytes,
                    meshVertexByteBuffer,
                    GLES30.GL_DYNAMIC_DRAW
                )
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)

                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, meshEboId)
                GLES30.glBufferData(
                    GLES30.GL_ELEMENT_ARRAY_BUFFER,
                    indexBytes,
                    meshIndexByteBuffer,
                    GLES30.GL_DYNAMIC_DRAW
                )
                GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0)

                previewMeshIndexCount = indices.size
                uploadedPreviewMeshVersion = verBefore
            }
        }

        if (previewMeshIndexCount <= 0) return

        GLES30.glUseProgram(meshProgram)
        val mvpLoc = GLES30.glGetUniformLocation(meshProgram, "uMvp")
        val alphaLoc = GLES30.glGetUniformLocation(meshProgram, "uAlpha")
        val camPosLoc = GLES30.glGetUniformLocation(meshProgram, "uCameraPos")
        GLES30.glUniformMatrix4fv(mvpLoc, 1, false, vpMatrix, 0)
        GLES30.glUniform1f(alphaLoc, 0.68f)
        if (camPosLoc >= 0) {
            GLES30.glUniform3f(camPosLoc, cameraWorldPos[0], cameraWorldPos[1], cameraWorldPos[2])
        }

        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, meshVboId)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, meshEboId)

        val strideBytes = 9 * 4
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, strideBytes, 0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, strideBytes, 3 * 4)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 3, GLES30.GL_FLOAT, false, strideBytes, 6 * 4)

        // Pass 1: Depth pre-pass prevents internal triangle self-overdraw in the transparent mesh
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthMask(true)
        GLES30.glDepthFunc(GLES30.GL_LESS)
        GLES30.glColorMask(false, false, false, false)
        GLES30.glDrawElements(
            GLES30.GL_TRIANGLES,
            previewMeshIndexCount,
            GLES30.GL_UNSIGNED_INT,
            0
        )

        // Pass 2: Semi-transparent lit color pass against the pre-populated depth buffer
        GLES30.glColorMask(true, true, true, true)
        GLES30.glDepthMask(false)
        GLES30.glDepthFunc(GLES30.GL_LEQUAL)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glDrawElements(
            GLES30.GL_TRIANGLES,
            previewMeshIndexCount,
            GLES30.GL_UNSIGNED_INT,
            0
        )

        // Restore default GL state for subsequent wireframe, point cloud, and PiP passes
        GLES30.glDepthMask(true)
        GLES30.glDepthFunc(GLES30.GL_LESS)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        GLES30.glBindBuffer(GLES30.GL_ELEMENT_ARRAY_BUFFER, 0)
    }

    private fun updateAndDrawPipDepthHeatmap(currentEngine: NativeReconstructionEngine) {
        if (pipProgram == 0 || pipTextureId == 0) return

        val rgbaBytes = currentEngine.getLatestDepthHeatmapRgba(PIP_TEX_DIM, PIP_TEX_DIM)
        if (rgbaBytes != null && rgbaBytes.size == PIP_TEX_DIM * PIP_TEX_DIM * 4) {
            pipHeatmapByteBuffer.clear()
            pipHeatmapByteBuffer.put(rgbaBytes)
            pipHeatmapByteBuffer.position(0)

            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, pipTextureId)
            GLES30.glTexSubImage2D(
                GLES30.GL_TEXTURE_2D,
                0,
                0,
                0,
                PIP_TEX_DIM,
                PIP_TEX_DIM,
                GLES30.GL_RGBA,
                GLES30.GL_UNSIGNED_BYTE,
                pipHeatmapByteBuffer
            )
            hasValidPipTexture = true
        }

        if (!hasValidPipTexture) return

        GLES30.glDisable(GLES30.GL_DEPTH_TEST)
        GLES30.glUseProgram(pipProgram)

        pipQuadVertices.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, pipQuadVertices)

        pipQuadVertices.position(2)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, pipQuadVertices)

        val texUvBuffer = if (isHardwareArActive.get() && currentEngine.getCpuImageTextureUvs(pipUvArray)) {
            pipUvBuffer.clear()
            pipUvBuffer.put(pipUvArray)
            pipUvBuffer.position(0)
            pipUvBuffer
        } else {
            gridUvBuffer
        }
        texUvBuffer.position(0)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, 8, texUvBuffer)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, pipTextureId)
        val texLoc = GLES30.glGetUniformLocation(pipProgram, "uHeatmapTex")
        GLES30.glUniform1i(texLoc, 0)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
    }

    private fun createExternalOesTexture(): Int {
        val textures = IntArray(1)
        GLES30.glGenTextures(1, textures, 0)
        val texId = textures[0]
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, texId)
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_WRAP_S,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_WRAP_T,
            GLES30.GL_CLAMP_TO_EDGE
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_MIN_FILTER,
            GLES30.GL_LINEAR
        )
        GLES30.glTexParameteri(
            GLES11Ext.GL_TEXTURE_EXTERNAL_OES,
            GLES30.GL_TEXTURE_MAG_FILTER,
            GLES30.GL_LINEAR
        )
        return texId
    }

    private fun createPip2DTexture(): Int {
        val textures = IntArray(1)
        GLES30.glGenTextures(1, textures, 0)
        val texId = textures[0]
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA,
            PIP_TEX_DIM,
            PIP_TEX_DIM,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            null
        )
        return texId
    }

    private fun buildShaderProgram(vertexSrc: String, fragmentSrc: String): Int {
        val vs = compileShader(GLES30.GL_VERTEX_SHADER, vertexSrc)
        val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fragmentSrc)
        if (vs == 0 || fs == 0) return 0

        val prog = GLES30.glCreateProgram()
        GLES30.glAttachShader(prog, vs)
        GLES30.glAttachShader(prog, fs)
        GLES30.glLinkProgram(prog)
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        val linkStatus = IntArray(1)
        GLES30.glGetProgramiv(prog, GLES30.GL_LINK_STATUS, linkStatus, 0)
        if (linkStatus[0] == 0) {
            Log.e("ScanOverlayRenderer", "Program link failed: ${GLES30.glGetProgramInfoLog(prog)}")
            GLES30.glDeleteProgram(prog)
            return 0
        }
        return prog
    }

    private fun compileShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, source)
        GLES30.glCompileShader(shader)
        val status = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            Log.e("ScanOverlayRenderer", "Shader compile failed (type=$type): ${GLES30.glGetShaderInfoLog(shader)}")
            GLES30.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    private fun createFloatBuffer(data: FloatArray): FloatBuffer {
        return ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(data)
                position(0)
            }
    }

    companion object {
        private const val PIP_TEX_DIM = 96

        private const val QUAD_VERTEX_SHADER = """#version 300 es
            layout(location = 0) in vec2 aPos;
            layout(location = 1) in vec2 aUv;
            out vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        """

        private const val EXTERNAL_OES_FRAGMENT_SHADER = """#version 300 es
            #extension GL_OES_EGL_image_external_essl3 : require
            precision mediump float;
            in vec2 vUv;
            uniform samplerExternalOES uCameraTex;
            out vec4 fragColor;
            void main() {
                fragColor = texture(uCameraTex, vUv);
            }
        """

        private const val GRID_BG_FRAGMENT_SHADER = """#version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform float uTime;
            out vec4 fragColor;
            void main() {
                vec3 topCol = vec3(0.06, 0.09, 0.15);
                vec3 botCol = vec3(0.03, 0.05, 0.09);
                vec3 col = mix(topCol, botCol, vUv.y);
                vec2 grid = abs(fract(vUv * 18.0 - 0.5) - 0.5) / fwidth(vUv * 18.0);
                float line = min(grid.x, grid.y);
                float gridAlpha = 1.0 - min(line, 1.0);
                col += vec3(0.03, 0.14, 0.22) * gridAlpha * 0.45;
                fragColor = vec4(col, 1.0);
            }
        """

        private const val POINT_VERTEX_SHADER = """#version 300 es
            layout(location = 0) in vec4 aPointConf;
            uniform mat4 uMvp;
            uniform highp int uPointStyle;
            out float vConf;
            void main() {
                gl_Position = uMvp * vec4(aPointConf.xyz, 1.0);
                gl_PointSize = (uPointStyle == 1)
                    ? mix(12.0, 18.0, clamp(aPointConf.w, 0.0, 1.0))
                    : mix(14.0, 22.0, clamp(aPointConf.w, 0.0, 1.0));
                vConf = aPointConf.w;
            }
        """

        private const val POINT_FRAGMENT_SHADER = """#version 300 es
            precision mediump float;
            in float vConf;
            uniform highp int uPointStyle;
            out vec4 fragColor;
            void main() {
                vec2 c = gl_PointCoord - vec2(0.5);
                if (uPointStyle == 1) {
                    float d = abs(c.x) + abs(c.y);
                    if (d > 0.48) discard;
                    vec3 lowCol = vec3(1.0, 0.25, 0.85);
                    vec3 highCol = vec3(0.0, 0.92, 1.0);
                    vec3 coreCol = mix(lowCol, highCol, clamp(vConf, 0.0, 1.0));
                    if (d > 0.38) {
                        fragColor = vec4(0.04, 0.06, 0.10, 0.95);
                    } else if (d < 0.12) {
                        fragColor = vec4(1.0, 1.0, 1.0, 1.0);
                    } else {
                        fragColor = vec4(coreCol, 0.95);
                    }
                    return;
                }

                float distSq = dot(c, c);
                if (distSq > 0.25) discard;
                
                float dist = sqrt(distSq);
                vec3 lowCol = vec3(1.0, 0.78, 0.18);
                vec3 highCol = vec3(0.18, 0.98, 0.55);
                vec3 coreCol = mix(lowCol, highCol, clamp(vConf, 0.0, 1.0));
                
                // Crisp multi-ring marker for high contrast against camera feed:
                if (dist > 0.40) {
                    // Dark navy border for contrast
                    fragColor = vec4(0.04, 0.06, 0.10, 0.95);
                } else if (dist < 0.15) {
                    // Bright specular center
                    fragColor = vec4(1.0, 1.0, 1.0, 1.0);
                } else {
                    // Confidence-graded core
                    fragColor = vec4(coreCol, 0.95);
                }
            }
        """

        private const val PIP_VERTEX_SHADER = """#version 300 es
            layout(location = 0) in vec2 aPos;
            layout(location = 1) in vec2 aQuadUv;
            layout(location = 2) in vec2 aTexUv;
            out vec2 vQuadUv;
            out vec2 vTexUv;
            void main() {
                vQuadUv = aQuadUv;
                vTexUv = aTexUv;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        """

        private const val PIP_HEATMAP_FRAGMENT_SHADER = """#version 300 es
            precision mediump float;
            in vec2 vQuadUv;
            in vec2 vTexUv;
            uniform sampler2D uHeatmapTex;
            out vec4 fragColor;
            void main() {
                float border = step(vQuadUv.x, 0.03) + step(0.97, vQuadUv.x) + step(vQuadUv.y, 0.03) + step(0.97, vQuadUv.y);
                if (border > 0.0) {
                    fragColor = vec4(0.0, 0.88, 0.76, 0.95);
                } else {
                    fragColor = texture(uHeatmapTex, vTexUv);
                }
            }
        """

        private const val MESH_VERTEX_SHADER = """#version 300 es
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec3 aNormal;
            layout(location = 2) in vec3 aColor;
            uniform mat4 uMvp;
            out vec3 vWorldPos;
            out vec3 vNormal;
            out vec3 vColor;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
                vWorldPos = aPos;
                vNormal = aNormal;
                vColor = aColor;
            }
        """

        private const val MESH_FRAGMENT_SHADER = """#version 300 es
            precision mediump float;
            in vec3 vWorldPos;
            in vec3 vNormal;
            in vec3 vColor;
            uniform float uAlpha;
            uniform vec3 uCameraPos;
            out vec4 fragColor;
            void main() {
                float lenSq = dot(vNormal, vNormal);
                vec3 n = (lenSq > 1e-6) ? (vNormal * inversesqrt(lenSq)) : vec3(0.0, 1.0, 0.0);

                vec3 toCam = uCameraPos - vWorldPos;
                float camDistSq = dot(toCam, toCam);
                vec3 viewDir = (camDistSq > 1e-6) ? (toCam * inversesqrt(camDistSq)) : vec3(0.0, 0.0, 1.0);
                if (dot(n, viewDir) < 0.0) {
                    n = -n;
                }

                // Hemisphere ambient + camera-relative headlight + soft overhead key
                vec3 hemiAmbient = mix(vec3(0.24, 0.27, 0.34), vec3(0.42, 0.44, 0.48), n.y * 0.5 + 0.5);
                float headDiff = max(dot(n, viewDir), 0.0);
                float keyDiff = max(dot(n, normalize(vec3(0.35, 0.85, 0.35))), 0.0);
                vec3 litColor = vColor * (hemiAmbient + 0.45 * headDiff + 0.35 * keyDiff);

                // Subtle Fresnel rim highlight so silhouettes read cleanly over camera feed
                float fresnel = pow(1.0 - clamp(dot(n, viewDir), 0.0, 1.0), 2.5);
                vec3 rimCol = vec3(0.25, 0.85, 0.95) * (fresnel * 0.45);
                float outAlpha = clamp(uAlpha + fresnel * 0.25, 0.0, 0.92);

                fragColor = vec4(clamp(litColor + rimCol, 0.0, 1.0), outAlpha);
            }
        """
    }
}
