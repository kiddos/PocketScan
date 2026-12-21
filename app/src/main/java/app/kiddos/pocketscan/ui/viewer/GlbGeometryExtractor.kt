package app.kiddos.pocketscan.ui.viewer

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

/**
 * Unscaled metric bounding box and extracted wireframe geometry from a glTF 2.0 binary (.glb).
 */
data class GlbGeometryData(
    val positions: FloatArray,
    val edgeIndices: IntArray,
    val minX: Float,
    val minY: Float,
    val minZ: Float,
    val maxX: Float,
    val maxY: Float,
    val maxZ: Float
) {
    val widthMeters: Float get() = max(0f, maxX - minX)
    val heightMeters: Float get() = max(0f, maxY - minY)
    val depthMeters: Float get() = max(0f, maxZ - minZ)
    val vertexCount: Int get() = positions.size / 3
    val edgeCount: Int get() = edgeIndices.size / 2
}

/**
 * Lightweight, zero-dependency glTF 2.0 binary (.glb) geometry & bounds extractor.
 *
 * Extracts:
 *  - Vertex positions (`POSITION` accessor, FLOAT3 in meters)
 *  - Deduplicated triangle edge indices (`LINES` primitive indices)
 *  - Unscaled metric bounding box (`W x H x D` in meters)
 */
object GlbGeometryExtractor {

    private const val GLB_MAGIC = 0x46546C67 // "glTF"
    private const val CHUNK_JSON = 0x4E4F534A // "JSON"
    private const val CHUNK_BIN = 0x004E4942 // "BIN\0"

    private const val COMPONENT_UNSIGNED_SHORT = 5123
    private const val COMPONENT_UNSIGNED_INT = 5125
    private const val COMPONENT_FLOAT = 5126

    private const val MAX_WIREFRAME_EDGES = 180_000

    fun extract(file: File): GlbGeometryData? {
        if (!file.exists() || file.length() < 20L) return null
        return runCatching { extractBytes(file.readBytes()) }.getOrNull()
    }

    fun extractBytes(bytes: ByteArray): GlbGeometryData? {
        if (bytes.size < 20) return null
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)

        val magic = buf.int
        val version = buf.int
        val totalLen = buf.int
        if (magic != GLB_MAGIC || version != 2 || totalLen > bytes.size) return null

        var jsonText: String? = null
        var binOffset = -1
        var binLength = 0

        while (buf.remaining() >= 8) {
            val chunkLen = buf.int
            val chunkType = buf.int
            if (chunkLen < 0 || chunkLen > buf.remaining()) break
            val chunkStart = buf.position()
            when (chunkType) {
                CHUNK_JSON -> {
                    jsonText = String(bytes, chunkStart, chunkLen, Charsets.UTF_8)
                }
                CHUNK_BIN -> {
                    binOffset = chunkStart
                    binLength = chunkLen
                }
            }
            buf.position(chunkStart + chunkLen)
        }

        val json = jsonText ?: return null
        if (binOffset < 0 || binLength <= 0) return null

        val posAccessorIdx = extractIntProperty(json, "\"POSITION\"\\s*:\\s*(\\d+)") ?: return null
        val idxAccessorIdx = extractIntProperty(json, "\"indices\"\\s*:\\s*(\\d+)") ?: return null

        val accessors = parseObjectArray(json, "accessors")
        val bufferViews = parseObjectArray(json, "bufferViews")

        if (posAccessorIdx !in accessors.indices || idxAccessorIdx !in accessors.indices) return null

        val posAcc = accessors[posAccessorIdx]
        val idxAcc = accessors[idxAccessorIdx]

        val posViewIdx = extractIntProperty(posAcc, "\"bufferView\"\\s*:\\s*(\\d+)") ?: return null
        val posCount = extractIntProperty(posAcc, "\"count\"\\s*:\\s*(\\d+)") ?: return null
        val posCompType = extractIntProperty(posAcc, "\"componentType\"\\s*:\\s*(\\d+)") ?: COMPONENT_FLOAT
        val posAccOffset = extractIntProperty(posAcc, "\"byteOffset\"\\s*:\\s*(\\d+)") ?: 0
        if (posCompType != COMPONENT_FLOAT || posCount <= 0 || posViewIdx !in bufferViews.indices) return null

        val posView = bufferViews[posViewIdx]
        val posViewOffset = extractIntProperty(posView, "\"byteOffset\"\\s*:\\s*(\\d+)") ?: 0
        val posStride = extractIntProperty(posView, "\"byteStride\"\\s*:\\s*(\\d+)") ?: 12

        val idxViewIdx = extractIntProperty(idxAcc, "\"bufferView\"\\s*:\\s*(\\d+)") ?: return null
        val idxCount = extractIntProperty(idxAcc, "\"count\"\\s*:\\s*(\\d+)") ?: return null
        val idxCompType = extractIntProperty(idxAcc, "\"componentType\"\\s*:\\s*(\\d+)") ?: return null
        val idxAccOffset = extractIntProperty(idxAcc, "\"byteOffset\"\\s*:\\s*(\\d+)") ?: 0
        if (idxCount < 3 || idxViewIdx !in bufferViews.indices) return null

        val idxView = bufferViews[idxViewIdx]
        val idxViewOffset = extractIntProperty(idxView, "\"byteOffset\"\\s*:\\s*(\\d+)") ?: 0

        val posStart = binOffset + posViewOffset + posAccOffset
        val positions = FloatArray(posCount * 3)
        var minX = Float.POSITIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY

        for (i in 0 until posCount) {
            val base = posStart + i * posStride
            if (base + 12 > bytes.size) return null
            buf.position(base)
            val x = buf.float
            val y = buf.float
            val z = buf.float
            val out = i * 3
            positions[out] = x
            positions[out + 1] = y
            positions[out + 2] = z
            minX = min(minX, x)
            minY = min(minY, y)
            minZ = min(minZ, z)
            maxX = max(maxX, x)
            maxY = max(maxY, y)
            maxZ = max(maxZ, z)
        }

        val idxStart = binOffset + idxViewOffset + idxAccOffset
        val elemSize = when (idxCompType) {
            COMPONENT_UNSIGNED_SHORT -> 2
            COMPONENT_UNSIGNED_INT -> 4
            else -> return null
        }
        if (idxStart + idxCount * elemSize > bytes.size) return null

        val triCount = idxCount / 3
        val edgeSet = HashSet<Long>(min(triCount * 2, MAX_WIREFRAME_EDGES))
        buf.position(idxStart)

        for (t in 0 until triCount) {
            val i0 = readIndex(buf, idxCompType)
            val i1 = readIndex(buf, idxCompType)
            val i2 = readIndex(buf, idxCompType)
            if (i0 < 0 || i1 < 0 || i2 < 0 ||
                i0 >= posCount || i1 >= posCount || i2 >= posCount
            ) {
                continue
            }
            addEdge(edgeSet, i0, i1)
            addEdge(edgeSet, i1, i2)
            addEdge(edgeSet, i2, i0)
            if (edgeSet.size >= MAX_WIREFRAME_EDGES) break
        }

        val edgeIndices = IntArray(edgeSet.size * 2)
        var k = 0
        for (packed in edgeSet) {
            edgeIndices[k++] = (packed ushr 32).toInt()
            edgeIndices[k++] = (packed and 0xFFFFFFFFL).toInt()
        }

        return GlbGeometryData(
            positions = positions,
            edgeIndices = edgeIndices,
            minX = minX,
            minY = minY,
            minZ = minZ,
            maxX = maxX,
            maxY = maxY,
            maxZ = maxZ
        )
    }

    private fun readIndex(buf: ByteBuffer, componentType: Int): Int {
        return when (componentType) {
            COMPONENT_UNSIGNED_SHORT -> buf.short.toInt() and 0xFFFF
            COMPONENT_UNSIGNED_INT -> buf.int
            else -> -1
        }
    }

    private fun addEdge(edgeSet: HashSet<Long>, a: Int, b: Int) {
        if (a == b) return
        val lo = min(a, b).toLong()
        val hi = max(a, b).toLong()
        edgeSet.add((lo shl 32) or (hi and 0xFFFFFFFFL))
    }

    private fun extractIntProperty(text: String, regexPattern: String): Int? {
        val match = Regex(regexPattern).find(text) ?: return null
        return match.groupValues[1].toIntOrNull()
    }

    private fun parseObjectArray(json: String, arrayKey: String): List<String> {
        val keyMatch = Regex("\"$arrayKey\"\\s*:\\s*\\[").find(json) ?: return emptyList()
        val startBracket = keyMatch.range.last
        var depth = 0
        var inString = false
        var escaped = false
        var objStart = -1
        val objects = ArrayList<String>()

        for (i in (startBracket + 1) until json.length) {
            val ch = json[i]
            if (escaped) {
                escaped = false
                continue
            }
            if (ch == '\\' && inString) {
                escaped = true
                continue
            }
            if (ch == '"') {
                inString = !inString
                continue
            }
            if (inString) continue

            when (ch) {
                '{' -> {
                    if (depth == 0) objStart = i
                    depth++
                }
                '}' -> {
                    depth--
                    if (depth == 0 && objStart >= 0) {
                        objects.add(json.substring(objStart, i + 1))
                        objStart = -1
                    }
                }
                ']' -> {
                    if (depth == 0) break
                }
            }
        }
        return objects
    }
}
