package app.kiddos.pocketscan.ui.viewer

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class GlbGeometryExtractorTest {

    @Test
    fun extractBytes_parsesPositionsUniqueEdgesAndMetricBounds() {
        // Build a 2-triangle quad (4 vertices, 5 unique edges) in meters
        val positions = floatArrayOf(
            0.0f, 0.0f, 0.0f,
            0.25f, 0.0f, 0.0f,
            0.25f, 0.40f, 0.0f,
            0.0f, 0.40f, 0.15f
        )
        val indices = intArrayOf(
            0, 1, 2,
            0, 2, 3
        )

        val glbBytes = buildMinimalGlb(positions, indices)
        val data = GlbGeometryExtractor.extractBytes(glbBytes)

        assertNotNull(data)
        data!!
        assertEquals(4, data.vertexCount)
        assertEquals(5, data.edgeCount)
        assertEquals(10, data.edgeIndices.size)

        assertEquals(0.25f, data.widthMeters, 1e-5f)
        assertEquals(0.40f, data.heightMeters, 1e-5f)
        assertEquals(0.15f, data.depthMeters, 1e-5f)
    }

    @Test
    fun extractBytes_returnsNullForInvalidHeader() {
        assertNull(GlbGeometryExtractor.extractBytes(byteArrayOf(1, 2, 3, 4)))
    }

    private fun buildMinimalGlb(positions: FloatArray, indices: IntArray): ByteArray {
        val posBytes = positions.size * 4
        val idxBytes = indices.size * 4
        val binBytes = posBytes + idxBytes

        val rawJson =
            "{\"asset\":{\"version\":\"2.0\"}," +
                "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1}]}]," +
                "\"buffers\":[{\"byteLength\":$binBytes}]," +
                "\"bufferViews\":[" +
                "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":$posBytes}," +
                "{\"buffer\":0,\"byteOffset\":$posBytes,\"byteLength\":$idxBytes}" +
                "]," +
                "\"accessors\":[" +
                "{\"bufferView\":0,\"componentType\":5126,\"count\":${positions.size / 3},\"type\":\"VEC3\"}," +
                "{\"bufferView\":1,\"componentType\":5125,\"count\":${indices.size},\"type\":\"SCALAR\"}" +
                "]}"
        val paddedJson = buildString {
            append(rawJson)
            while (length % 4 != 0) append(' ')
        }
        val jsonBytes = paddedJson.toByteArray(Charsets.UTF_8)
        val totalLen = 12 + 8 + jsonBytes.size + 8 + binBytes

        val out = ByteBuffer.allocate(totalLen).order(ByteOrder.LITTLE_ENDIAN)
        out.putInt(0x46546C67)
        out.putInt(2)
        out.putInt(totalLen)

        out.putInt(jsonBytes.size)
        out.putInt(0x4E4F534A)
        out.put(jsonBytes)

        out.putInt(binBytes)
        out.putInt(0x004E4942)
        for (p in positions) out.putFloat(p)
        for (idx in indices) out.putInt(idx)

        return out.array()
    }
}
