package app.kiddos.pocketscan

import app.kiddos.pocketscan.provider.ModelFileProvider
import app.kiddos.pocketscan.ui.viewer.ModelViewerFragment
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelShareTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun mimeTypeForFileName_recognizesGlbAndObjCaseInsensitively() {
        assertEquals("model/gltf-binary", ModelFileProvider.mimeTypeForFileName("model.glb"))
        assertEquals("model/gltf-binary", ModelFileProvider.mimeTypeForFileName("MODEL.GLB"))
        assertEquals("model/obj", ModelFileProvider.mimeTypeForFileName("model.obj"))
        assertNull(ModelFileProvider.mimeTypeForFileName("other.txt"))
        assertNull(ModelFileProvider.mimeTypeForFileName(null))
    }

    @Test
    fun prepareFileForShare_returnsSourceWhenNameAlreadyMatches() {
        val scanDir = tempFolder.newFolder("scans", "scan_123")
        val cacheDir = tempFolder.newFolder("cache")
        val source = File(scanDir, "model.glb").apply { writeBytes(byteArrayOf(1, 2, 3, 4)) }

        val prepared = ModelViewerFragment.prepareFileForShare(source, cacheDir, "model.glb")

        assertEquals(source.absolutePath, prepared.absolutePath)
        assertEquals("model.glb", prepared.name)
    }

    @Test
    fun prepareFileForShare_copiesToExpectedFileNameWhenSourceNameDiffers() {
        val exportDir = tempFolder.newFolder("exports")
        val cacheDir = tempFolder.newFolder("cache")
        val payload = byteArrayOf(0x67, 0x6C, 0x54, 0x46, 0x02, 0x00)
        val source = File(exportDir, "export_123.glb").apply { writeBytes(payload) }

        val prepared = ModelViewerFragment.prepareFileForShare(source, cacheDir, "model.glb")

        assertEquals("model.glb", prepared.name)
        assertEquals(File(cacheDir, "share/model.glb").absolutePath, prepared.absolutePath)
        assertArrayEquals(payload, prepared.readBytes())
    }
}
