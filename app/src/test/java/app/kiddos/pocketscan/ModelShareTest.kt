package app.kiddos.pocketscan

import app.kiddos.pocketscan.provider.ModelFileProvider
import app.kiddos.pocketscan.ui.viewer.ModelViewerFragment
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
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
        assertEquals("application/gzip", ModelFileProvider.mimeTypeForFileName("scan_123.tar.gz"))
        assertEquals("application/gzip", ModelFileProvider.mimeTypeForFileName("SCAN.TGZ"))
        assertEquals("application/x-tar", ModelFileProvider.mimeTypeForFileName("scan.tar"))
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

    @Test
    fun prepareFileForShare_supportsCustomFileName() {
        val scanDir = tempFolder.newFolder("scans", "scan_456")
        val cacheDir = tempFolder.newFolder("cache")
        val payload = byteArrayOf(0x76, 0x20, 0x31, 0x20, 0x32)
        val source = File(scanDir, "model.obj").apply { writeBytes(payload) }

        val prepared = ModelViewerFragment.prepareFileForShare(source, cacheDir, "desk_lamp.obj")

        assertEquals("desk_lamp.obj", prepared.name)
        assertEquals(File(cacheDir, "share/desk_lamp.obj").absolutePath, prepared.absolutePath)
        assertArrayEquals(payload, prepared.readBytes())
    }

    @Test
    fun validateShareBaseName_acceptsValidNames() {
        assertNull(ModelViewerFragment.validateShareBaseName("model"))
        assertNull(ModelViewerFragment.validateShareBaseName("desk_lamp-01"))
        assertNull(ModelViewerFragment.validateShareBaseName("  living room table  "))
        assertNull(ModelViewerFragment.validateShareBaseName("scan.v2"))
    }

    @Test
    fun validateShareBaseName_rejectsBlankReservedAndInvalidChars() {
        assertNotNull(ModelViewerFragment.validateShareBaseName(""))
        assertNotNull(ModelViewerFragment.validateShareBaseName("   "))
        assertNotNull(ModelViewerFragment.validateShareBaseName("."))
        assertNotNull(ModelViewerFragment.validateShareBaseName(".."))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a/b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a\\b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a:b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a*b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a?b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a\"b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a<b>c"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a|b"))
        assertNotNull(ModelViewerFragment.validateShareBaseName("a\nb"))
    }
}
