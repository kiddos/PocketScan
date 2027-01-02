package app.kiddos.pocketscan.engine

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.FileInputStream
import java.nio.charset.StandardCharsets
import java.util.zip.GZIPInputStream

class ScanArchivePackagerTest {

    @get:Rule
    val tempFolder = TemporaryFolder()

    @Test
    fun createScanBundle_packsMeshLogsAndKeyframesIncludingLongPaths() {
        val scanDir = tempFolder.newFolder("scan_abc")
        val glbBytes = "glb-payload".toByteArray(StandardCharsets.UTF_8)
        val objBytes = "v 0 0 0\n".toByteArray(StandardCharsets.UTF_8)
        val logBytes = "native log line\n".toByteArray(StandardCharsets.UTF_8)
        val kfBytes = "pose data\n".toByteArray(StandardCharsets.UTF_8)
        val longRelName = "keyframes/" + "nested_dir_".repeat(9) + "frame_0001.txt"
        val longBytes = "long path payload".toByteArray(StandardCharsets.UTF_8)

        File(scanDir, "model.glb").writeBytes(glbBytes)
        File(scanDir, "model.obj").writeBytes(objBytes)
        File(scanDir, "logs/native.log").apply {
            parentFile?.mkdirs()
            writeBytes(logBytes)
        }
        File(scanDir, "keyframes/poses.txt").apply {
            parentFile?.mkdirs()
            writeBytes(kfBytes)
        }
        File(scanDir, longRelName).apply {
            parentFile?.mkdirs()
            writeBytes(longBytes)
        }

        val outTarGz = File(tempFolder.newFolder("out"), "bundle.tar.gz")
        val result = ScanArchivePackager.createScanBundle(scanDir, outTarGz)

        assertTrue(result.success)
        assertEquals(5, result.entryCount)
        assertTrue(result.archiveBytes > 0L)

        val entries = readTarGzEntries(outTarGz)
        assertEquals(setOf("model.glb", "model.obj", "logs/native.log", "keyframes/poses.txt", longRelName), entries.keys)
        assertEquals("glb-payload", String(entries["model.glb"]!!, StandardCharsets.UTF_8))
        assertEquals("v 0 0 0\n", String(entries["model.obj"]!!, StandardCharsets.UTF_8))
        assertEquals("native log line\n", String(entries["logs/native.log"]!!, StandardCharsets.UTF_8))
        assertEquals("pose data\n", String(entries["keyframes/poses.txt"]!!, StandardCharsets.UTF_8))
        assertEquals("long path payload", String(entries[longRelName]!!, StandardCharsets.UTF_8))
    }

    @Test
    fun pruneOldScanDirectories_keepsRequestedAndNonScanDirs() {
        val scansRoot = tempFolder.newFolder("scans")
        val oldScan = File(scansRoot, "scan_old").apply { mkdirs(); File(this, "model.glb").writeText("old") }
        val latestScan = File(scansRoot, "scan_latest").apply { mkdirs(); File(this, "model.glb").writeText("new") }
        val activeDir = File(scansRoot, "active_recording").apply { mkdirs(); File(this, "native.log").writeText("log") }

        ScanArchivePackager.pruneOldScanDirectories(
            scansRoot = scansRoot,
            keepDirNames = setOf("scan_latest", "active_recording")
        )

        assertFalse(oldScan.exists())
        assertTrue(latestScan.exists())
        assertTrue(activeDir.exists())
    }

    private fun readTarGzEntries(archive: File): Map<String, ByteArray> {
        val rawTar = GZIPInputStream(FileInputStream(archive)).use { it.readBytes() }
        val result = linkedMapOf<String, ByteArray>()
        var offset = 0
        var pendingLongName: String? = null

        while (offset + 512 <= rawTar.size) {
            val header = rawTar.copyOfRange(offset, offset + 512)
            offset += 512
            if (header.all { it.toInt() == 0 }) break

            // Verify POSIX tar header checksum.
            val storedChecksum = readString(header, 148, 8).trim().toLong(8)
            var computed = 0L
            for (i in 0 until 512) {
                val b = if (i in 148 until 156) ' '.code else (header[i].toInt() and 0xFF)
                computed += b
            }
            assertEquals("Tar header checksum mismatch", computed, storedChecksum)

            val size = readString(header, 124, 12).trim().let { if (it.isEmpty()) 0L else it.toLong(8) }.toInt()
            val typeFlag = header[156].toInt().toChar()
            val data = rawTar.copyOfRange(offset, offset + size)
            val paddedSize = ((size + 511) / 512) * 512
            offset += paddedSize

            if (typeFlag == 'L') {
                pendingLongName = String(data, StandardCharsets.UTF_8).trimEnd('\u0000')
            } else {
                val name = pendingLongName ?: readString(header, 0, 100)
                pendingLongName = null
                result[name] = data
            }
        }
        return result
    }

    private fun readString(buf: ByteArray, offset: Int, len: Int): String {
        var end = offset
        val limit = offset + len
        while (end < limit && buf[end].toInt() != 0) end++
        return String(buf, offset, end - offset, StandardCharsets.UTF_8)
    }
}
