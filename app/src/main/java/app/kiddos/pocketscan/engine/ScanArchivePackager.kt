package app.kiddos.pocketscan.engine

import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.OutputStream
import java.nio.charset.StandardCharsets
import java.util.concurrent.TimeUnit
import java.util.zip.GZIPOutputStream

/**
 * Pure Kotlin POSIX ustar `.tar.gz` packager and scan log/metadata helper (zero extra dependencies).
 */
object ScanArchivePackager {

    data class BundleResult(
        val success: Boolean,
        val entryCount: Int = 0,
        val archiveBytes: Long = 0L,
        val errorMessage: String = ""
    )

    private const val TAR_BLOCK_SIZE = 512
    private const val MAX_USTAR_NAME_BYTES = 100
    private val ZERO_BLOCK = ByteArray(TAR_BLOCK_SIZE)

    /**
     * Packages `model.glb`, `model.obj`, `logs/`, and `keyframes/` (each if present)
     * from [scanDir] into a gzip-compressed POSIX ustar archive at [outputTarGz].
     */
    fun createScanBundle(scanDir: File, outputTarGz: File): BundleResult {
        if (!scanDir.exists() || !scanDir.isDirectory) {
            return BundleResult(
                success = false,
                errorMessage = "Scan directory not found: ${scanDir.absolutePath}"
            )
        }

        return runCatching {
            outputTarGz.parentFile?.mkdirs()
            val filesToPack = mutableListOf<Pair<String, File>>()

            listOf("model.glb", "model.obj").forEach { fileName ->
                val f = File(scanDir, fileName)
                if (f.exists() && f.isFile) {
                    filesToPack.add(fileName to f)
                }
            }

            listOf("logs", "keyframes").forEach { dirName ->
                val dir = File(scanDir, dirName)
                if (dir.exists() && dir.isDirectory) {
                    dir.walkTopDown()
                        .filter { it.isFile }
                        .sortedBy { it.relativeTo(scanDir).invariantSeparatorsPath }
                        .forEach { f ->
                            val relPath = f.relativeTo(scanDir).invariantSeparatorsPath
                            filesToPack.add(relPath to f)
                        }
                }
            }

            if (filesToPack.isEmpty()) {
                return BundleResult(
                    success = false,
                    errorMessage = "No reconstruction artifacts found to bundle"
                )
            }

            val copyBuffer = ByteArray(64 * 1024)
            FileOutputStream(outputTarGz).use { fos ->
                BufferedOutputStream(fos, 64 * 1024).use { bos ->
                    GZIPOutputStream(bos, 64 * 1024).use { gzip ->
                        for ((entryName, file) in filesToPack) {
                            writeTarFileEntry(gzip, entryName, file, copyBuffer)
                        }
                        // Two 512-byte zero blocks terminate a POSIX tar archive.
                        gzip.write(ZERO_BLOCK)
                        gzip.write(ZERO_BLOCK)
                    }
                }
            }

            BundleResult(
                success = true,
                entryCount = filesToPack.size,
                archiveBytes = outputTarGz.length()
            )
        }.getOrElse { err ->
            runCatching { if (outputTarGz.exists()) outputTarGz.delete() }
            BundleResult(
                success = false,
                errorMessage = err.message ?: "Failed to create .tar.gz archive"
            )
        }
    }

    /**
     * Captures a snapshot of Android `logcat` filtered to the given process ID.
     */
    fun captureLogcatSnapshot(
        outFile: File,
        pid: Int = android.os.Process.myPid(),
        timeoutSeconds: Long = 5L
    ): Boolean {
        return runCatching {
            outFile.parentFile?.mkdirs()
            val process = ProcessBuilder(
                "logcat", "-d", "--pid=$pid", "-v", "threadtime"
            )
                .redirectErrorStream(true)
                .start()

            FileOutputStream(outFile).use { fos ->
                process.inputStream.use { input ->
                    input.copyTo(fos, bufferSize = 32 * 1024)
                }
            }
            if (!process.waitFor(timeoutSeconds, TimeUnit.SECONDS)) {
                process.destroyForcibly()
            }
            outFile.exists()
        }.getOrDefault(false)
    }

    /**
     * Serializes the active [ScanConfig] and [MeshExportOptions] to JSON.
     */
    fun writeScanConfigJson(
        outFile: File,
        config: ScanConfig,
        exportOptions: MeshExportOptions
    ): Boolean {
        return runCatching {
            outFile.parentFile?.mkdirs()
            val root = JSONObject().apply {
                put("activeProfile", config.activeProfile.name)
                put("qualityPreset", config.qualityPreset.name)
                put("voxelSizeMeters", config.voxelSizeMeters.toDouble())
                put("sdfTruncMeters", config.sdfTruncMeters.toDouble())
                put("depthModel", config.depthModel.name)
                put("modelAssetPath", config.modelAssetPath)
                put("minDepthMeters", config.minDepthMeters.toDouble())
                put("maxDepthMeters", config.maxDepthMeters.toDouble())
                put("maxCachedKeyframesForReintegration", config.maxCachedKeyframesForReintegration)
                put("maxSpatialRefBankSize", config.maxSpatialRefBankSize)
                put("depthRefinementMode", config.depthRefinementMode.name)
                put("meshSmoothingMode", config.meshSmoothingMode.name)
                put("recordAllKeyframes", config.recordAllKeyframes)
                put("showMeshPreview", config.showMeshPreview)
                put("showDepthPip", config.showDepthPip)
                put("exportOptions", JSONObject().apply {
                    put("mode", exportOptions.mode.name)
                    put("extractionMethod", exportOptions.extractionMethod.name)
                    put("poissonQuality", exportOptions.poissonQuality.name)
                    put("poissonDepth", exportOptions.poissonQuality.depth)
                    put("poissonFlatBaseCut", exportOptions.poissonFlatBaseCut)
                    put("autoRemoveTabletop", exportOptions.autoRemoveTabletop)
                    put("forceWatertight", exportOptions.forceWatertight)
                    put("maxHoleBoundaryEdges", exportOptions.maxHoleBoundaryEdges)
                    put("planeCutHeightRatio", exportOptions.planeCutHeightRatio.toDouble())
                    put("shellThicknessMm", exportOptions.shellThicknessMm.toDouble())
                    put("shellClosingRadiusMm", exportOptions.shellClosingRadiusMm.toDouble())
                    put("cutawayPaddingMm", exportOptions.cutawayPaddingMm.toDouble())
                    put("cutawaySealPinholes", exportOptions.cutawaySealPinholes)
                })
                put("baSettings", JSONObject().apply {
                    val ba = config.baSettings
                    put("enabled", ba.enabled)
                    put("enableGlobalBa", ba.enableGlobalBa)
                    put("lockDepthShift", ba.lockDepthShift)
                    put("useCovisibilityLocalBa", ba.useCovisibilityLocalBa)
                    put("maxScaleDeviation", ba.maxScaleDeviation.toDouble())
                    put("surfaceWeightScale", ba.surfaceWeightScale.toDouble())
                    put("vioPriorScale", ba.vioPriorScale.toDouble())
                    put("slidingWindowInterval", ba.slidingWindowInterval)
                    put("slidingWindowSize", ba.slidingWindowSize)
                    put("globalIterations", ba.globalIterations)
                })
                put("sequentialIcpSettings", JSONObject().apply {
                    val icp = config.sequentialIcpSettings
                    put("enabled", icp.enabled)
                    put("usePlaneToPlaneGicp", icp.usePlaneToPlaneGicp)
                    put("enableRelativeDepthScale", icp.enableRelativeDepthScale)
                    put("useCeresSolver", icp.useCeresSolver)
                    put("ceresUseCauchyLoss", icp.ceresUseCauchyLoss)
                    put("enableSiftRansac", icp.enableSiftRansac)
                    put("enableLoopSiftRansac", icp.enableLoopSiftRansac)
                    put("useAcRansac", icp.useAcRansac)
                    put("siftReprojWeight", icp.siftReprojWeight.toDouble())
                    put("maxCorrespondenceDistM", icp.maxCorrespondenceDistM.toDouble())
                    put("maxRmseM", icp.maxRmseM.toDouble())
                    put("edgeWeight", icp.edgeWeight.toDouble())
                    put("enableLoopIcp", icp.enableLoopIcp)
                })
                put("exportMultiViewRefinement", JSONObject().apply {
                    val mv = config.exportMultiViewRefinement
                    put("enabled", mv.enabled)
                    put("maxNeighbors", mv.maxNeighbors)
                    put("minBaselineM", mv.minBaselineM.toDouble())
                    put("maxNeighborDistM", mv.maxNeighborDistM.toDouble())
                    put("fsvRelTol", mv.fsvRelTol.toDouble())
                    put("consistRelTol", mv.consistRelTol.toDouble())
                    put("enableConsensusFusion", mv.enableConsensusFusion)
                })
            }
            outFile.writeText(root.toString(2), StandardCharsets.UTF_8)
            true
        }.getOrDefault(false)
    }

    /**
     * Serializes export completion metrics to JSON.
     */
    fun writeExportSummaryJson(
        outFile: File,
        scanId: String,
        summary: MeshExportSummary,
        elapsedMs: Double,
        keyframeCountHint: Int,
        recordedKeyframeCount: Int
    ): Boolean {
        return runCatching {
            outFile.parentFile?.mkdirs()
            val root = JSONObject().apply {
                put("scanId", scanId)
                put("success", summary.success)
                put("vertexCount", summary.vertexCount)
                put("triangleCount", summary.triangleCount)
                put("isWatertight", summary.isWatertight)
                put("boundaryEdgeCount", summary.boundaryEdgeCount)
                put("errorMessage", summary.errorMessage)
                put("elapsedMs", elapsedMs)
                put("keyframeCountHint", keyframeCountHint)
                put("recordedKeyframeCount", recordedKeyframeCount)
                put("exportedAtEpochMs", System.currentTimeMillis())
            }
            outFile.writeText(root.toString(2), StandardCharsets.UTF_8)
            true
        }.getOrDefault(false)
    }

    /**
     * Deletes older `scan_*` subdirectories inside [scansRoot] except those listed in [keepDirNames].
     */
    fun pruneOldScanDirectories(scansRoot: File, keepDirNames: Set<String>) {
        if (!scansRoot.exists() || !scansRoot.isDirectory) return
        val children = scansRoot.listFiles() ?: return
        for (child in children) {
            if (child.isDirectory && child.name.startsWith("scan_") && child.name !in keepDirNames) {
                runCatching { child.deleteRecursively() }
            }
        }
    }

    private fun writeTarFileEntry(
        out: OutputStream,
        entryName: String,
        file: File,
        copyBuffer: ByteArray
    ) {
        val nameBytes = entryName.toByteArray(StandardCharsets.UTF_8)
        val mtimeSec = (file.lastModified() / 1000L).coerceAtLeast(0L)
        val fileSize = file.length().coerceAtLeast(0L)

        // Emit GNU LongLink header if path exceeds 100 UTF-8 bytes.
        if (nameBytes.size > MAX_USTAR_NAME_BYTES) {
            val longNameBytes = nameBytes + byteArrayOf(0)
            val longHeader = buildTarHeader(
                name = "././@LongLink",
                size = longNameBytes.size.toLong(),
                mtimeSec = mtimeSec,
                typeFlag = 'L'.code.toByte(),
                mode = "0000000"
            )
            out.write(longHeader)
            out.write(longNameBytes)
            writePadding(out, longNameBytes.size.toLong())
        }

        val headerName = if (nameBytes.size > MAX_USTAR_NAME_BYTES) {
            entryName.take(MAX_USTAR_NAME_BYTES)
        } else {
            entryName
        }

        val header = buildTarHeader(
            name = headerName,
            size = fileSize,
            mtimeSec = mtimeSec,
            typeFlag = '0'.code.toByte(),
            mode = "0000644"
        )
        out.write(header)

        var bytesWritten = 0L
        FileInputStream(file).use { fis ->
            while (bytesWritten < fileSize) {
                val maxToRead = minOf(copyBuffer.size.toLong(), fileSize - bytesWritten).toInt()
                val read = fis.read(copyBuffer, 0, maxToRead)
                if (read <= 0) break
                out.write(copyBuffer, 0, read)
                bytesWritten += read
            }
        }
        // Zero-pad if file shrank while reading so tar stream remains aligned.
        while (bytesWritten < fileSize) {
            val chunk = minOf(ZERO_BLOCK.size.toLong(), fileSize - bytesWritten).toInt()
            out.write(ZERO_BLOCK, 0, chunk)
            bytesWritten += chunk
        }
        writePadding(out, fileSize)
    }

    private fun buildTarHeader(
        name: String,
        size: Long,
        mtimeSec: Long,
        typeFlag: Byte,
        mode: String
    ): ByteArray {
        val header = ByteArray(TAR_BLOCK_SIZE)
        writeAscii(header, 0, 100, name)
        writeAscii(header, 100, 8, mode)
        writeAscii(header, 108, 8, "0000000")
        writeAscii(header, 116, 8, "0000000")
        writeOctal(header, 124, 12, size)
        writeOctal(header, 136, 12, mtimeSec)
        // Checksum field is filled with spaces during checksum computation.
        for (i in 148 until 156) {
            header[i] = ' '.code.toByte()
        }
        header[156] = typeFlag
        writeAscii(header, 257, 6, "ustar\u0000")
        writeAscii(header, 263, 2, "00")

        var checksum = 0L
        for (b in header) {
            checksum += (b.toInt() and 0xFF)
        }
        val chksumStr = String.format(java.util.Locale.US, "%06o\u0000 ", checksum)
        writeAscii(header, 148, 8, chksumStr)
        return header
    }

    private fun writeAscii(buffer: ByteArray, offset: Int, length: Int, text: String) {
        val bytes = text.toByteArray(StandardCharsets.UTF_8)
        val count = minOf(bytes.size, length)
        System.arraycopy(bytes, 0, buffer, offset, count)
    }

    private fun writeOctal(buffer: ByteArray, offset: Int, length: Int, value: Long) {
        val oct = java.lang.Long.toOctalString(value.coerceAtLeast(0L))
        val padded = oct.padStart(length - 1, '0').takeLast(length - 1)
        writeAscii(buffer, offset, length - 1, padded)
        buffer[offset + length - 1] = 0
    }

    private fun writePadding(out: OutputStream, byteCount: Long) {
        val rem = (byteCount % TAR_BLOCK_SIZE).toInt()
        if (rem != 0) {
            out.write(ZERO_BLOCK, 0, TAR_BLOCK_SIZE - rem)
        }
    }
}
