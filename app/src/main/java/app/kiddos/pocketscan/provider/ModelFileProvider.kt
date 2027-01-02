package app.kiddos.pocketscan.provider

import android.net.Uri
import androidx.core.content.FileProvider
import java.util.Locale

/**
 * Custom [FileProvider] that returns explicit 3D model MIME types for `.glb` and `.obj`
 * URIs so Android share receivers preserve the exact file name and extension instead of
 * falling back to `application/octet-stream` / `.bin`.
 */
class ModelFileProvider : FileProvider() {

    override fun getType(uri: Uri): String? {
        val fileName = uri.getQueryParameter("displayName") ?: uri.lastPathSegment
        return mimeTypeForFileName(fileName) ?: super.getType(uri)
    }

    companion object {
        internal fun mimeTypeForFileName(fileName: String?): String? {
            if (fileName.isNullOrBlank()) return null
            val lower = fileName.lowercase(Locale.ROOT)
            return when {
                lower.endsWith(".glb") -> "model/gltf-binary"
                lower.endsWith(".obj") -> "model/obj"
                lower.endsWith(".tar.gz") || lower.endsWith(".tgz") -> "application/gzip"
                lower.endsWith(".tar") -> "application/x-tar"
                else -> null
            }
        }
    }
}
