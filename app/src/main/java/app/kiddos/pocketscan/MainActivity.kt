package app.kiddos.pocketscan

import android.os.Bundle
import android.view.WindowManager
import androidx.appcompat.app.AppCompatActivity
import androidx.fragment.app.commit
import app.kiddos.pocketscan.databinding.ActivityMainBinding
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.ui.scanner.ArScanFragment
import app.kiddos.pocketscan.ui.settings.SettingsFragment
import app.kiddos.pocketscan.ui.viewer.ModelViewerFragment

/**
 * Phase 5.3.4: Main Navigation Host Activity.
 *
 * Hosts [ArScanFragment] on launch and transitions to [ModelViewerFragment]
 * upon successful 3D mesh reconstruction and `.glb` / `.obj` export.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        if (savedInstanceState == null) {
            supportFragmentManager.commit {
                setReorderingAllowed(true)
                replace(R.id.fragmentContainer, ArScanFragment(), TAG_SCANNER)
            }
        }
    }

    fun navigateToModelViewer(
        scanId: String,
        summary: MeshExportSummary,
        rawMeshPath: String = "",
        exportOptions: MeshExportOptions = MeshExportOptions(),
        smoothingMode: MeshSmoothingMode = MeshSmoothingMode.BI_LAPLACIAN
    ) {
        val viewerFragment = ModelViewerFragment.newInstance(
            scanId = scanId,
            vertexCount = summary.vertexCount,
            triangleCount = summary.triangleCount,
            glbPath = summary.glbPath,
            objPath = summary.objPath,
            rawMeshPath = rawMeshPath,
            exportOptions = exportOptions,
            smoothingMode = smoothingMode,
            isWatertight = summary.isWatertight,
            boundaryEdgeCount = summary.boundaryEdgeCount
        )
        supportFragmentManager.commit {
            setReorderingAllowed(true)
            replace(R.id.fragmentContainer, viewerFragment, TAG_VIEWER)
            addToBackStack(TAG_VIEWER)
        }
    }

    fun navigateToSettings(hasActiveKeyframes: Boolean) {
        val scanner = supportFragmentManager.findFragmentByTag(TAG_SCANNER)
        val settingsFragment = SettingsFragment.newInstance(hasActiveKeyframes)
        supportFragmentManager.commit {
            setReorderingAllowed(true)
            if (scanner != null) {
                hide(scanner)
            }
            add(R.id.fragmentContainer, settingsFragment, TAG_SETTINGS)
            addToBackStack(TAG_SETTINGS)
        }
    }

    fun navigateBackToScanner() {
        if (supportFragmentManager.backStackEntryCount > 0) {
            supportFragmentManager.popBackStack()
        } else {
            supportFragmentManager.commit {
                setReorderingAllowed(true)
                replace(R.id.fragmentContainer, ArScanFragment(), TAG_SCANNER)
            }
        }
    }

    external fun stringFromJNI(): String

    companion object {
        private const val TAG_SCANNER = "ArScanFragment"
        private const val TAG_SETTINGS = "SettingsFragment"
        private const val TAG_VIEWER = "ModelViewerFragment"

        init {
            System.loadLibrary("pocketscan")
        }
    }
}
