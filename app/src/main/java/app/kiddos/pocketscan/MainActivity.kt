package app.kiddos.pocketscan

import android.Manifest
import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.IBinder
import android.view.WindowManager
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import androidx.fragment.app.commit
import app.kiddos.pocketscan.databinding.ActivityMainBinding
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExportSummary
import app.kiddos.pocketscan.engine.MeshSmoothingMode
import app.kiddos.pocketscan.service.ReconstructionJobState
import app.kiddos.pocketscan.service.ReconstructionService
import app.kiddos.pocketscan.ui.scanner.ArScanFragment
import app.kiddos.pocketscan.ui.settings.SettingsFragment
import app.kiddos.pocketscan.ui.viewer.ModelViewerFragment
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

/**
 * Phase 5.3.4: Main Navigation Host Activity.
 *
 * Hosts [ArScanFragment] on launch, binds to [ReconstructionService], and transitions
 * to [ModelViewerFragment] upon successful 3D mesh reconstruction and `.glb` / `.obj` export.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding

    private val _reconstructionServiceFlow = MutableStateFlow<ReconstructionService?>(null)
    val reconstructionServiceFlow: StateFlow<ReconstructionService?> =
        _reconstructionServiceFlow.asStateFlow()

    private var isServiceBound = false
    private var isActivityStarted = false
    private var pendingOpenCompletedScan = false

    private val notificationPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { /* Optional permission for background progress/completion notifications. */ }

    private val serviceConnection = object : ServiceConnection {
        override fun onServiceConnected(name: ComponentName?, service: IBinder?) {
            val localService = (service as? ReconstructionService.LocalBinder)?.getService()
            _reconstructionServiceFlow.value = localService
            localService?.setAppInForeground(isActivityStarted)
            if (pendingOpenCompletedScan && localService != null) {
                pendingOpenCompletedScan = false
                openCompletedScanIfAvailable(localService)
            }
        }

        override fun onServiceDisconnected(name: ComponentName?) {
            _reconstructionServiceFlow.value = null
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        val serviceIntent = Intent(this, ReconstructionService::class.java)
        isServiceBound = bindService(serviceIntent, serviceConnection, Context.BIND_AUTO_CREATE)

        pendingOpenCompletedScan = intent?.getBooleanExtra(
            ReconstructionService.EXTRA_OPEN_COMPLETED_SCAN,
            false
        ) == true

        if (savedInstanceState == null) {
            supportFragmentManager.commit {
                setReorderingAllowed(true)
                replace(R.id.fragmentContainer, ArScanFragment(), TAG_SCANNER)
            }
        }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        if (intent.getBooleanExtra(ReconstructionService.EXTRA_OPEN_COMPLETED_SCAN, false)) {
            val service = _reconstructionServiceFlow.value
            if (service != null) {
                openCompletedScanIfAvailable(service)
            } else {
                pendingOpenCompletedScan = true
            }
        }
    }

    override fun onStart() {
        super.onStart()
        isActivityStarted = true
        _reconstructionServiceFlow.value?.setAppInForeground(true)
    }

    override fun onStop() {
        isActivityStarted = false
        _reconstructionServiceFlow.value?.setAppInForeground(false)
        super.onStop()
    }

    override fun onDestroy() {
        if (isServiceBound) {
            unbindService(serviceConnection)
            isServiceBound = false
        }
        _reconstructionServiceFlow.value = null
        super.onDestroy()
    }

    fun requestNotificationPermissionIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            val granted = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.POST_NOTIFICATIONS
            ) == PackageManager.PERMISSION_GRANTED
            if (!granted) {
                notificationPermissionLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }
    }

    private fun openCompletedScanIfAvailable(service: ReconstructionService) {
        val job = service.jobState.value
        if (job is ReconstructionJobState.Completed && !job.isReprocess && !job.consumed) {
            service.markJobResultConsumed(job.jobId)
            navigateToModelViewer(
                scanId = job.scanId,
                summary = job.summary,
                rawMeshPath = job.rawMeshPath,
                exportOptions = job.exportOptions,
                smoothingMode = job.smoothingMode
            )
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
