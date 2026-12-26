package app.kiddos.pocketscan.ui.common

import android.content.Context
import android.view.LayoutInflater
import android.view.View
import android.widget.ArrayAdapter
import android.widget.SeekBar
import app.kiddos.pocketscan.R
import app.kiddos.pocketscan.databinding.BottomSheetExportMeshBinding
import app.kiddos.pocketscan.engine.MeshExportMode
import app.kiddos.pocketscan.engine.MeshExportOptions
import app.kiddos.pocketscan.engine.MeshExtractionMethod
import app.kiddos.pocketscan.engine.PoissonQualityPreset
import com.google.android.material.bottomsheet.BottomSheetDialog
import kotlin.math.roundToInt

/**
 * Reusable modal bottom sheet allowing the user to pick between:
 *  - Standard TSDF
 *  - Plane Cut + Flat Base Cap + Small-Hole Filling
 *  - Screened Poisson Surface Reconstruction
 */
object ExportMeshOptionsSheet {

    fun show(
        context: Context,
        initialOptions: MeshExportOptions,
        title: String = "Export 3D Mesh",
        confirmLabel: String = "Reconstruct & Export",
        showExtractionMethod: Boolean = true,
        onConfirm: (MeshExportOptions) -> Unit
    ) {
        val dialog = BottomSheetDialog(context)
        val sheet = BottomSheetExportMeshBinding.inflate(LayoutInflater.from(context))
        dialog.setContentView(sheet.root)

        sheet.tvExportSheetTitle.text = title
        sheet.btnConfirmExport.text = confirmLabel

        val depthLabels = PoissonQualityPreset.entries.map { it.displayName }
        val depthAdapter = ArrayAdapter(
            context,
            android.R.layout.simple_spinner_item,
            depthLabels
        ).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        sheet.spinnerPoissonDepth.adapter = depthAdapter
        sheet.spinnerPoissonDepth.setSelection(initialOptions.poissonQuality.ordinal)

        val extractorLabels = MeshExtractionMethod.entries.map { it.displayName }
        val extractorAdapter = ArrayAdapter(
            context,
            android.R.layout.simple_spinner_item,
            extractorLabels
        ).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        sheet.spinnerExtractionMethod.adapter = extractorAdapter
        sheet.spinnerExtractionMethod.setSelection(initialOptions.extractionMethod.ordinal)
        sheet.layoutExtractorSection.visibility = if (showExtractionMethod) View.VISIBLE else View.GONE

        when (initialOptions.mode) {
            MeshExportMode.STANDARD_TSDF -> sheet.rgExportMode.check(R.id.rbModeStandard)
            MeshExportMode.PLANE_CUT_CAP_FILL -> sheet.rgExportMode.check(R.id.rbModePlaneCut)
            MeshExportMode.SCREENED_POISSON -> sheet.rgExportMode.check(R.id.rbModePoisson)
            MeshExportMode.TABLETOP_SOLID -> sheet.rgExportMode.check(R.id.rbModeTabletopSolid)
            MeshExportMode.SOLIDIFIED_SHELL -> sheet.rgExportMode.check(R.id.rbModeSolidifiedShell)
            MeshExportMode.CUTAWAY_SOLID -> sheet.rgExportMode.check(R.id.rbModeCutawaySolid)
        }

        val initialCutPct = (initialOptions.planeCutHeightRatio * 100f).roundToInt().coerceIn(0, 40)
        sheet.seekCutHeight.progress = initialCutPct
        sheet.tvCutHeightValue.text = "${initialCutPct}%"

        sheet.switchForceWatertight.isChecked = initialOptions.forceWatertight
        val initialHoleProgress = (initialOptions.maxHoleBoundaryEdges - 50).coerceIn(0, 950)
        sheet.seekMaxHoleEdges.progress = initialHoleProgress
        sheet.tvMaxHoleEdgesValue.text = "${50 + initialHoleProgress} edges"
        sheet.seekMaxHoleEdges.isEnabled = !initialOptions.forceWatertight

        sheet.switchPoissonFlatBase.isChecked = initialOptions.poissonFlatBaseCut
        sheet.switchAutoRemoveTabletop.isChecked = initialOptions.autoRemoveTabletop

        val initialShellThick = initialOptions.shellThicknessMm.roundToInt().coerceIn(4, 30)
        sheet.seekShellThickness.progress = initialShellThick - 4
        sheet.tvShellThicknessValue.text = "$initialShellThick mm"

        val initialShellClose = initialOptions.shellClosingRadiusMm.roundToInt().coerceIn(0, 20)
        sheet.seekShellClosing.progress = initialShellClose
        sheet.tvShellClosingValue.text = "$initialShellClose mm"

        val initialCutPad = initialOptions.cutawayPaddingMm.roundToInt().coerceIn(0, 80)
        sheet.seekCutawayPadding.progress = initialCutPad
        sheet.tvCutawayPaddingValue.text = "$initialCutPad mm"
        sheet.switchCutawaySealPinholes.isChecked = initialOptions.cutawaySealPinholes

        fun selectedMode(): MeshExportMode = when (sheet.rgExportMode.checkedRadioButtonId) {
            R.id.rbModePlaneCut -> MeshExportMode.PLANE_CUT_CAP_FILL
            R.id.rbModePoisson -> MeshExportMode.SCREENED_POISSON
            R.id.rbModeTabletopSolid -> MeshExportMode.TABLETOP_SOLID
            R.id.rbModeSolidifiedShell -> MeshExportMode.SOLIDIFIED_SHELL
            R.id.rbModeCutawaySolid -> MeshExportMode.CUTAWAY_SOLID
            else -> MeshExportMode.STANDARD_TSDF
        }

        fun syncVisibility() {
            val mode = selectedMode()
            val showPlaneCut = (mode == MeshExportMode.PLANE_CUT_CAP_FILL)
            val showPoisson = (mode == MeshExportMode.SCREENED_POISSON)
            val showTabletop = (mode == MeshExportMode.TABLETOP_SOLID)
            val showShell = (mode == MeshExportMode.SOLIDIFIED_SHELL)
            val showCutaway = (mode == MeshExportMode.CUTAWAY_SOLID)
            val showCutHeight = showPlaneCut || showTabletop || (showPoisson && sheet.switchPoissonFlatBase.isChecked)

            sheet.layoutPlaneCutOptions.visibility = if (showPlaneCut) View.VISIBLE else View.GONE
            sheet.layoutPoissonOptions.visibility = if (showPoisson || showTabletop) View.VISIBLE else View.GONE
            sheet.layoutSolidifiedShellOptions.visibility = if (showShell) View.VISIBLE else View.GONE
            sheet.layoutCutawaySolidOptions.visibility = if (showCutaway) View.VISIBLE else View.GONE
            sheet.switchPoissonFlatBase.visibility = if (showPoisson) View.VISIBLE else View.GONE
            sheet.switchAutoRemoveTabletop.visibility = if (showTabletop) View.VISIBLE else View.GONE
            sheet.tvCutHeightLabel.text = if (showTabletop) "Base Trim Height" else "Base Cut Height"
            sheet.layoutCutHeightSection.visibility = if (showCutHeight) View.VISIBLE else View.GONE
        }

        syncVisibility()

        sheet.rgExportMode.setOnCheckedChangeListener { _, _ -> syncVisibility() }
        sheet.switchPoissonFlatBase.setOnCheckedChangeListener { _, _ -> syncVisibility() }
        sheet.switchForceWatertight.setOnCheckedChangeListener { _, isChecked ->
            sheet.seekMaxHoleEdges.isEnabled = !isChecked
        }

        sheet.seekCutHeight.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                sheet.tvCutHeightValue.text = "${progress}%"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        sheet.seekMaxHoleEdges.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                sheet.tvMaxHoleEdgesValue.text = "${50 + progress} edges"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        sheet.seekShellThickness.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                sheet.tvShellThicknessValue.text = "${4 + progress} mm"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        sheet.seekShellClosing.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                sheet.tvShellClosingValue.text = "$progress mm"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        sheet.seekCutawayPadding.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) {
                sheet.tvCutawayPaddingValue.text = "$progress mm"
            }
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })

        sheet.btnCancelExport.setOnClickListener { dialog.dismiss() }

        sheet.btnConfirmExport.setOnClickListener {
            val opts = MeshExportOptions(
                mode = selectedMode(),
                planeCutHeightRatio = sheet.seekCutHeight.progress / 100f,
                maxHoleBoundaryEdges = 50 + sheet.seekMaxHoleEdges.progress,
                forceWatertight = sheet.switchForceWatertight.isChecked,
                poissonQuality = PoissonQualityPreset.fromOrdinal(sheet.spinnerPoissonDepth.selectedItemPosition),
                poissonFlatBaseCut = sheet.switchPoissonFlatBase.isChecked,
                extractionMethod = if (showExtractionMethod) {
                    MeshExtractionMethod.fromOrdinal(sheet.spinnerExtractionMethod.selectedItemPosition)
                } else {
                    initialOptions.extractionMethod
                },
                autoRemoveTabletop = sheet.switchAutoRemoveTabletop.isChecked,
                shellThicknessMm = (4 + sheet.seekShellThickness.progress).toFloat(),
                shellClosingRadiusMm = sheet.seekShellClosing.progress.toFloat(),
                cutawayPaddingMm = sheet.seekCutawayPadding.progress.toFloat(),
                cutawaySealPinholes = sheet.switchCutawaySealPinholes.isChecked
            )
            dialog.dismiss()
            onConfirm(opts)
        }

        dialog.show()
    }
}
