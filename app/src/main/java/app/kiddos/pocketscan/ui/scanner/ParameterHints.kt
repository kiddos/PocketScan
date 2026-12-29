package app.kiddos.pocketscan.ui.scanner

import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.ColorDrawable
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.StyleSpan
import android.widget.TextView
import androidx.appcompat.app.AlertDialog
import com.google.android.material.dialog.MaterialAlertDialogBuilder

/**
 * Structured help metadata for a single UI-controllable parameter.
 */
data class ParameterHint(
    val title: String,
    val defaultAndRange: String,
    val significance: String,
    val howToChange: String
)

/**
 * Central catalog of hint descriptions for all Scanner and BA/Sequential ICP UI parameters,
 * plus a dark-themed Material AlertDialog helper.
 */
object ParameterHints {

    // --- Scanner Screen (5 parameters) ---

    val voxelQualityPreset = ParameterHint(
        title = "Voxel Quality Preset",
        defaultAndRange = "Default: Balanced (6.0 mm) • Options: High Detail (4.0 mm), Balanced (6.0 mm), Fast (10.0 mm)",
        significance = "Sets the Open3D ScalableTSDFVolume voxel size and signed-distance truncation band. Smaller voxels preserve sharper edges and fine details at higher memory/CPU cost; larger voxels integrate faster and smooth over depth noise.",
        howToChange = "Tap the left dropdown in the bottom panel and pick a preset. Use High Detail for small, close-range objects; Balanced for general scenes; Fast for large rooms or slower devices. Changing it reconfigures the native engine."
    )

    val depthModel = ParameterHint(
        title = "Depth Estimation Model",
        defaultAndRange = "Default: Depth Anything V2 Small (518px) • 6 backends available",
        significance = "Selects the monocular neural depth model (or ARCore hardware depth) run on every keyframe. Full-resolution neural models (DA2 518px, Distill-Any-Depth 518px, MoGe-2 448px, Depth Pro 2 Small 512px, DA3-Small 504px) provide high geometric detail; ARCore Native Depth runs at ~0 ms CPU cost on supported devices.",
        howToChange = "Tap the right dropdown in the bottom panel and select a model. Use Depth Anything V2 (518px) as the default, Distill-Any-Depth (518px) for sharp edges, MoGe-2 ViT-S (448px) for metric geometry, Depth Pro 2 Small (512px) for fast DINOv3 depth, Depth Anything 3 Small (504px) for direct-depth close-range scans, or ARCore Native Depth when hardware depth is supported."
    )

    val maxIntegrationDepth = ParameterHint(
        title = "Max Integration Depth",
        defaultAndRange = "Default: 3.5 m • Range: 1.0 m – 4.5 m (0.1 m step)",
        significance = "Sets the far depth clipping distance for metric depth alignment, TSDF fusion, and the Depth PiP heatmap. Pixels beyond this range are ignored.",
        howToChange = "Drag the 1.0m–4.5m slider in the bottom panel. Lower it (1.0–2.0 m) when scanning tabletop objects to exclude noisy background walls; raise it (3.5–4.5 m) for large objects or room walkarounds."
    )

    val showMeshPreview = ParameterHint(
        title = "3D Preview",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Controls live decimated 3D mesh extraction and its OpenGL overlay on top of the camera feed during scanning.",
        howToChange = "Check or uncheck '3D Preview'. Turn it off if you want to reduce background CPU work while scanning."
    )

    val showDepthPip = ParameterHint(
        title = "Depth PiP",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Displays a Picture-in-Picture Turbo-colored metric depth heatmap in the corner so you can inspect depth range, scale, and silhouette masking live.",
        howToChange = "Check or uncheck 'Depth PiP' to show or hide the live depth heatmap overlay."
    )

    // --- Bundle Adjustment (g2o) (9 parameters) ---

    val baEnabled = ParameterHint(
        title = "Enable g2o Bundle Adjustment",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Master switch for g2o pose-graph and joint depth-scale bundle adjustment during scanning and export. Disabling leaves raw ARCore VIO poses and per-frame depth alignment uncorrected.",
        howToChange = "Toggle the switch. Keep On for best global alignment; turn Off only for debugging raw ARCore tracking."
    )

    val enableGlobalBa = ParameterHint(
        title = "Run Global BA at Export",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Runs a full global optimization across all keyframes and loop closures when you tap 'Finish & Reconstruct'. Improves global consistency at the cost of extra export time.",
        howToChange = "Toggle the switch. Keep On for accurate closed loops and multi-angle scans; turn Off if you need faster mesh export."
    )

    val lockDepthShift = ParameterHint(
        title = "Lock Depth Shift",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Constrains Bundle Adjustment to optimize inverse-depth scale only (locking shift b). Prevents depth flattening or runaway shift drift in low-parallax scenes.",
        howToChange = "Toggle the switch. Keep On unless testing unconstrained affine depth optimization."
    )

    val maxScaleDeviation = ParameterHint(
        title = "Depth Scale Bound",
        defaultAndRange = "Default: ±25% • Range: ±0% – ±60% (1% step)",
        significance = "Maximum allowed relative deviation of each keyframe's depth scale factor during BA. Larger bounds allow stronger correction for monocular scale jitter but risk over-stretching poorly constrained frames.",
        howToChange = "Drag the slider. Increase slightly (30–40%) if surfaces appear misaligned due to scale drift; decrease (10–15%) if geometry looks warped."
    )

    val surfaceWeightScale = ParameterHint(
        title = "Surface Consistency Weight",
        defaultAndRange = "Default: 1.0x • Range: 0.1x – 3.0x (0.1x step)",
        significance = "Scales the weight of multi-view surface consistency factors in BA. Higher values pull overlapping surfaces into tighter agreement; lower values trust sparse anchors and VIO poses more.",
        howToChange = "Drag the slider. Increase (1.5x–2.0x) to tighten double walls; decrease (0.5x–0.8x) if noisy depth maps pull poses off track."
    )

    val vioPriorScale = ParameterHint(
        title = "ARCore VIO Prior Strength",
        defaultAndRange = "Default: 1.0x • Range: 0.2x – 5.0x (0.1x step)",
        significance = "Scales the relative pose prior from ARCore VIO tracking. Higher values anchor poses tightly to ARCore; lower values give BA and ICP more freedom to correct trajectory drift.",
        howToChange = "Drag the slider. Raise on featureless/repetitive scenes where ICP can slip; lower if ARCore VIO drifts noticeably on long walkarounds."
    )

    val slidingWindowInterval = ParameterHint(
        title = "Sliding-Window BA Interval",
        defaultAndRange = "Default: Every 5 KFs • Range: Off (0) – 30 KFs (1 KF step)",
        significance = "Determines how often online sliding-window BA runs during capture. Smaller intervals keep drift down continuously at higher CPU cost; 0 (Off) disables online BA.",
        howToChange = "Drag the slider. Set to 0 (Off) to defer all optimization to export, or 3–5 KFs for frequent live correction."
    )

    val slidingWindowSize = ParameterHint(
        title = "Sliding-Window Size",
        defaultAndRange = "Default: 8 KFs • Range: 4 – 20 KFs (1 KF step)",
        significance = "Number of recent keyframes jointly optimized in each online sliding-window BA pass. Larger windows enforce longer-range consistency but take longer per solve.",
        howToChange = "Drag the slider. Increase (10–14 KFs) for slower, careful scans; decrease (4–6 KFs) to keep CPU usage low."
    )

    val globalIterations = ParameterHint(
        title = "Global BA Iterations",
        defaultAndRange = "Default: 15 • Range: 5 – 30 (1 step)",
        significance = "Maximum solver iterations for global BA when exporting the final mesh. More iterations improve convergence on large scans at a small export-time cost.",
        howToChange = "Drag the slider. Increase (20–30) for large 50+ keyframe scans; decrease (5–10) for quick previews."
    )

    // --- Sequential ICP Refinement (13 parameters) ---

    val seqIcpEnabled = ParameterHint(
        title = "Enable Sequential Projective ICP",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Master switch for pairwise projective ICP refinement between consecutive covisible keyframes before adding pose-graph edges. Reduces double walls and frame-to-frame drift.",
        howToChange = "Toggle the switch. Keep On for crisp surface alignment; turn Off to rely solely on ARCore VIO + BA."
    )

    val seqIcpUseGicp = ParameterHint(
        title = "Use Plane-to-Plane GICP",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Uses plane-to-plane Generalized ICP (surface-normal covariance weighting) instead of standard point-to-plane ICP. Usually more accurate on curved and multi-planar objects.",
        howToChange = "Check or uncheck the box. Keep checked unless benchmarking standard point-to-plane ICP."
    )

    val seqIcpRelScale = ParameterHint(
        title = "Enable 7-DOF Relative Depth Scale",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Jointly estimates a relative depth-scale nuisance parameter alongside the 6-DOF SE(3) pose delta. Absorbs monocular depth scale jitter so it does not bias Z translation.",
        howToChange = "Check or uncheck the box. Strongly recommended to keep checked for monocular neural depth models."
    )

    val seqIcpSiftRansac = ParameterHint(
        title = "Enable SIFT RANSAC (Large Drift)",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Runs 3-point Kabsch RANSAC over VLFeat RootSIFT features to warm-start ICP when tracking drift is large. Adds per-frame compute cost.",
        howToChange = "Check only if ARCore experiences large pose jumps or tracking relocalization drift; otherwise leave unchecked."
    )

    val seqIcpSiftWeight = ParameterHint(
        title = "SIFT Reprojection Weight",
        defaultAndRange = "Default: 3.0x • Range: Off (0.0x) – 6.0x (0.5x step)",
        significance = "Weight of the hybrid 2D RootSIFT reprojection residual added to depth ICP. Constrains lateral and yaw DOFs where pure depth geometry is ambiguous (e.g., flat walls or tables).",
        howToChange = "Drag the slider. Set to 0 (Off) for geometry-only ICP; keep around 2.0x–4.0x on textured scenes with flat surfaces."
    )

    val seqIcpMaxDist = ParameterHint(
        title = "Max Correspondence Gate",
        defaultAndRange = "Default: 5 cm • Range: 1 cm – 15 cm (1 cm step)",
        significance = "Maximum 3D distance for matching source and target surface points during sequential ICP. Wider gates recover larger drift; tighter gates reject outlier matches.",
        howToChange = "Drag the slider. Increase (7–10 cm) if fast motion causes initial misalignment; decrease (2–4 cm) for fine-detail close-up scans."
    )

    val seqIcpMaxRmse = ParameterHint(
        title = "Max Accepted RMSE",
        defaultAndRange = "Default: 5 mm • Range: 2 mm – 30 mm (1 mm step)",
        significance = "Upper threshold on final alignment RMSE required to accept a refined sequential ICP edge. Lower values are stricter; higher values accept noisier matches.",
        howToChange = "Drag the slider. Raise (8–15 mm) if ICP edges are being rejected on noisy depth models; lower (3–5 mm) to enforce strict alignment."
    )

    val seqIcpErrorRatio = ParameterHint(
        title = "Max Same-Gate Error Ratio",
        defaultAndRange = "Default: 0.70x • Range: 0.50x – 1.00x (0.01x step)",
        significance = "Requires the refined RMSE to improve over the initial RMSE by at least this ratio under the same correspondence gate before accepting the edge.",
        howToChange = "Drag the slider. Lower values (0.55–0.70x) only accept strong improvements; higher values (0.85–0.95x) accept smaller refinements."
    )

    val seqIcpMinInliers = ParameterHint(
        title = "Min Inliers",
        defaultAndRange = "Default: 100 • Range: 40 – 220 (10 step)",
        significance = "Minimum number of inlier surface correspondences required to accept a sequential ICP refinement. Prevents noisy updates on low-overlap frames.",
        howToChange = "Drag the slider. Lower (50–80) for small objects filling little of the frame; raise (120–180) for dense, full-frame scenes."
    )

    val seqIcpMinDofs = ParameterHint(
        title = "Min Well-Constrained DOFs",
        defaultAndRange = "Default: 3 / 6 • Range: 1 / 6 – 6 / 6 (1 step)",
        significance = "Minimum number of non-degenerate Hessian eigen-directions (degrees of freedom) required to accept an ICP edge. Guards against slipping on single flat planes.",
        howToChange = "Drag the slider. Keep at 3/6 or higher for general 3D objects; raise to 4/6 or 5/6 if flat walls cause sliding."
    )

    val seqIcpMaxDeltaT = ParameterHint(
        title = "Max Translation Delta",
        defaultAndRange = "Default: 20 mm • Range: 5 mm – 50 mm (1 mm step)",
        significance = "Maximum allowed translation correction relative to the VIO prior for a single sequential ICP edge. Rejects outlier jumps.",
        howToChange = "Drag the slider. Increase (30–50 mm) if VIO drifts noticeably between keyframes; decrease (10–15 mm) to cap corrections tightly."
    )

    val seqIcpMaxDeltaR = ParameterHint(
        title = "Max Rotation Delta",
        defaultAndRange = "Default: 2.5° • Range: 1.0° – 10.0° (0.5° step)",
        significance = "Maximum allowed rotation correction relative to the VIO prior for a single sequential ICP edge. Guards against erroneous rotational snaps.",
        howToChange = "Drag the slider. Increase (4.0–6.0°) for rapid camera rotation; decrease (1.5–2.5°) to keep rotation close to ARCore IMU."
    )

    val seqIcpWeight = ParameterHint(
        title = "Refined Edge Weight",
        defaultAndRange = "Default: 1.5x • Range: 0.5x – 3.0x (0.1x step)",
        significance = "Weight assigned to accepted sequential ICP edges inside the g2o pose graph. Higher values make BA follow ICP refinements more strongly.",
        howToChange = "Drag the slider. Increase (2.0–3.0x) when ICP alignments are clean and you want tighter surface lock; decrease (0.5–1.0x) to favor ARCore VIO."
    )

    fun showDialog(context: Context, hint: ParameterHint) {
        val body = SpannableStringBuilder()

        fun appendSection(header: String, content: String, headerColor: Int) {
            val start = body.length
            body.append(header)
            body.setSpan(StyleSpan(Typeface.BOLD), start, body.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            body.setSpan(ForegroundColorSpan(headerColor), start, body.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            body.append("\n")
            val textStart = body.length
            body.append(content)
            body.setSpan(
                ForegroundColorSpan(Color.parseColor("#D1D5DB")),
                textStart,
                body.length,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
        }

        appendSection("Default & Range", hint.defaultAndRange, Color.parseColor("#60A5FA"))
        body.append("\n\n")
        appendSection("What It Does", hint.significance, Color.parseColor("#34D399"))
        body.append("\n\n")
        appendSection("How to Change", hint.howToChange, Color.parseColor("#FBBF24"))

        val dialog = MaterialAlertDialogBuilder(context)
            .setTitle(hint.title)
            .setMessage(body)
            .setPositiveButton("Got it", null)
            .create()

        dialog.setOnShowListener {
            dialog.window?.setBackgroundDrawable(ColorDrawable(Color.parseColor("#1F2937")))
            dialog.findViewById<TextView>(androidx.appcompat.R.id.alertTitle)
                ?.setTextColor(Color.parseColor("#F9FAFB"))
            dialog.findViewById<TextView>(android.R.id.message)?.apply {
                setTextColor(Color.parseColor("#D1D5DB"))
                textSize = 13.5f
                setLineSpacing(0f, 1.15f)
            }
            dialog.getButton(AlertDialog.BUTTON_POSITIVE)
                ?.setTextColor(Color.parseColor("#60A5FA"))
        }

        dialog.show()
    }
}
