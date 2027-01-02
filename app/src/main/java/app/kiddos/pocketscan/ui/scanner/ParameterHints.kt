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
        howToChange = "Open Settings → Depth & Scan and select a preset. Use High Detail for small, close-range objects; Balanced for general scenes; Fast for large rooms or slower devices. Changing it resets an active scan volume."
    )

    val depthModel = ParameterHint(
        title = "Depth Estimation Model",
        defaultAndRange = "Default: Depth Anything V2 Small (518px) • 6 backends available",
        significance = "Selects the monocular neural depth model (or ARCore hardware depth) run on every keyframe. Full-resolution neural models (DA2 518px, Distill-Any-Depth 518px, MoGe-2 448px, Depth Pro 2 Small 512px, DA3-Small 504px) provide high geometric detail; ARCore Native Depth runs at ~0 ms CPU cost on supported devices.",
        howToChange = "Open Settings → Depth & Scan and select a model. Use Depth Anything V2 (518px) as the default, Distill-Any-Depth (518px) for sharp edges, MoGe-2 ViT-S (448px) for metric geometry, Depth Pro 2 Small (512px) for fast DINOv3 depth, Depth Anything 3 Small (504px) for direct-depth close-range scans, or ARCore Native Depth when hardware depth is supported. Changing it resets an active scan volume."
    )

    val maxIntegrationDepth = ParameterHint(
        title = "Max Integration Depth",
        defaultAndRange = "Default: 4.5 m • Range: 1.0 m – 10.0 m (0.1 m step)",
        significance = "Sets the far depth clipping distance for metric depth alignment, TSDF fusion, and the Depth PiP heatmap. Pixels beyond this range are ignored.",
        howToChange = "Open Settings → Depth & Scan and drag the 1.0m–10.0m slider. Lower it (1.0–2.0 m) when scanning tabletop objects to exclude noisy background walls; raise it (4.0–10.0 m) for large objects or room walkarounds."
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

    val recordAllKeyframes = ParameterHint(
        title = "Record All Keyframes",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Asynchronously saves every accepted keyframe (lossless RGB PNG, ARCore pose, intrinsics, sparse 3D points, optional raw depth, aligned 16-bit metric depth PNG, plus post-BA optimized poses) in host benchmark format so you can share a full .tar.gz bundle and replay offline.",
        howToChange = "Check 'Record KFs' on the Scanner screen or toggle 'Record All Keyframes' in Settings → Depth & Scan. Leave Off during normal scanning to save storage and background I/O."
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

    val seqIcpUseCeres = ParameterHint(
        title = "Use Ceres Trust-Region Solver",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Uses Ceres Solver Levenberg–Marquardt on SE(3) instead of the legacy hand-rolled Gauss–Newton solver. Improves large-drift and loop-closure convergence and lowers clean-pose jitter, at higher per-call CPU time.",
        howToChange = "Toggle the switch. Keep On for best drift recovery; turn Off to fall back to the faster legacy Gauss–Newton solver."
    )

    val seqIcpCeresCauchy = ParameterHint(
        title = "Use Cauchy Loss (Fine Iterations)",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Applies a redescending Cauchy robust kernel on fine Ceres ICP iterations (keeping Huber on coarse iterations) to suppress outlier depth and SIFT residuals. Only takes effect when Ceres Solver is enabled.",
        howToChange = "Toggle the switch. Keep On for lower clean-pose jitter and outlier rejection; turn Off to use Huber loss on all iterations."
    )

    val seqIcpSiftRansac = ParameterHint(
        title = "Enable SIFT RANSAC (Large Drift)",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Runs 3-point Kabsch RANSAC over VLFeat RootSIFT features to warm-start ICP when tracking drift is large. Adds per-frame compute cost.",
        howToChange = "Check only if ARCore experiences large pose jumps or tracking relocalization drift; otherwise leave unchecked."
    )

    val seqIcpSiftWeight = ParameterHint(
        title = "SIFT Reprojection Weight",
        defaultAndRange = "Default: 6.0x • Range: Off (0.0x) – 10.0x (0.5x step)",
        significance = "Weight of the hybrid 2D RootSIFT reprojection residual added to depth ICP. Constrains lateral and yaw DOFs where pure depth geometry is ambiguous (e.g., flat walls or tables).",
        howToChange = "Drag the slider. Set to 0 (Off) for geometry-only ICP; keep around 5.0x–7.0x on textured scenes with flat surfaces."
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
        defaultAndRange = "Default: 50 mm • Range: 5 mm – 100 mm (1 mm step)",
        significance = "Maximum allowed translation correction relative to the VIO prior for a single sequential ICP edge. Rejects outlier jumps.",
        howToChange = "Drag the slider. Increase (50–80 mm) to recover larger VIO drift between keyframes; decrease (15–25 mm) to cap corrections tightly."
    )

    val seqIcpMaxDeltaR = ParameterHint(
        title = "Max Rotation Delta",
        defaultAndRange = "Default: 5.0° • Range: 1.0° – 10.0° (0.5° step)",
        significance = "Maximum allowed rotation correction relative to the VIO prior for a single sequential ICP edge. Guards against erroneous rotational snaps.",
        howToChange = "Drag the slider. Increase (5.0–7.5°) for rapid camera rotation or larger angular drift; decrease (1.5–2.5°) to keep rotation close to ARCore IMU."
    )

    val seqIcpWeight = ParameterHint(
        title = "Refined Edge Weight",
        defaultAndRange = "Default: 1.5x • Range: 0.5x – 3.0x (0.1x step)",
        significance = "Weight assigned to accepted sequential ICP edges inside the g2o pose graph. Higher values make BA follow ICP refinements more strongly.",
        howToChange = "Drag the slider. Increase (2.0–3.0x) when ICP alignments are clean and you want tighter surface lock; decrease (0.5–1.0x) to favor ARCore VIO."
    )

    // --- Depth Refinement & Mesh Smoothing ---

    val depthRefinementMode = ParameterHint(
        title = "Depth Refinement Mode",
        defaultAndRange = "Default: 3D Surface Bend (Color-Gated) • 3 options",
        significance = "Controls how aligned metric depth maps are smoothed before TSDF fusion. Joint Bilateral smooths planar noise while preserving edges; 3D Surface Bend refines surfaces using color-gated cues; None fuses raw aligned depth.",
        howToChange = "Select a mode in Settings → Depth & Scan. Keep 3D Surface Bend for general scenes or switch to Joint Bilateral for noisier depth maps."
    )

    val meshSmoothingMode = ParameterHint(
        title = "Mesh Smoothing Mode",
        defaultAndRange = "Default: Bi-Laplacian (Kobbelt) • 3 options",
        significance = "Selects the post-extraction surface smoothing filter applied during mesh export. Taubin preserves volume, Bi-Laplacian produces smooth curvature, and SD Normal Filter keeps sharp edges.",
        howToChange = "Select a mode in Settings → Mesh & Export before reconstructing or reprocessing a mesh."
    )

    // --- Additional Bundle Adjustment (g2o) ---

    val useCovisibilityLocalBa = ParameterHint(
        title = "Covisibility Local BA Graph",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Builds the online local Bundle Adjustment window using a covisibility BFS shell around the latest keyframe instead of only the most recent sequential frames. Better handles revisits during scanning at higher CPU cost.",
        howToChange = "Toggle on for complex loops or walkarounds where you revisit surfaces frequently; keep Off for fast sequential scanning."
    )

    val allowUnverifiedSurfacePoseDrift = ParameterHint(
        title = "Allow Unverified Surface Pose Drift",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Lets surface-consistency factors move camera poses even when not corroborated by verified geometric edges. May pull noisy frames into agreement but increases drift risk on repetitive scenes.",
        howToChange = "Keep Off for reliable ARCore-anchored trajectories. Enable only when testing aggressive surface-driven alignment."
    )

    // --- Additional Sequential & Loop ICP ---

    val seqIcpLoopSiftRansac = ParameterHint(
        title = "Enable Loop SIFT RANSAC",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Uses 3-point Kabsch RANSAC over VLFeat RootSIFT correspondences to initialize loop-closure ICP edges when revisiting previously scanned areas with accumulated drift.",
        howToChange = "Keep On for closed loops and room walkarounds. Turn Off only if loop closures feel slow during export."
    )

    val seqIcpAcRansac = ParameterHint(
        title = "Use AC-RANSAC (A-Contrario)",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Replaces fixed-threshold RANSAC with adaptive A-Contrario RANSAC that automatically selects the optimal inlier threshold via NFA scoring.",
        howToChange = "Keep On for robust outlier rejection across varying camera distances and textures."
    )

    // --- Export Multi-View Depth Refinement (12 parameters) ---

    val mvEnabled = ParameterHint(
        title = "Enable Multi-View Refinement",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Master switch for export-time all-view depth refinement before final TSDF re-integration. Suppresses inconsistent pixels and fuses consensus depth across covisible views.",
        howToChange = "Keep On for cleaner, sharper final meshes. Turn Off for faster export or to inspect raw single-frame depth fusion."
    )

    val mvMaxNeighbors = ParameterHint(
        title = "Max Neighbor Views",
        defaultAndRange = "Default: 6 • Range: 2 – 12 (1 step)",
        significance = "Maximum number of covisible neighbor keyframes consulted to verify and refine each keyframe's depth map at export time.",
        howToChange = "Increase (8–12) on dense scans for stronger outlier rejection; decrease (3–4) to speed up export."
    )

    val mvMinBaselineM = ParameterHint(
        title = "Min Baseline Distance",
        defaultAndRange = "Default: 3 cm • Range: 1 cm – 15 cm (1 cm step)",
        significance = "Minimum camera translation required between a keyframe and a candidate neighbor view. Prevents near-duplicate frames from inflating consensus.",
        howToChange = "Raise (5–8 cm) for large walkarounds; lower (2–3 cm) for careful close-up object scans."
    )

    val mvMaxNeighborDistM = ParameterHint(
        title = "Max Neighbor Distance",
        defaultAndRange = "Default: 2.5 m • Range: 0.5 m – 5.0 m (0.1 m step)",
        significance = "Maximum distance between camera centers when selecting neighbor views for multi-view refinement.",
        howToChange = "Lower (1.0–1.5 m) for small tabletop objects; raise (3.0–4.5 m) for large rooms."
    )

    val mvMinViewCos = ParameterHint(
        title = "Min Viewing Angle Cosine",
        defaultAndRange = "Default: 0.25 • Range: 0.05 – 0.80 (0.05 step)",
        significance = "Minimum cosine of the angle between viewing rays (1.0 = identical direction, 0.0 = 90° apart) required for two views to compare depth.",
        howToChange = "Raise (0.40–0.60) to compare only similar viewpoints; lower (0.15–0.25) to allow wider-angle consistency checks."
    )

    val mvFsvRelTol = ParameterHint(
        title = "Free-Space Violation Tolerance",
        defaultAndRange = "Default: 6.5% • Range: 2.0% – 15.0% (0.5% step)",
        significance = "Relative depth margin before a pixel is flagged as violating free space seen by a neighbor camera. Lower values prune floating artifacts more aggressively.",
        howToChange = "Lower (4–5%) to remove stubborn floaters; raise (8–12%) if thin structures or edges are getting carved away."
    )

    val mvConsistRelTol = ParameterHint(
        title = "Depth Consistency Tolerance",
        defaultAndRange = "Default: 7.5% • Range: 2.0% – 15.0% (0.5% step)",
        significance = "Relative depth agreement threshold used to count supporting observations and include neighbor depths during consensus fusion.",
        howToChange = "Tighten (4–6%) for crisp surfaces on accurate models; loosen (9–12%) when depth predictions are noisy."
    )

    val mvReprojPxTol256 = ParameterHint(
        title = "Reprojection Pixel Tolerance",
        defaultAndRange = "Default: 2.5 px • Range: 1.0 – 6.0 px (0.5 px step)",
        significance = "Pixel tolerance (normalized to 256px width) when reprojecting pixels into neighbor views for consistency evaluation.",
        howToChange = "Lower (1.5–2.0 px) for sharp pose alignments; raise (3.5–5.0 px) if slight VIO/ICP error rejects valid surfaces."
    )

    val mvMinFsvRejectViews = ParameterHint(
        title = "Min Free-Space Reject Views",
        defaultAndRange = "Default: 2 • Range: 1 – 6 (1 step)",
        significance = "Number of neighbor views that must report a free-space violation before a depth pixel is rejected.",
        howToChange = "Keep at 2 for balanced floater removal. Raise to 3–4 to be more conservative on sparse scans."
    )

    val mvMinUnsupportedObsViews = ParameterHint(
        title = "Min Unsupported Observation Views",
        defaultAndRange = "Default: 3 • Range: 1 – 6 (1 step)",
        significance = "Number of neighbor views that must observe a region without matching depth before discarding the unsupported pixel.",
        howToChange = "Lower to 2 for aggressive pruning; raise to 4–5 to preserve occluded or rarely seen details."
    )

    val mvEnableConsensusFusion = ParameterHint(
        title = "Enable Consensus Depth Fusion",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Replaces surviving depth pixels with a weighted consensus average of agreeing neighbor views to reduce single-frame noise and double walls.",
        howToChange = "Keep On for smoother final reconstructions; turn Off to only filter outliers without modifying depths."
    )

    val mvMaxFusionShiftRel = ParameterHint(
        title = "Max Consensus Fusion Shift",
        defaultAndRange = "Default: 6.0% • Range: 1.0% – 15.0% (0.5% step)",
        significance = "Caps how far consensus fusion may shift any single pixel relative to its original depth, preventing over-smoothing across boundaries.",
        howToChange = "Lower (3–4%) to preserve fine detail; raise (8–12%) to pull slightly mismatched walls closer together."
    )

    // --- Mesh & Export Defaults (12 parameters) ---

    val exportMode = ParameterHint(
        title = "Default Export Mode",
        defaultAndRange = "Default: Standard TSDF • 4 modes",
        significance = "Chooses the mesh reconstruction pipeline used when exporting: Standard TSDF (fast open surface), Tabletop Solid (watertight 3D print), Solidified Shell (thickened partial scan), or Cutaway Solid (clipped diorama block).",
        howToChange = "Pick your preferred default in Settings → Mesh & Export. You can still confirm or adjust it in the export sheet on Finish & Reconstruct."
    )

    val extractionMethod = ParameterHint(
        title = "Surface Extraction Method",
        defaultAndRange = "Default: Marching Cubes • 2 options",
        significance = "Selects the iso-surface extractor run on the TSDF volume. Marching Cubes produces clean manifold triangles; Surface Nets is faster and slightly smoother.",
        howToChange = "Choose Marching Cubes for best topology or Surface Nets for faster extraction."
    )

    val poissonQuality = ParameterHint(
        title = "Poisson Octree Quality",
        defaultAndRange = "Default: Balanced (Depth 9) • Fast (8), Balanced (9), High (10)",
        significance = "Sets the Screened Poisson octree depth for Tabletop Solid watertight reconstruction. Higher depth captures finer detail at higher memory and compute cost.",
        howToChange = "Use Fast (8) for quick previews, Balanced (9) for most prints, or High (10) for detailed small objects."
    )

    val autoRemoveTabletop = ParameterHint(
        title = "Auto-Remove Tabletop Plane",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Automatically detects and removes the supporting flat tabletop plane underneath scanned objects in Tabletop Solid mode.",
        howToChange = "Keep On for isolated 3D-printable objects; turn Off if you want the supporting surface retained."
    )

    val planeCutHeightRatio = ParameterHint(
        title = "Base Trim Height",
        defaultAndRange = "Default: 1% • Range: 0% – 40% (1% step)",
        significance = "Fraction of total object height trimmed cleanly from the bottom in Tabletop Solid mode to create a flat printable base.",
        howToChange = "Increase slightly (2–8%) if the bottom rim is uneven; keep at 0–1% to preserve the full base."
    )

    val poissonFlatBaseCut = ParameterHint(
        title = "Flat Base Cut (Tabletop)",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Enables flat-plane bottom slicing and capping after Screened Poisson reconstruction in Tabletop Solid mode.",
        howToChange = "Keep On for flat-bottomed 3D prints; turn Off to leave the closed bottom surface natural."
    )

    val shellThicknessMm = ParameterHint(
        title = "Shell Thickness",
        defaultAndRange = "Default: 12 mm • Range: 4 mm – 30 mm (1 mm step)",
        significance = "Wall thickness generated behind open surface scans when exporting in Solidified Shell mode.",
        howToChange = "Increase (16–25 mm) for sturdier 3D prints or larger scenes; decrease (6–10 mm) for sleek thin walls."
    )

    val shellClosingRadiusMm = ParameterHint(
        title = "Shell Closing Radius",
        defaultAndRange = "Default: 6 mm • Range: 0 mm – 20 mm (1 mm step)",
        significance = "Morphological closing radius used to seal small cracks and pinholes before thickening the shell in Solidified Shell mode.",
        howToChange = "Raise (8–14 mm) to bridge wider gaps; set to 0–4 mm to preserve tight recesses."
    )

    val cutawayPaddingMm = ParameterHint(
        title = "Cutaway Padding",
        defaultAndRange = "Default: 20 mm • Range: 0 mm – 80 mm (1 mm step)",
        significance = "Extra solid margin added around the clipped region of interest when creating a diorama block in Cutaway Solid mode.",
        howToChange = "Increase (30–60 mm) for a thicker diorama pedestal; set lower (0–15 mm) for a tight crop."
    )

    val cutawaySealPinholes = ParameterHint(
        title = "Seal Cutaway Pinholes",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Automatically closes small surface pinholes in Cutaway Solid mode so the resulting diorama block is clean and printable.",
        howToChange = "Keep On for clean watertight cutaway exports."
    )

    val maxHoleBoundaryEdges = ParameterHint(
        title = "Max Hole Boundary Edges",
        defaultAndRange = "Default: 500 • Range: 0 – 1000 (50 step)",
        significance = "Maximum boundary loop length (in mesh edges) eligible for automatic hole filling during Standard TSDF post-processing.",
        howToChange = "Raise (700–1000) to close larger gaps; set to 0 to disable automatic hole filling."
    )

    val forceWatertight = ParameterHint(
        title = "Force Watertight (Standard TSDF)",
        defaultAndRange = "Default: Off • Toggle: On / Off",
        significance = "Attempts to close all remaining open boundaries in Standard TSDF mode regardless of size, which can bridge unintended openings on partial scans.",
        howToChange = "Leave Off for open rooms/walls; turn On only when you need a closed mesh without switching to Tabletop Solid."
    )

    val poissonPointWeight = ParameterHint(
        title = "Poisson Point Weight",
        defaultAndRange = "Default: 4.0 • Range: 0.0 – 16.0 (0.5 step)",
        significance = "Controls how tightly the Screened Poisson surface interpolates observed input points versus smoothing out noise.",
        howToChange = "Higher values preserve crisp geometry and edges; lower values produce smoother surfaces on noisy scans."
    )

    val poissonSamplesPerNode = ParameterHint(
        title = "Poisson Samples Per Node",
        defaultAndRange = "Default: 1.5 • Range: 1.0 – 8.0 (0.5 step)",
        significance = "Minimum number of input points falling into an octree node before it is solved. Acts as a noise-robustness regularizer.",
        howToChange = "Keep near 1.5 for clean scans; raise (3.0–6.0) to suppress bumps on sparse or noisy depth maps."
    )

    val poissonScale = ParameterHint(
        title = "Poisson Bounding Scale",
        defaultAndRange = "Default: 1.10 • Range: 1.01 – 1.50 (0.01 step)",
        significance = "Ratio between the Screened Poisson solver cube and the mesh bounding box.",
        howToChange = "Keep near 1.10–1.15 so the solved surface is not clipped at the boundary."
    )

    val poissonDirichletBoundary = ParameterHint(
        title = "Poisson Dirichlet Boundary",
        defaultAndRange = "Default: Off (Neumann) • Toggle: On / Off",
        significance = "Switches the Screened Poisson solver from Neumann (free) to Dirichlet (zero-value) boundary conditions.",
        howToChange = "Leave Off for standard tabletop/object solids; enable if you want the solver to force closure toward the outer box."
    )

    val holeFairingIterations = ParameterHint(
        title = "Hole Fairing Iterations",
        defaultAndRange = "Default: 5 • Range: 0 – 10 (1 step)",
        significance = "Number of Laplacian smoothing passes applied to interior vertices of newly filled mesh holes.",
        howToChange = "Set to 0 for flat caps; raise (5–10) to blend large patches smoothly into surrounding curvature."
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

    // --- Group B Runtime Configuration Parameters (15 parameters) ---

    val minIntegrationDepth = ParameterHint(
        title = "Min Integration Depth",
        defaultAndRange = "Default: 0.10 m • Range: 0.05 m – 1.00 m (0.01 m step)",
        significance = "Near depth clipping distance for metric alignment, pose graph covisibility, and TSDF fusion. Pixels closer than this range are ignored to reject hand/lens near-field noise.",
        howToChange = "Drag the slider in Settings → Depth & Scan. Keep low (0.05–0.10 m) for close-up scans; raise slightly (0.15–0.30 m) if near-field artifacts appear."
    )

    val maxCachedKeyframesForReintegration = ParameterHint(
        title = "Reintegration Keyframe Cache Cap",
        defaultAndRange = "Default: 240 KFs • Range: 30 – 600 KFs (10 KF step)",
        significance = "Maximum number of aligned keyframes kept in RAM for post-BA TSDF re-integration at export. If a scan exceeds this cap, export skips re-integration to avoid dropping uncached surfaces.",
        howToChange = "Drag the slider in Settings → Depth & Scan. Lower on low-RAM devices; raise for very large walkaround scans."
    )

    val previewMeshMaxTriangles = ParameterHint(
        title = "Preview Mesh Max Triangles",
        defaultAndRange = "Default: 50,000 • Range: 5,000 – 150,000 (5,000 step)",
        significance = "Triangle budget for the live decimated AR preview mesh overlay. Exceeding this budget triggers fast spatial vertex clustering.",
        howToChange = "Drag the slider in Settings → Display. Lower for smoother frame rates on slower GPUs; raise for sharper live previews."
    )

    val previewMeshKeyframeInterval = ParameterHint(
        title = "Preview Refresh Interval (Keyframes)",
        defaultAndRange = "Default: 3 KFs • Range: 1 – 20 KFs (1 KF step)",
        significance = "Minimum number of newly integrated keyframes required before re-extracting the live preview mesh.",
        howToChange = "Drag the slider in Settings → Display. Lower for more frequent updates; raise to reduce background CPU usage."
    )

    val previewMeshMinIntervalMs = ParameterHint(
        title = "Preview Refresh Cooldown (ms)",
        defaultAndRange = "Default: 2,000 ms • Range: 250 – 10,000 ms (250 ms step)",
        significance = "Minimum elapsed time between consecutive live preview mesh extractions to prevent stalling TSDF integration.",
        howToChange = "Drag the slider in Settings → Display. Increase if scanning feels sluggish during rapid movement."
    )

    val baSurfaceDepthGateMinM = ParameterHint(
        title = "BA Surface Depth Gate (Min)",
        defaultAndRange = "Default: 0.15 m • Range: 0.05 m – 0.50 m (0.01 m step)",
        significance = "Absolute minimum depth-agreement tolerance when forming multi-view surface consistency factors inside g2o Bundle Adjustment.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Decrease for tighter close-range alignment; increase if noisy frames fail to link."
    )

    val baSurfaceDepthGateRel = ParameterHint(
        title = "BA Surface Depth Gate (Relative)",
        defaultAndRange = "Default: 8% • Range: 2% – 25% (1% step)",
        significance = "Relative depth-agreement tolerance (fraction of range) when matching projected surface points during Bundle Adjustment.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to reject outlier depth matches; raise if monocular scale jitter prevents matching."
    )

    val baSurfaceDepthWeightRefM = ParameterHint(
        title = "BA Surface Weight Ref Depth",
        defaultAndRange = "Default: 0.85 m • Range: 0.25 m – 2.50 m (0.05 m step)",
        significance = "Reference distance at which BA surface factors keep full weight; farther observations are down-weighted quadratically to reflect increasing depth noise.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Raise for larger room/object scans; keep lower for close tabletop objects."
    )

    val baLoopSurfaceMaxAngleDeg = ParameterHint(
        title = "BA Loop Surface Max Angle",
        defaultAndRange = "Default: 45° • Range: 15° – 90° (1° step)",
        significance = "Maximum viewing-angle difference allowed between two keyframes when adding implicit loop-closure surface consistency factors in BA.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Narrow for stricter loop matches; widen for sparse walkaround trajectories."
    )

    val baLoopSurfaceMinCovisibility = ParameterHint(
        title = "BA Loop Surface Min Covisibility",
        defaultAndRange = "Default: 0.38 • Range: 0.10 – 0.80 (0.02 step)",
        significance = "Minimum bidirectional landmark covisibility ratio required for implicit loop-closure surface factors in Bundle Adjustment.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Raise to avoid false loops; lower if loops are missed."
    )

    val baLoopSurfaceMinAnchors = ParameterHint(
        title = "BA Loop Surface Min Anchors",
        defaultAndRange = "Default: 12 • Range: 4 – 50 (1 step)",
        significance = "Minimum number of ARCore sparse anchors required on both keyframes before creating an implicit BA loop-closure surface pair.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Raise in well-textured scenes for higher reliability."
    )

    val baMinAffineScale = ParameterHint(
        title = "BA Min Affine Scale",
        defaultAndRange = "Default: 0.40 • Range: 0.10 – 0.80 (0.02 step)",
        significance = "Lower clamp on each keyframe's affine inverse-depth scale factor when projecting surface points in Bundle Adjustment.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Keep around 0.40 to prevent division by near-zero scale estimates."
    )

    val baMinInvDepthM = ParameterHint(
        title = "BA Min Inverse Depth",
        defaultAndRange = "Default: 0.18 m⁻¹ • Range: 0.05 – 0.50 m⁻¹ (0.01 step)",
        significance = "Lower bound on corrected inverse depth (1/z) inside BA surface residuals, limiting maximum effective projection depth (default ~5.56 m).",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower slightly for very distant scenes; raise to suppress far-field leverage."
    )

    val baMaxAffineScale = ParameterHint(
        title = "BA Max Affine Scale",
        defaultAndRange = "Default: 2.50 • Range: 1.00 – 4.00 (0.05 step)",
        significance = "Upper clamp on each keyframe's affine inverse-depth scale factor in Bundle Adjustment.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Keep moderate to prevent runaway depth scaling on weakly anchored keyframes."
    )

    val baMetricAnchorSigma = ParameterHint(
        title = "BA Metric Anchor Sigma",
        defaultAndRange = "Default: 0.05 m • Range: 0.01 – 0.25 m (0.01 step)",
        significance = "Standard deviation assigned to sparse ARCore metric depth anchors; smaller values pin keyframe depth scales more tightly to ARCore points.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to trust ARCore points more; raise to let multi-view surface consistency dominate."
    )

    val baSurfacePlaneSigmaM = ParameterHint(
        title = "BA Surface Plane Sigma",
        defaultAndRange = "Default: 0.04 m • Range: 0.01 – 0.20 m (0.01 step)",
        significance = "Point-to-plane residual standard deviation for multi-view surface consistency factors.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to weight surface alignment more strongly."
    )

    val baSurfaceInvDepthSigma = ParameterHint(
        title = "BA Surface Inv-Depth Sigma",
        defaultAndRange = "Default: 0.06 • Range: 0.01 – 0.25 (0.01 step)",
        significance = "Inverse-depth consistency residual standard deviation between covisible keyframes.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to enforce tighter inter-frame inverse-depth agreement."
    )

    val baSurfaceHuberDelta = ParameterHint(
        title = "BA Surface Huber Delta",
        defaultAndRange = "Default: 0.05 • Range: 0.01 – 0.30 (0.01 step)",
        significance = "Huber robust kernel transition threshold for local (non-loop) multi-view surface factors.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to downweight outlier surface matches more aggressively."
    )

    val baSurfaceLoopDcsDelta = ParameterHint(
        title = "BA Loop Surface DCS Delta",
        defaultAndRange = "Default: 0.08 • Range: 0.01 – 0.40 (0.01 step)",
        significance = "Dynamic Covariance Scaling (DCS) robust kernel threshold for loop-closure surface factors.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to reject inconsistent loop surface matches more strictly."
    )

    val baSurfaceMinNormalCos = ParameterHint(
        title = "BA Surface Min Normal Cosine",
        defaultAndRange = "Default: 0.50 • Range: 0.10 – 0.95 (0.05 step)",
        significance = "Minimum cosine similarity between transformed surface normals required to accept a BA surface correspondence (0.50 ≈ 60°).",
        howToChange = "Drag the slider in Settings → Bundle Adj. Raise for stricter planar agreement; lower for curved or noisy surfaces."
    )

    val baLocalSurfaceMinCovisibility = ParameterHint(
        title = "BA Local Surface Min Covisibility",
        defaultAndRange = "Default: 0.25 • Range: 0.05 – 0.80 (0.05 step)",
        significance = "Minimum covisibility ratio required between neighboring keyframes to add local surface consistency factors.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Lower to connect sparse viewpoints; raise to keep only strongly overlapping pairs."
    )

    val baNonAdjSurfaceMinCovisibility = ParameterHint(
        title = "BA Non-Adjacent Min Covisibility",
        defaultAndRange = "Default: 0.35 • Range: 0.10 – 0.85 (0.05 step)",
        significance = "Minimum symmetric covisibility ratio required to link non-adjacent keyframes with long-baseline surface factors.",
        howToChange = "Drag the slider in Settings → Bundle Adj. Raise to avoid false cross-view constraints in repetitive scenes."
    )

    val seqIcpMinDepthM = ParameterHint(
        title = "ICP Min Valid Depth",
        defaultAndRange = "Default: 0.08 m • Range: 0.02 m – 0.50 m (0.01 m step)",
        significance = "Minimum camera-space depth accepted when building organized surface clouds and matching correspondences in sequential/loop projective ICP.",
        howToChange = "Drag the slider in Settings → Seq. ICP. Raise if close near-field noise contaminates ICP alignment."
    )

    val loopIcpEnabled = ParameterHint(
        title = "Enable Loop-Closure ICP",
        defaultAndRange = "Default: On • Toggle: On / Off",
        significance = "Refines detected 360° loop-closure edges with projective ICP/GICP before adding them to the pose graph.",
        howToChange = "Toggle in Settings → Seq. ICP → Loop-Closure ICP. Keep On for tighter loop closure alignment."
    )

    val loopIcpMaxDepthRmseM = ParameterHint(
        title = "Loop ICP Max Depth RMSE",
        defaultAndRange = "Default: 15 mm • Range: 5 mm – 50 mm (1 mm step)",
        significance = "Maximum post-optimization depth RMSE allowed to accept a loop-closure ICP edge.",
        howToChange = "Lower for stricter loop acceptance; raise slightly on large scenes with higher depth noise."
    )

    val loopIcpMaxSameGateRatio = ParameterHint(
        title = "Loop ICP Error Ratio",
        defaultAndRange = "Default: 0.75× • Range: 0.40× – 1.00× (0.01 step)",
        significance = "Required improvement ratio (final RMSE / initial RMSE) measured at the same gate before accepting a loop-closure edge.",
        howToChange = "Lower to demand stronger improvement; raise toward 0.90 if valid loops are rejected."
    )

    val loopIcpMinDepthInliers = ParameterHint(
        title = "Loop ICP Min Depth Inliers",
        defaultAndRange = "Default: 60 • Range: 20 – 200 (5 step)",
        significance = "Minimum number of valid depth correspondences required to accept a loop-closure ICP edge.",
        howToChange = "Raise in textured/dense scenes to avoid false loops; lower for sparse viewpoints."
    )

    val loopIcpMaxDeltaT = ParameterHint(
        title = "Loop ICP Max Translation Delta",
        defaultAndRange = "Default: 50 mm • Range: 10 mm – 200 mm (5 mm step)",
        significance = "Maximum translation adjustment permitted from the loop-closure prior pose.",
        howToChange = "Raise if long loops accumulate >50 mm drift; lower to guard against bad snaps."
    )

    val loopIcpMaxDeltaR = ParameterHint(
        title = "Loop ICP Max Rotation Delta",
        defaultAndRange = "Default: 8.0° • Range: 1.0° – 20.0° (0.5° step)",
        significance = "Maximum rotation adjustment permitted from the loop-closure prior pose.",
        howToChange = "Raise if long loops accumulate >8° drift; lower to keep orientations tightly anchored to VIO."
    )

    val loopIcpRefinedEdgeWeight = ParameterHint(
        title = "Loop ICP Refined Edge Weight",
        defaultAndRange = "Default: 0.5× • Range: 0.1× – 5.0× (0.1 step)",
        significance = "Information weight applied to ICP-refined loop-closure edges in the g2o pose graph.",
        howToChange = "Increase to pull the trajectory more strongly toward verified loop closures."
    )

    val minSiftWellConstrainedDofs = ParameterHint(
        title = "SIFT Min Well-Constrained DOFs",
        defaultAndRange = "Default: 2 • Range: 1 – 6 (1 step)",
        significance = "Minimum number of well-constrained eigen-directions required from SIFT correspondences before accepting a SIFT-verified ICP edge.",
        howToChange = "Raise (3–4) for stricter visual verification; keep at 2 for narrow-FOV frames."
    )

    val mvMaxSpatialRefBankSize = ParameterHint(
        title = "Spatial Reference Bank Size",
        defaultAndRange = "Default: 24 KFs • Range: 4 – 64 KFs (2 KF step)",
        significance = "Maximum number of well-aligned keyframes retained in the online TSDF spatial reference bank for multi-view geometric consistency checks.",
        howToChange = "Drag the slider in Settings → Multi-View. Lower to save memory during long scans; raise for broader multi-view coverage."
    )

    val mvMinValidDepthM = ParameterHint(
        title = "MV Min Valid Depth",
        defaultAndRange = "Default: 0.05 m • Range: 0.01 m – 0.50 m (0.01 m step)",
        significance = "Minimum depth threshold accepted when sampling neighbor views during export-time multi-view consistency checking and consensus fusion.",
        howToChange = "Drag the slider in Settings → Multi-View. Raise slightly if near-field artifacts contaminate multi-view checks."
    )

    val mvContDepthRelTol = ParameterHint(
        title = "MV Continuity Depth Tolerance",
        defaultAndRange = "Default: 12% • Range: 2% – 40% (1% step)",
        significance = "Relative depth difference allowed between adjacent pixels in a neighbor view to treat them as a continuous surface (prevents widening checks across occlusion cliffs).",
        howToChange = "Drag the slider in Settings → Multi-View. Lower for sharper silhouettes; raise on steep oblique surfaces."
    )

    val mvCovisOverlapRelTol = ParameterHint(
        title = "MV Covisibility Overlap Tolerance",
        defaultAndRange = "Default: 25% • Range: 5% – 60% (1% step)",
        significance = "Relative depth agreement tolerance used when scoring view-pair covisibility overlap to select the best neighbor keyframes.",
        howToChange = "Drag the slider in Settings → Multi-View. Tighten when poses are very accurate; loosen for larger depth scale jitter."
    )
}
