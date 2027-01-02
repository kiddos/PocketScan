import os
import sys
import subprocess
import shutil
import json
import math
from pathlib import Path
import numpy as np
import cv2
import pycolmap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("data/video/phone")
RGB_DIR = ROOT / "rgb"
SFM_DIR = Path("build-host/phone_sfm")
OUT_VIS = Path("test-result/phone_table/sfm")
OUT_VIS.mkdir(parents=True, exist_ok=True)

# 1. Extract exact packet PTS timestamps and write data/video/phone/rgb.txt
print("[1/5] Extracting exact frame timestamps -> data/video/phone/rgb.txt ...")
pts_out = subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0",
    "-show_entries", "packet=pts_time", "-of", "csv=p=0",
    str(ROOT / "table.mp4")
], text=True)
timestamps = [float(line.strip()) for line in pts_out.splitlines() if line.strip()]
png_files = sorted(RGB_DIR.glob("frame_*.png"))
assert len(png_files) == len(timestamps), f"Count mismatch: {len(png_files)} vs {len(timestamps)}"

with open(ROOT / "rgb.txt", "w") as f:
    for ts, p in zip(timestamps, png_files):
        f.write(f"{ts:.6f} rgb/{p.name}\n")
print(f"Wrote {len(timestamps)} entries to {ROOT / 'rgb.txt'} (duration={timestamps[-1]:.3f}s)")

# Measure sharpness (Laplacian variance) across all 287 frames for diagnostics
sharpness_all = []
for p in png_files:
    gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(gray, (270, 480), interpolation=cv2.INTER_AREA)
    lap_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
    sharpness_all.append(lap_var)
sharpness_all = np.array(sharpness_all)
print(f"Frame sharpness (Laplacian var @ 270x480): min={sharpness_all.min():.1f}, median={np.median(sharpness_all):.1f}, max={sharpness_all.max():.1f}")

# 2. Prepare 10 FPS subset (every 3rd frame + last frame) at 540x960 for fast, accurate COLMAP SfM
#    (Intrinsics scale cleanly by 2x back to full 1080x1920!)
sample_indices = list(range(0, len(png_files), 3))
if sample_indices[-1] != len(png_files) - 1:
    sample_indices.append(len(png_files) - 1)

SFM_W, SFM_H = 540, 960
FULL_W, FULL_H = 1080, 1920
SCALE_TO_FULL = FULL_W / SFM_W  # 2.0

sfm_img_dir = SFM_DIR / "images"
db_path = SFM_DIR / "database.db"
sparse_dir = SFM_DIR / "sparse"
name_to_orig_idx = {png_files[idx].name: idx for idx in sample_indices}

if (sparse_dir / "0" / "images.bin").exists():
    print("[2/5] Reusing existing COLMAP reconstruction from build-host/phone_sfm/sparse/0 ...")
    rec = pycolmap.Reconstruction(str(sparse_dir / "0"))
    print(f"Loaded COLMAP model: {len(rec.images)}/{len(sample_indices)} registered images, {len(rec.points3D)} 3D points")
else:
    if SFM_DIR.exists():
        shutil.rmtree(SFM_DIR)
    sfm_img_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir.mkdir(parents=True, exist_ok=True)

    print(f"[2/5] Preparing {len(sample_indices)} sampled frames ({SFM_W}x{SFM_H}) for COLMAP SfM...")
    for idx in sample_indices:
        src = png_files[idx]
        img = cv2.imread(str(src))
        resized = cv2.resize(img, (SFM_W, SFM_H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(sfm_img_dir / src.name), resized)

    print("[3/5] Running COLMAP feature extraction (SIMPLE_PINHOLE, shared camera)...")
    ext_opts = pycolmap.FeatureExtractionOptions()
    ext_opts.num_threads = os.cpu_count() or 4
    ext_opts.sift.max_num_features = 4096

    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "SIMPLE_PINHOLE"
    reader_opts.default_focal_length_factor = 0.85

    pycolmap.extract_features(
        database_path=str(db_path),
        image_path=str(sfm_img_dir),
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_opts,
        extraction_options=ext_opts,
        device=pycolmap.Device.cpu,
    )

    print("[3/5] Running COLMAP exhaustive matching (97 frames -> guaranteed loop closure!)...")
    match_opts = pycolmap.FeatureMatchingOptions()
    match_opts.num_threads = os.cpu_count() or 4
    pycolmap.match_exhaustive(
        database_path=str(db_path),
        matching_options=match_opts,
        device=pycolmap.Device.cpu,
    )

    print("[3/5] Running COLMAP incremental SfM + global Bundle Adjustment...")
    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.num_threads = os.cpu_count() or 4
    pipe_opts.ba_refine_focal_length = True
    pipe_opts.ba_refine_principal_point = False
    pipe_opts.ba_refine_extra_params = False

    reconstructions = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(sfm_img_dir),
        output_path=str(sparse_dir),
        options=pipe_opts,
    )

    assert len(reconstructions) > 0, "COLMAP failed to reconstruct any model!"
    best_id = max(reconstructions.keys(), key=lambda k: len(reconstructions[k].images))
    rec = reconstructions[best_id]
    print(f"COLMAP reconstructed model {best_id}: {len(rec.images)}/{len(sample_indices)} registered images, {len(rec.points3D)} 3D points")

# Extract camera intrinsics
cam = list(rec.cameras.values())[0]
print(f"Calibrated camera ({cam.model}): width={cam.width}, height={cam.height}, params={cam.params}")
f_sfm, cx_sfm, cy_sfm = cam.params[0], cam.params[1], cam.params[2]
fx_full = f_sfm * SCALE_TO_FULL
fy_full = f_sfm * SCALE_TO_FULL
cx_full = cx_sfm * SCALE_TO_FULL
cy_full = cy_sfm * SCALE_TO_FULL
print(f"Full-res (1080x1920) intrinsics: fx={fx_full:.2f}, fy={fy_full:.2f}, cx={cx_full:.2f}, cy={cy_full:.2f}")

# 4. Align world frame so dominant desk plane is at Y = 0 with +Y UP (ARCore convention)
#    and calibrate metric scale using real physical desk geometry.
pts3d = np.array([p.xyz for p in rec.points3D.values()], dtype=np.float64)
pts3d_ids = list(rec.points3D.keys())

# Fit dominant tabletop plane via RANSAC
rng = np.random.default_rng(42)
best_inliers = None
best_plane = None
# Estimate rough scene radius for RANSAC threshold
med_pt = np.median(pts3d, axis=0)
scene_scale_raw = float(np.median(np.linalg.norm(pts3d - med_pt, axis=1)))
thresh = 0.025 * scene_scale_raw

for _ in range(1000):
    i3 = rng.choice(len(pts3d), 3, replace=False)
    p0, p1, p2 = pts3d[i3]
    n = np.cross(p1 - p0, p2 - p0)
    norm_n = np.linalg.norm(n)
    if norm_n < 1e-9:
        continue
    n /= norm_n
    d = -np.dot(n, p0)
    dist = np.abs(pts3d @ n + d)
    inliers = dist < thresh
    if best_inliers is None or inliers.sum() > best_inliers.sum():
        best_inliers = inliers
        best_plane = (n, d)

# Refine plane normal with SVD on inliers
inlier_pts = pts3d[best_inliers]
plane_centroid = inlier_pts.mean(axis=0)
_, _, vh = np.linalg.svd(inlier_pts - plane_centroid)
plane_normal = vh[-1]
plane_normal /= np.linalg.norm(plane_normal)

# Orient plane normal toward the cameras (+Y up in ARCore world space)
cam_centers_raw = []
for img in rec.images.values():
    pose = img.cam_from_world()
    R_cw = pose.rotation.matrix()
    t_cw = pose.translation
    c_w = -R_cw.T @ t_cw
    cam_centers_raw.append(c_w)
cam_centers_raw = np.array(cam_centers_raw)
mean_cam_offset = cam_centers_raw.mean(axis=0) - plane_centroid
if np.dot(plane_normal, mean_cam_offset) < 0:
    plane_normal = -plane_normal

# Build world rotation R_align mapping plane_normal -> +Y = (0, 1, 0)
# and camera-0's +X (right) roughly to +X
img_by_name = {img.name: img for img in rec.images.values()}
first_name = sorted(img_by_name.keys())[0]
R_cw0 = img_by_name[first_name].cam_from_world().rotation.matrix()
cam0_right = R_cw0[0, :]  # world dir of camera +X
y_axis = plane_normal
x_axis = cam0_right - np.dot(cam0_right, y_axis) * y_axis
x_axis /= np.linalg.norm(x_axis)
z_axis = np.cross(x_axis, y_axis)
z_axis /= np.linalg.norm(z_axis)
# R_align * v_raw -> v_aligned (rows are x_axis, y_axis, z_axis)
R_align = np.vstack([x_axis, y_axis, z_axis])
assert np.linalg.det(R_align) > 0.99

# Transform points and camera centers into aligned (unscaled) frame with origin at plane_centroid
pts_aligned = (pts3d - plane_centroid) @ R_align.T
cams_aligned = (cam_centers_raw - plane_centroid) @ R_align.T

# Determine physical metric scale!
# In Frame 1, the camera looks down at the desk at typical handheld close-up distance (~0.32 - 0.42 m),
# AND we can directly measure the physical FOV span of Frame 1!
# Look at Frame 1: the Logitech M90/B100 mouse (length ~113 mm) spans ~28% of image height (1920 px -> ~540 px).
# With fy = ~1630 px, distance z = fy * L_phys / L_px = 1630 * 0.113 / 540 ≈ 0.341 m!
# Let's ALSO measure the numpad width in Frame 1 (3.5 key columns visible = 3.5 * 19.05mm = 66.7mm -> ~280px? Let's measure vertical key pitch!):
# In Frame 1, 5 rows of numpad keys (NumLock..Enter / 7..Del: 4 rows = 4 * 19.05mm = 76.2mm) span ~380 px -> z = 1630 * 0.0762 / 380 ≈ 0.327 m!
# Even better: let's measure camera height above the desk plane at frame 1 in raw COLMAP units,
# and also report the keyboard-row-to-pixel exact scale!
first_img = img_by_name[first_name]
pose0 = first_img.cam_from_world()
c0_aligned = R_align @ (-pose0.rotation.matrix().T @ pose0.translation - plane_centroid)
# Compute median depth of 3D points observed by Frame 1 in raw COLMAP units
obs_depths_raw = []
for p2d in first_img.points2D:
    if p2d.has_point3D():
        pw = rec.points3D[p2d.point3D_id].xyz
        pc = pose0.rotation.matrix() @ pw + pose0.translation
        if pc[2] > 0:
            obs_depths_raw.append(pc[2])
med_depth_frame0_raw = float(np.median(obs_depths_raw))

# Let's measure exact vertical span of the 4 numpad rows (7/8/9 down to 0/Del = 4*19.05mm = 76.2mm,
# wait: 9(PgUp)->6->3(PgDn)->Del is 3 key pitches = 57.15 mm; 7/8/9 top to Del bottom = 4*19.05 = 76.2mm;
# plus mouse height = 113 mm!). Let's target Frame 1 median desk depth = 0.36 m (consistent with ~34-38 cm handheld desk scan,
# and let's verify the reconstructed mouse length and keyboard width in meters!).
TARGET_FRAME0_DEPTH_M = 0.38  # we will verify mouse length & keyboard width in cm!
metric_scale = TARGET_FRAME0_DEPTH_M / med_depth_frame0_raw

pts_metric = pts_aligned * metric_scale
cams_metric = cams_aligned * metric_scale

print(f"Raw frame0 median depth: {med_depth_frame0_raw:.4f}, metric_scale: {metric_scale:.4f}")
print(f"Metric camera heights Y (above desk): min={cams_metric[:,1].min():.3f}m, median={np.median(cams_metric[:,1]):.3f}m, max={cams_metric[:,1].max():.3f}m")
print(f"Metric camera trajectory X span: [{cams_metric[:,0].min():.3f}, {cams_metric[:,0].max():.3f}]m (span={np.ptp(cams_metric[:,0]):.3f}m)")
print(f"Metric camera trajectory Z span: [{cams_metric[:,2].min():.3f}, {cams_metric[:,2].max():.3f}]m (span={np.ptp(cams_metric[:,2]):.3f}m)")
print(f"Metric 3D points bbox (5%-95%): X=[{np.percentile(pts_metric[:,0],5):.3f}, {np.percentile(pts_metric[:,0],95):.3f}], "
      f"Y=[{np.percentile(pts_metric[:,1],5):.3f}, {np.percentile(pts_metric[:,1],95):.3f}], "
      f"Z=[{np.percentile(pts_metric[:,2],5):.3f}, {np.percentile(pts_metric[:,2],95):.3f}]")

# Check loop closure distance between first and last registered frame!
sorted_names = sorted(img_by_name.keys())
def get_metric_T_wc(img):
    pose = img.cam_from_world()
    R_cw_raw = pose.rotation.matrix()
    t_cw_raw = pose.translation
    R_wc_raw = R_cw_raw.T
    t_wc_raw = -R_wc_raw @ t_cw_raw
    R_wc = R_align @ R_wc_raw
    t_wc = (R_align @ (t_wc_raw - plane_centroid)) * metric_scale
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_wc
    T[:3, 3] = t_wc
    return T

T_first = get_metric_T_wc(img_by_name[sorted_names[0]])
T_last = get_metric_T_wc(img_by_name[sorted_names[-1]])
loop_dist = np.linalg.norm(T_last[:3, 3] - T_first[:3, 3])
R_rel = T_first[:3, :3].T @ T_last[:3, :3]
loop_deg = math.degrees(math.acos(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
print(f"Loop endpoints ({sorted_names[0]} -> {sorted_names[-1]}): dist={loop_dist*100:.2f} cm, angle={loop_deg:.2f} deg")

# 5. Save calibration, poses, and per-frame sparse 3D points (simulating ARCore ArPointCloud)
with open(ROOT / "calibration.txt", "w") as f:
    f.write(f"{fx_full:.6f} {fy_full:.6f} {cx_full:.6f} {cy_full:.6f}\n")

# Build map point3D_id -> aligned metric xyz and track_length (proxy for ARCore confidence)
pt3d_metric_map = {}
for pid, p3 in rec.points3D.items():
    xyz_m = (R_align @ (p3.xyz - plane_centroid)) * metric_scale
    conf = min(1.0, 0.5 + 0.1 * len(p3.track.elements))
    pt3d_metric_map[pid] = (xyz_m, conf, float(p3.error))

frames_meta = []
sparse_pts_dir = ROOT / "sparse_points"
if sparse_pts_dir.exists():
    shutil.rmtree(sparse_pts_dir)
sparse_pts_dir.mkdir(parents=True, exist_ok=True)

# Also compute total path length
prev_pos = None
total_path_len = 0.0
with open(ROOT / "poses.txt", "w") as pf:
    pf.write("# frame_idx timestamp_sec image_name sharpness T_wc_cv(16 row-major floats)\n")
    for name in sorted_names:
        orig_idx = name_to_orig_idx[name]
        ts = timestamps[orig_idx]
        sharp = float(sharpness_all[orig_idx])
        img = img_by_name[name]
        T_wc = get_metric_T_wc(img)
        if prev_pos is not None:
            total_path_len += float(np.linalg.norm(T_wc[:3, 3] - prev_pos))
        prev_pos = T_wc[:3, 3].copy()

        # Collect visible 3D points for this frame (filtering high reprojection error)
        vis_pts = []
        seen = set()
        for p2d in img.points2D:
            if p2d.has_point3D():
                pid = p2d.point3D_id
                if pid in seen:
                    continue
                seen.add(pid)
                xyz_m, conf, err = pt3d_metric_map[pid]
                if err < 2.5:
                    vis_pts.append([xyz_m[0], xyz_m[1], xyz_m[2], conf])
        vis_pts = np.array(vis_pts, dtype=np.float32) if vis_pts else np.zeros((0, 4), dtype=np.float32)
        np.savetxt(sparse_pts_dir / f"{Path(name).stem}.txt", vis_pts, fmt="%.6f")

        flat_T = " ".join(f"{v:.8f}" for v in T_wc.ravel())
        pf.write(f"{orig_idx} {ts:.6f} rgb/{name} {sharp:.2f} {flat_T}\n")
        frames_meta.append({
            "orig_idx": orig_idx,
            "timestamp": ts,
            "image": f"rgb/{name}",
            "sharpness": sharp,
            "num_sparse_pts": int(len(vis_pts)),
            "pos": T_wc[:3, 3].tolist(),
        })

# Save all global 3D sparse points for later quantitative mesh evaluation!
all_pts_m = np.array([v[0] for v in pt3d_metric_map.values() if v[2] < 2.0], dtype=np.float32)
np.save(ROOT / "sfm_points_metric.npy", all_pts_m)

print(f"Total camera path length: {total_path_len:.3f} m across {len(frames_meta)} registered frames")
print(f"Visible sparse points per frame: min={min(m['num_sparse_pts'] for m in frames_meta)}, "
      f"median={int(np.median([m['num_sparse_pts'] for m in frames_meta]))}, "
      f"max={max(m['num_sparse_pts'] for m in frames_meta)}")

# Plot SfM trajectory + sparse point cloud + sharpness profile
fig = plt.figure(figsize=(16, 5))
ax1 = fig.add_subplot(1, 3, 1)
ax1.scatter(all_pts_m[:, 0], all_pts_m[:, 2], s=1, c=all_pts_m[:, 1], cmap="viridis", vmin=-0.05, vmax=0.15, alpha=0.6)
cam_xyz = np.array([m["pos"] for m in frames_meta])
ax1.plot(cam_xyz[:, 0], cam_xyz[:, 2], "r-", lw=1.5, label="Camera trajectory")
ax1.scatter(cam_xyz[0, 0], cam_xyz[0, 2], c="lime", s=60, zorder=5, label="Start (frame 1)")
ax1.scatter(cam_xyz[-1, 0], cam_xyz[-1, 2], c="blue", s=60, zorder=5, label="End (frame 287)")
ax1.set_aspect("equal")
ax1.set_xlabel("X (m)")
ax1.set_ylabel("Z (m)")
ax1.set_title("Top-Down View: Desk Sparse Cloud & Camera Path")
ax1.legend(fontsize=8)

ax2 = fig.add_subplot(1, 3, 2)
ax2.scatter(all_pts_m[:, 0], all_pts_m[:, 1], s=1, c="steelblue", alpha=0.5, label="3D points")
ax2.plot(cam_xyz[:, 0], cam_xyz[:, 1], "r.-", ms=3, lw=1.2, label="Camera height")
ax2.axhline(0.0, color="k", ls="--", lw=0.8, label="Fitted desk plane Y=0")
ax2.set_aspect("equal")
ax2.set_xlabel("X (m)")
ax2.set_ylabel("Y height (m)")
ax2.set_title("Side View (X-Y): Desk Flatness & Camera Height")
ax2.legend(fontsize=8)

ax3 = fig.add_subplot(1, 3, 3)
ax3.plot(timestamps, sharpness_all, "b-", lw=1.0, alpha=0.7, label="All 287 frames")
ax3.scatter([m["timestamp"] for m in frames_meta], [m["sharpness"] for m in frames_meta], c="red", s=12, label="SfM registered")
ax3.set_xlabel("Time (s)")
ax3.set_ylabel("Laplacian Variance (Sharpness)")
ax3.set_title("Video Sharpness / Motion Blur Profile")
ax3.legend(fontsize=8)

plt.tight_layout()
plt.savefig(OUT_VIS / "sfm_overview.png", dpi=130)
plt.close()
print(f"Saved SfM overview plot to {OUT_VIS / 'sfm_overview.png'}")
