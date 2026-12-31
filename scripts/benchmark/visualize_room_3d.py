#!/usr/bin/env python3
"""Generate room-friendly static 3D renders and a standalone WebGL2 HTML viewer.

Produces inside --run-dir:
  - room_views_3d.png : 2x4 panel (top-down floorplan + 4-corner dollhouse cutaway
                        + 3 eye-level interior perspective renders)
  - viewer_3d.html    : zero-dependency offline WebGL2 interactive 3D viewer
"""

import argparse
import base64
import html
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree


def load_obj_with_colors(obj_path: Path):
    verts = []
    colors = []
    faces = []
    with open(obj_path, "r") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                if len(parts) >= 7:
                    colors.append([float(parts[4]), float(parts[5]), float(parts[6])])
                else:
                    colors.append([0.7, 0.7, 0.7])
            elif line.startswith("f "):
                parts = line.split()[1:4]
                idx = [int(p.split("/")[0]) - 1 for p in parts]
                faces.append(idx)
    return (
        np.array(verts, dtype=np.float32),
        np.clip(np.array(colors, dtype=np.float32), 0.0, 1.0),
        np.array(faces, dtype=np.int32),
    )


def load_poses(poses_path: Path):
    poses = []
    if not poses_path.exists():
        return poses
    for line in poses_path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 20:
            continue
        T_wc = np.array([float(x) for x in parts[4:20]], dtype=np.float64).reshape(4, 4)
        poses.append(T_wc)
    return poses


def orient_faces_inward(verts: np.ndarray, faces: np.ndarray, cam_positions: np.ndarray):
    """Orient triangle winding so front faces point toward the nearest camera pose."""
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0).astype(np.float64)
    centroids = (v0 + v1 + v2) / 3.0

    if len(cam_positions) > 0:
        tree = cKDTree(cam_positions)
        _, nn_idx = tree.query(centroids, k=1)
        to_cam = cam_positions[nn_idx] - centroids
        flip = np.einsum("ij,ij->i", fn, to_cam) < 0.0
        faces_out = faces.copy()
        faces_out[flip, 1], faces_out[flip, 2] = faces[flip, 2], faces[flip, 1]
        fn[flip] = -fn[flip]
    else:
        faces_out = faces.copy()

    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = (fn / np.maximum(fn_len, 1e-12)).astype(np.float32)

    # Smooth vertex normals
    vn = np.zeros_like(verts, dtype=np.float64)
    np.add.at(vn, faces_out[:, 0], fn)
    np.add.at(vn, faces_out[:, 1], fn)
    np.add.at(vn, faces_out[:, 2], fn)
    vn_len = np.linalg.norm(vn, axis=1, keepdims=True)
    vn_unit = (vn / np.maximum(vn_len, 1e-12)).astype(np.float32)
    return faces_out, fn_unit, vn_unit


def render_topdown_with_path(verts, colors, faces, cam_xyz, img_size=(800, 620)):
    w, h = img_size
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    if len(verts) == 0 or len(faces) == 0:
        return img

    center = np.median(verts, axis=0)
    p = verts - center
    x2d, y2d, zbuf = p[:, 0], -p[:, 2], p[:, 1]

    x0, x1 = np.percentile(x2d, [0.5, 99.5])
    y0, y1 = np.percentile(y2d, [0.5, 99.5])
    pad_x = max(0.10, 0.08 * (x1 - x0))
    pad_y = max(0.10, 0.08 * (y1 - y0))
    x0 -= pad_x; x1 += pad_x
    y0 -= pad_y; y1 += pad_y

    scale = min((w - 24) / max(1e-4, x1 - x0), (h - 24) / max(1e-4, y1 - y0))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    u = np.round((x2d - cx) * scale + w * 0.5).astype(np.int32)
    v = np.round(-(y2d - cy) * scale + h * 0.5).astype(np.int32)

    order = np.argsort(zbuf[faces].mean(axis=1))
    pts2d = np.stack([u, v], axis=1)
    f_pts = pts2d[faces[order]]
    f_col = np.clip(np.round(colors[faces[order]].mean(axis=1) * 255.0), 0, 255).astype(np.uint8)
    for tri, col in zip(f_pts, f_col):
        cv2.fillConvexPoly(img, tri, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_4)

    if len(cam_xyz) > 0:
        pc = cam_xyz - center
        cu = np.round((pc[:, 0] - cx) * scale + w * 0.5).astype(np.int32)
        cv_ = np.round((-pc[:, 2] - cy) * scale + h * 0.5).astype(np.int32)
        path_pts = np.stack([cu, cv_], axis=1).reshape(-1, 1, 2)
        cv2.polylines(img, [path_pts], False, (56, 189, 248), 2, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(cu[0]), int(cv_[0])), 6, (34, 197, 94), -1, lineType=cv2.LINE_AA)
        cv2.circle(img, (int(cu[-1]), int(cv_[-1])), 6, (239, 68, 68), -1, lineType=cv2.LINE_AA)
    return img


def render_dollhouse_view(verts, colors, faces, face_normals, az_deg, el_deg=38.0, img_size=(800, 620)):
    """Orthographic oblique render with room-facing backface culling so near walls vanish."""
    w, h = img_size
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    if len(verts) == 0 or len(faces) == 0:
        return img

    center = np.median(verts, axis=0)
    p = verts - center

    az = np.radians(az_deg)
    el = np.radians(el_deg)
    # View direction pointing FROM scene TO viewer camera
    view_dir_to_cam = np.array([
        np.cos(el) * np.sin(az),
        np.sin(el),
        np.cos(el) * np.cos(az),
    ], dtype=np.float32)
    view_dir_to_cam /= np.linalg.norm(view_dir_to_cam)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(world_up, view_dir_to_cam)
    right /= max(1e-6, np.linalg.norm(right))
    up = np.cross(view_dir_to_cam, right)
    up /= max(1e-6, np.linalg.norm(up))

    # Cull triangles whose room-facing normal points away from the viewer
    ndotv = face_normals @ view_dir_to_cam
    vis_mask = ndotv > 0.02
    if not np.any(vis_mask):
        return img
    vis_faces = faces[vis_mask]
    vis_normals = face_normals[vis_mask]

    x2d = p @ right
    y2d = p @ up
    zbuf = p @ view_dir_to_cam  # larger = closer to viewer

    x0, x1 = np.percentile(x2d, [0.5, 99.5])
    y0, y1 = np.percentile(y2d, [0.5, 99.5])
    pad_x = max(0.10, 0.08 * (x1 - x0))
    pad_y = max(0.10, 0.08 * (y1 - y0))
    x0 -= pad_x; x1 += pad_x
    y0 -= pad_y; y1 += pad_y

    scale = min((w - 24) / max(1e-4, x1 - x0), (h - 24) / max(1e-4, y1 - y0))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    u = np.round((x2d - cx) * scale + w * 0.5).astype(np.int32)
    v = np.round(-(y2d - cy) * scale + h * 0.5).astype(np.int32)

    light = view_dir_to_cam * 0.65 + np.array([0.2, 0.75, 0.1], dtype=np.float32)
    light /= np.linalg.norm(light)
    ndotl = np.clip(vis_normals @ light, 0.0, 1.0)
    f_col = colors[vis_faces].mean(axis=1) * (0.50 + 0.50 * ndotl[:, None])
    f_z = zbuf[vis_faces].mean(axis=1)

    order = np.argsort(f_z)  # back-to-front
    pts2d = np.stack([u, v], axis=1)
    f_pts = pts2d[vis_faces[order]]
    f_col_u8 = np.clip(np.round(f_col[order] * 255.0), 0, 255).astype(np.uint8)
    for tri, col in zip(f_pts, f_col_u8):
        cv2.fillConvexPoly(img, tri, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_4)
    return img


def render_interior_view(verts, colors, faces, face_normals, T_wc, img_size=(800, 620), hfov_deg=76.0):
    """Perspective render from inside the room using a CV camera pose."""
    w, h = img_size
    img = np.full((h, w, 3), 20, dtype=np.uint8)
    if len(verts) == 0 or len(faces) == 0:
        return img

    R_cw = T_wc[:3, :3].T.astype(np.float32)
    t_cw = (-R_cw @ T_wc[:3, 3]).astype(np.float32)

    vc = (verts @ R_cw.T) + t_cw
    vz = vc[:, 2]
    f_z_all = vz[faces]
    in_front = np.all(f_z_all > 0.15, axis=1)
    if not np.any(in_front):
        return img

    vis_faces = faces[in_front]
    vis_fz = f_z_all[in_front]
    vis_fn = face_normals[in_front]

    fx = (w * 0.5) / np.tan(np.radians(hfov_deg * 0.5))
    fy = fx
    cx, cy = w * 0.5, h * 0.5

    inv_z = 1.0 / np.maximum(vz, 1e-4)
    u_all = fx * (vc[:, 0] * inv_z) + cx
    v_all = fy * (vc[:, 1] * inv_z) + cy

    fu = u_all[vis_faces]
    fv = v_all[vis_faces]
    in_screen = (
        (fu.max(axis=1) >= 0.0) & (fu.min(axis=1) < w) &
        (fv.max(axis=1) >= 0.0) & (fv.min(axis=1) < h)
    )
    if not np.any(in_screen):
        return img

    vis_faces = vis_faces[in_screen]
    vis_fz = vis_fz[in_screen]
    vis_fn = vis_fn[in_screen]
    fu = fu[in_screen]
    fv = fv[in_screen]

    # Simple camera-space headlight + ambient
    light_w = T_wc[:3, 3].astype(np.float32)
    centroids = verts[vis_faces].mean(axis=1)
    to_cam = light_w[None, :] - centroids
    to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-6)
    ndotl = np.abs(np.einsum("ij,ij->i", vis_fn, to_cam))
    f_col = colors[vis_faces].mean(axis=1) * (0.55 + 0.45 * ndotl[:, None])

    z_mean = vis_fz.mean(axis=1)
    order = np.argsort(-z_mean)  # back-to-front (largest Z first)
    pts2d = np.stack([
        np.round(fu[order]).astype(np.int32),
        np.round(fv[order]).astype(np.int32),
    ], axis=2)
    f_col_u8 = np.clip(np.round(f_col[order] * 255.0), 0, 255).astype(np.uint8)
    for tri, col in zip(pts2d, f_col_u8):
        cv2.fillConvexPoly(img, tri, (int(col[0]), int(col[1]), int(col[2])), lineType=cv2.LINE_4)
    return img


def pick_interior_poses(poses, frac_list=(0.15, 0.50, 0.85)):
    if not poses:
        return []
    out = []
    n = len(poses)
    for f in frac_list:
        idx = int(np.clip(round(f * (n - 1)), 0, n - 1))
        T = poses[idx]
        # Build a level eye-level look direction from the camera's forward axis (+Z in CV)
        fwd = T[:3, 2].copy()
        fwd[1] = min(0.0, max(-0.25, fwd[1]))
        if np.linalg.norm(fwd[:2]) < 1e-3 and abs(fwd[2]) < 1e-3:
            fwd = np.array([0.0, 0.0, 1.0])
        fwd /= np.linalg.norm(fwd)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(world_up, fwd)
        if np.linalg.norm(right) < 1e-4:
            right = np.array([1.0, 0.0, 0.0])
        right /= np.linalg.norm(right)
        cv_down = np.cross(fwd, right)
        cv_down /= np.linalg.norm(cv_down)

        T_level = np.eye(4, dtype=np.float64)
        T_level[:3, 0] = right
        T_level[:3, 1] = cv_down
        T_level[:3, 2] = fwd
        T_level[:3, 3] = T[:3, 3]
        out.append((idx, T_level))
    return out


def b64_bytes(arr: np.ndarray) -> str:
    return base64.b64encode(arr.tobytes()).decode("ascii")


def build_webgl_viewer_html(
    label: str,
    verts: np.ndarray,
    colors: np.ndarray,
    faces: np.ndarray,
    vert_normals: np.ndarray,
    cam_xyz: np.ndarray,
    interior_presets: list,
    sfm_pts: np.ndarray,
    summary: dict,
) -> str:
    pos_f32 = np.ascontiguousarray(verts, dtype=np.float32)
    rgb_u8 = np.ascontiguousarray(np.clip(np.round(colors * 255.0), 0, 255), dtype=np.uint8)
    nrm_i8 = np.ascontiguousarray(np.clip(np.round(vert_normals * 127.0), -127, 127), dtype=np.int8)
    idx_u32 = np.ascontiguousarray(faces, dtype=np.uint32)
    path_f32 = np.ascontiguousarray(cam_xyz, dtype=np.float32) if len(cam_xyz) else np.zeros((0, 3), dtype=np.float32)

    if len(sfm_pts) > 15000:
        step = np.linspace(0, len(sfm_pts) - 1, 15000, dtype=int)
        sfm_sub = sfm_pts[step]
    else:
        sfm_sub = sfm_pts
    sfm_f32 = np.ascontiguousarray(sfm_sub, dtype=np.float32) if len(sfm_sub) else np.zeros((0, 3), dtype=np.float32)

    center = np.median(verts, axis=0).astype(float) if len(verts) else np.zeros(3)
    p_lo, p_hi = (np.percentile(verts, [2, 98], axis=0) if len(verts) else (np.zeros(3), np.ones(3)))
    span = float(np.linalg.norm(p_hi - p_lo))
    y_lo, y_hi = float(p_lo[1]), float(p_hi[1])

    presets_json = []
    for i, (_idx, T) in enumerate(interior_presets):
        eye = T[:3, 3]
        fwd = T[:3, 2]
        tgt = eye + fwd * 2.0
        presets_json.append({
            "name": f"Interior {i + 1}",
            "pos": [round(float(v), 4) for v in eye],
            "target": [round(float(v), 4) for v in tgt],
        })

    stats_parts = []
    if summary:
        stats_parts.append(f"{summary.get('verts', len(verts)):,} verts")
        stats_parts.append(f"{summary.get('tris', len(faces)):,} tris")
        if summary.get("area_m2") is not None:
            stats_parts.append(f"{summary['area_m2']:.2f} m²")
        if summary.get("sfm_to_mesh_med_mm") is not None:
            stats_parts.append(f"SfM→Mesh {summary['sfm_to_mesh_med_mm']:.1f} mm")
        if summary.get("fscore_30mm_pct") is not None:
            stats_parts.append(f"F@30 {summary['fscore_30mm_pct']:.1f}%")
        if summary.get("fscore_50mm_pct") is not None:
            stats_parts.append(f"F@50 {summary['fscore_50mm_pct']:.1f}%")
    else:
        stats_parts.append(f"{len(verts):,} verts")
        stats_parts.append(f"{len(faces):,} tris")
    stats_str = " · ".join(stats_parts)

    meta = {
        "center": [round(float(x), 4) for x in center],
        "radius": round(max(1.0, span * 0.5), 4),
        "yLo": round(y_lo, 4),
        "yHi": round(max(y_lo + 0.1, y_hi), 4),
        "numVerts": int(len(pos_f32)),
        "numIndices": int(idx_u32.size),
        "numPathPts": int(len(path_f32)),
        "numSfmPts": int(len(sfm_f32)),
        "interiors": presets_json,
    }

    safe_label = html.escape(label)
    safe_stats = html.escape(stats_str)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>PocketScan 3D Viewer — {safe_label}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ background: #0f1115; color: #e6edf3; font-family: system-ui, -apple-system, sans-serif; overflow: hidden; }}
  canvas {{ display: block; width: 100vw; height: 100vh; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  #hud {{
    position: fixed; top: 12px; left: 12px; z-index: 10;
    background: rgba(18, 22, 28, 0.88); backdrop-filter: blur(8px);
    border: 1px solid #30363d; border-radius: 10px; padding: 12px 14px;
    max-width: 340px; font-size: 12px; line-height: 1.45;
  }}
  #hud h1 {{ font-size: 14px; font-weight: 600; margin-bottom: 2px; color: #f0f6fc; }}
  #stats {{ color: #8b949e; margin-bottom: 10px; font-size: 11px; }}
  .row {{ display: flex; flex-wrap: wrap; gap: 5px; margin-bottom: 8px; align-items: center; }}
  .label {{ color: #8b949e; font-size: 11px; width: 100%; margin-bottom: 2px; }}
  button, select {{
    background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px;
    padding: 4px 8px; font-size: 11px; cursor: pointer;
  }}
  button:hover {{ background: #30363d; }}
  button.active {{ background: #1f6feb; border-color: #388bfd; color: #fff; }}
  label.chk {{ display: inline-flex; align-items: center; gap: 5px; cursor: pointer; font-size: 11px; margin-right: 8px; }}
  #help {{ color: #7d8590; font-size: 10.5px; margin-top: 6px; }}
</style>
</head>
<body>
<canvas id="glcanvas"></canvas>
<div id="hud">
  <h1>{safe_label}</h1>
  <div id="stats">{safe_stats}</div>
  <div class="row">
    <span class="label">Shading</span>
    <button data-shade="0" class="active">RGB</button>
    <button data-shade="1">Height (Turbo)</button>
    <button data-shade="2">Normals</button>
  </div>
  <div class="row">
    <label class="chk"><input type="checkbox" id="chkCull" checked /> Dollhouse Cutaway (Backface Cull)</label>
    <label class="chk"><input type="checkbox" id="chkPath" checked /> Camera Path</label>
    <label class="chk"><input type="checkbox" id="chkSfm" /> SfM Points</label>
  </div>
  <div class="row">
    <span class="label">View Presets</span>
    <button data-view="top">Top</button>
    <button data-view="ne">NE</button>
    <button data-view="nw">NW</button>
    <button data-view="se">SE</button>
    <button data-view="sw">SW</button>
    <button data-view="i0">Interior 1</button>
    <button data-view="i1">Interior 2</button>
    <button data-view="i2">Interior 3</button>
    <button data-view="reset">Reset</button>
  </div>
  <div id="help">Drag: Orbit · Shift/Right-Drag: Pan · Wheel: Zoom · WASD/QE: Move</div>
</div>
<script>
const META = {json.dumps(meta)};
const B64_POS = "{b64_bytes(pos_f32)}";
const B64_RGB = "{b64_bytes(rgb_u8)}";
const B64_NRM = "{b64_bytes(nrm_i8)}";
const B64_IDX = "{b64_bytes(idx_u32)}";
const B64_PATH = "{b64_bytes(path_f32)}";
const B64_SFM = "{b64_bytes(sfm_f32)}";

function decodeB64(b64, TypedArr) {{
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TypedArr(bytes.buffer);
}}

const canvas = document.getElementById('glcanvas');
const gl = canvas.getContext('webgl2', {{ antialias: true }});
if (!gl) {{
  document.body.innerHTML = '<div style="padding:24px;color:#fff">WebGL2 is required for this viewer.</div>';
  throw new Error('WebGL2 not supported');
}}

function compileShader(type, src) {{
  const s = gl.createShader(type);
  gl.shaderSource(s, src);
  gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
  return s;
}}
function createProgram(vs, fs) {{
  const p = gl.createProgram();
  gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  return p;
}}

const meshVS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aCol;
layout(location=2) in vec3 aNrm;
uniform mat4 uMVP;
out vec3 vCol;
out vec3 vNrm;
out vec3 vPos;
void main() {{
  vCol = aCol;
  vNrm = aNrm;
  vPos = aPos;
  gl_Position = uMVP * vec4(aPos, 1.0);
}}`;

const meshFS = `#version 300 es
precision highp float;
in vec3 vCol;
in vec3 vNrm;
in vec3 vPos;
uniform int uShadeMode;
uniform vec3 uCamPos;
uniform float uYLo;
uniform float uYHi;
out vec4 outColor;

vec3 turbo(float x) {{
  x = clamp(x, 0.0, 1.0);
  const vec4 kRedVec4 = vec4(0.13572138, 4.61539260, -42.66032258, 132.13108234);
  const vec4 kGreenVec4 = vec4(0.09140261, 2.19418839, 4.84296658, -14.18503333);
  const vec4 kBlueVec4 = vec4(0.10667330, 12.64194608, -60.58204836, 110.36276771);
  const vec2 kRedVec2 = vec2(-152.94239396, 59.28637943);
  const vec2 kGreenVec2 = vec2(4.27729857, 2.82956604);
  const vec2 kBlueVec2 = vec2(-89.90310912, 27.34824973);
  vec4 v4 = vec4(1.0, x, x*x, x*x*x);
  vec2 v2 = v4.zw * v4.z;
  return clamp(vec3(
    dot(v4, kRedVec4) + dot(v2, kRedVec2),
    dot(v4, kGreenVec4) + dot(v2, kGreenVec2),
    dot(v4, kBlueVec4) + dot(v2, kBlueVec2)
  ), 0.0, 1.0);
}}

void main() {{
  vec3 n = normalize(vNrm);
  if (!gl_FrontFacing) n = -n;
  vec3 viewDir = normalize(uCamPos - vPos);
  float lit = 0.58 + 0.42 * max(dot(n, normalize(viewDir + vec3(0.2, 0.7, 0.1))), 0.0);
  vec3 col;
  if (uShadeMode == 0) {{
    col = vCol * lit;
  }} else if (uShadeMode == 1) {{
    float t = (vPos.y - uYLo) / max(0.05, uYHi - uYLo);
    col = turbo(t) * lit;
  }} else {{
    col = n * 0.5 + 0.5;
  }}
  outColor = vec4(col, 1.0);
}}`;

const lineVS = `#version 300 es
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
uniform float uPointSize;
void main() {{
  gl_Position = uMVP * vec4(aPos, 1.0);
  gl_PointSize = uPointSize;
}}`;

const lineFS = `#version 300 es
precision highp float;
uniform vec4 uColor;
out vec4 outColor;
void main() {{ outColor = uColor; }}`;

const meshProg = createProgram(meshVS, meshFS);
const lineProg = createProgram(lineVS, lineFS);

// Upload mesh
const vaoMesh = gl.createVertexArray();
gl.bindVertexArray(vaoMesh);

const posArr = decodeB64(B64_POS, Float32Array);
const bPos = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, bPos);
gl.bufferData(gl.ARRAY_BUFFER, posArr, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

const rgbArr = decodeB64(B64_RGB, Uint8Array);
const bRgb = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, bRgb);
gl.bufferData(gl.ARRAY_BUFFER, rgbArr, gl.STATIC_DRAW);
gl.enableVertexAttribArray(1);
gl.vertexAttribPointer(1, 3, gl.UNSIGNED_BYTE, true, 0, 0);

const nrmArr = decodeB64(B64_NRM, Int8Array);
const bNrm = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, bNrm);
gl.bufferData(gl.ARRAY_BUFFER, nrmArr, gl.STATIC_DRAW);
gl.enableVertexAttribArray(2);
gl.vertexAttribPointer(2, 3, gl.BYTE, true, 0, 0);

const idxArr = decodeB64(B64_IDX, Uint32Array);
const bIdx = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bIdx);
gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idxArr, gl.STATIC_DRAW);
gl.bindVertexArray(null);

// Upload camera path
const vaoPath = gl.createVertexArray();
gl.bindVertexArray(vaoPath);
const pathArr = decodeB64(B64_PATH, Float32Array);
const bPath = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, bPath);
gl.bufferData(gl.ARRAY_BUFFER, pathArr, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

// Upload SfM sparse points
const vaoSfm = gl.createVertexArray();
gl.bindVertexArray(vaoSfm);
const sfmArr = decodeB64(B64_SFM, Float32Array);
const bSfm = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, bSfm);
gl.bufferData(gl.ARRAY_BUFFER, sfmArr, gl.STATIC_DRAW);
gl.enableVertexAttribArray(0);
gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
gl.bindVertexArray(null);

// Minimal vec3 / mat4 helpers
const sub = (a,b) => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const add = (a,b) => [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
const scale = (a,s) => [a[0]*s, a[1]*s, a[2]*s];
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const norm = (a) => {{ const l = Math.hypot(a[0],a[1],a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; }};

function mat4Persp(fovyRad, aspect, near, far) {{
  const f = 1 / Math.tan(fovyRad / 2);
  const nf = 1 / (near - far);
  return new Float32Array([
    f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,(2*far*near)*nf,0
  ]);
}}
function mat4LookAt(eye, target, up) {{
  const z = norm(sub(eye, target));
  const x = norm(cross(up, z));
  const y = cross(z, x);
  return new Float32Array([
    x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0,
    -dot(x,eye),-dot(y,eye),-dot(z,eye),1
  ]);
}}
function mat4Mul(a, b) {{
  const o = new Float32Array(16);
  for (let c=0; c<4; c++) for (let r=0; r<4; r++) {{
    o[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
  }}
  return o;
}}

let target = META.center.slice();
let az = Math.PI * 0.25;
let el = 0.62;
let dist = META.radius * 2.2;
let shadeMode = 0;

function getEye() {{
  return [
    target[0] + dist * Math.cos(el) * Math.sin(az),
    target[1] + dist * Math.sin(el),
    target[2] + dist * Math.cos(el) * Math.cos(az),
  ];
}}

function setLook(pos, tgt) {{
  target = tgt.slice();
  const d = sub(pos, tgt);
  dist = Math.max(0.2, Math.hypot(d[0], d[1], d[2]));
  el = Math.asin(Math.max(-0.99, Math.min(0.99, d[1] / dist)));
  az = Math.atan2(d[0], d[2]);
}}

function applyPreset(v) {{
  const r = META.radius;
  const c = META.center;
  if (v === 'top') {{ target = c.slice(); az = 0; el = 1.52; dist = r * 2.3; }}
  else if (v === 'ne') {{ target = c.slice(); az = Math.PI*0.25; el = 0.64; dist = r * 2.1; }}
  else if (v === 'nw') {{ target = c.slice(); az = Math.PI*0.75; el = 0.64; dist = r * 2.1; }}
  else if (v === 'se') {{ target = c.slice(); az = Math.PI*1.75; el = 0.64; dist = r * 2.1; }}
  else if (v === 'sw') {{ target = c.slice(); az = Math.PI*1.25; el = 0.64; dist = r * 2.1; }}
  else if (v === 'reset') {{ target = c.slice(); az = Math.PI*0.25; el = 0.62; dist = r * 2.2; }}
  else if (v.startsWith('i')) {{
    const p = META.interiors[parseInt(v.slice(1), 10)];
    if (p) setLook(p.pos, p.target);
  }}
}}

let dragging = false, panning = false, lastX = 0, lastY = 0;
canvas.addEventListener('contextmenu', e => e.preventDefault());
canvas.addEventListener('mousedown', e => {{
  dragging = true;
  panning = (e.button === 2 || e.shiftKey);
  lastX = e.clientX; lastY = e.clientY;
}});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  if (panning) {{
    const eye = getEye();
    const fwd = norm(sub(target, eye));
    const right = norm(cross(fwd, [0,1,0]));
    const up = cross(right, fwd);
    const s = dist * 0.0018;
    target = add(target, add(scale(right, -dx*s), scale(up, dy*s)));
  }} else {{
    az -= dx * 0.006;
    el = Math.max(-1.53, Math.min(1.53, el + dy * 0.006));
  }}
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  dist = Math.max(0.15, Math.min(META.radius * 8, dist * Math.exp(e.deltaY * 0.0012)));
}}, {{ passive: false }});

const keys = new Set();
window.addEventListener('keydown', e => keys.add(e.key.toLowerCase()));
window.addEventListener('keyup', e => keys.delete(e.key.toLowerCase()));

document.querySelectorAll('button[data-shade]').forEach(btn => {{
  btn.addEventListener('click', () => {{
    shadeMode = parseInt(btn.dataset.shade, 10);
    document.querySelectorAll('button[data-shade]').forEach(b => b.classList.toggle('active', b === btn));
  }});
}});
document.querySelectorAll('button[data-view]').forEach(btn => {{
  btn.addEventListener('click', () => applyPreset(btn.dataset.view));
}});

const chkCull = document.getElementById('chkCull');
const chkPath = document.getElementById('chkPath');
const chkSfm = document.getElementById('chkSfm');

function resize() {{
  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(window.innerWidth * dpr);
  const h = Math.floor(window.innerHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) {{
    canvas.width = w; canvas.height = h;
    gl.viewport(0, 0, w, h);
  }}
}}

let lastT = performance.now();
function frame(now) {{
  const dt = Math.min(0.05, (now - lastT) * 0.001);
  lastT = now;

  if (keys.size > 0) {{
    const eye = getEye();
    const fwd = norm(sub(target, eye));
    const right = norm(cross(fwd, [0,1,0]));
    const sp = Math.max(0.8, dist * 0.6) * dt;
    let move = [0,0,0];
    if (keys.has('w')) move = add(move, scale(fwd, sp));
    if (keys.has('s')) move = add(move, scale(fwd, -sp));
    if (keys.has('d')) move = add(move, scale(right, sp));
    if (keys.has('a')) move = add(move, scale(right, -sp));
    if (keys.has('e')) move = add(move, [0, sp, 0]);
    if (keys.has('q')) move = add(move, [0, -sp, 0]);
    target = add(target, move);
  }}

  resize();
  gl.clearColor(0.06, 0.07, 0.09, 1.0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.DEPTH_TEST);

  const eye = getEye();
  const proj = mat4Persp(55 * Math.PI / 180, canvas.width / Math.max(1, canvas.height), 0.05, 100.0);
  const view = mat4LookAt(eye, target, [0, 1, 0]);
  const mvp = mat4Mul(proj, view);

  if (chkCull.checked) {{ gl.enable(gl.CULL_FACE); gl.cullFace(gl.BACK); }}
  else gl.disable(gl.CULL_FACE);

  gl.useProgram(meshProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(meshProg, 'uMVP'), false, mvp);
  gl.uniform1i(gl.getUniformLocation(meshProg, 'uShadeMode'), shadeMode);
  gl.uniform3fv(gl.getUniformLocation(meshProg, 'uCamPos'), eye);
  gl.uniform1f(gl.getUniformLocation(meshProg, 'uYLo'), META.yLo);
  gl.uniform1f(gl.getUniformLocation(meshProg, 'uYHi'), META.yHi);
  gl.bindVertexArray(vaoMesh);
  gl.drawElements(gl.TRIANGLES, META.numIndices, gl.UNSIGNED_INT, 0);

  gl.disable(gl.CULL_FACE);
  gl.useProgram(lineProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg, 'uMVP'), false, mvp);

  if (chkPath.checked && META.numPathPts > 1) {{
    gl.uniform1f(gl.getUniformLocation(lineProg, 'uPointSize'), 4.0);
    gl.uniform4f(gl.getUniformLocation(lineProg, 'uColor'), 0.22, 0.74, 0.97, 1.0);
    gl.bindVertexArray(vaoPath);
    gl.drawArrays(gl.LINE_STRIP, 0, META.numPathPts);
  }}
  if (chkSfm.checked && META.numSfmPts > 0) {{
    gl.uniform1f(gl.getUniformLocation(lineProg, 'uPointSize'), 2.5);
    gl.uniform4f(gl.getUniformLocation(lineProg, 'uColor'), 0.98, 0.80, 0.08, 0.85);
    gl.bindVertexArray(vaoSfm);
    gl.drawArrays(gl.POINTS, 0, META.numSfmPts);
  }}

  requestAnimationFrame(frame);
}}
requestAnimationFrame(frame);
</script>
</body>
</html>
"""


def visualize_room(run_dir: Path, data_dir: Path, label: str) -> None:
    obj_path = run_dir / "model.obj"
    if not obj_path.exists():
        raise FileNotFoundError(f"Missing {obj_path}")

    verts, colors, faces = load_obj_with_colors(obj_path)
    poses = load_poses(data_dir / "poses.txt")
    cam_xyz = np.array([T[:3, 3] for T in poses], dtype=np.float32) if poses else np.zeros((0, 3), dtype=np.float32)

    sfm_path = data_dir / "sfm_points_metric.npy"
    sfm_pts = np.load(sfm_path).astype(np.float32) if sfm_path.exists() else np.zeros((0, 3), dtype=np.float32)

    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}

    faces_inward, face_normals, vert_normals = orient_faces_inward(verts, faces, cam_xyz)

    # Render 2x4 panel
    img_top = render_topdown_with_path(verts, colors, faces_inward, cam_xyz)
    img_ne = render_dollhouse_view(verts, colors, faces_inward, face_normals, az_deg=45.0, el_deg=38.0)
    img_nw = render_dollhouse_view(verts, colors, faces_inward, face_normals, az_deg=135.0, el_deg=38.0)
    img_se = render_dollhouse_view(verts, colors, faces_inward, face_normals, az_deg=315.0, el_deg=38.0)
    img_sw = render_dollhouse_view(verts, colors, faces_inward, face_normals, az_deg=225.0, el_deg=38.0)

    interior_presets = pick_interior_poses(poses, (0.15, 0.50, 0.85))
    interior_imgs = [
        render_interior_view(verts, colors, faces_inward, face_normals, T, hfov_deg=76.0)
        for _idx, T in interior_presets
    ]
    while len(interior_imgs) < 3:
        interior_imgs.append(np.full((620, 800, 3), 20, dtype=np.uint8))

    panels = [
        (img_top, "Top-Down Floorplan + Camera Path"),
        (img_ne, "Dollhouse Cutaway NE (az=45°)"),
        (img_nw, "Dollhouse Cutaway NW (az=135°)"),
        (img_sw, "Dollhouse Cutaway SW (az=225°)"),
        (img_se, "Dollhouse Cutaway SE (az=315°)"),
        (interior_imgs[0], f"Interior View 1 (pose #{interior_presets[0][0] if len(interior_presets) > 0 else '-'})"),
        (interior_imgs[1], f"Interior View 2 (pose #{interior_presets[1][0] if len(interior_presets) > 1 else '-'})"),
        (interior_imgs[2], f"Interior View 3 (pose #{interior_presets[2][0] if len(interior_presets) > 2 else '-'})"),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(24, 10.5), facecolor="#121417")
    fig.suptitle(
        f"{label} — 3D Room Reconstruction ({len(verts):,} verts, {len(faces):,} tris, "
        f"area={summary.get('area_m2', '?')} m², F@30={summary.get('fscore_30mm_pct', '?')}%, "
        f"F@50={summary.get('fscore_50mm_pct', '?')}%)",
        color="#f0f6fc",
        fontsize=15,
        fontweight="bold",
        y=0.98,
    )
    for ax, (im, title) in zip(axes.ravel(), panels):
        ax.imshow(im)
        ax.set_title(title, color="#e6edf3", fontsize=11, pad=6)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = run_dir / "room_views_3d.png"
    plt.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved {out_png}")

    out_html = run_dir / "viewer_3d.html"
    html_text = build_webgl_viewer_html(
        label=label,
        verts=verts,
        colors=colors,
        faces=faces_inward,
        vert_normals=vert_normals,
        cam_xyz=cam_xyz,
        interior_presets=interior_presets,
        sfm_pts=sfm_pts,
        summary=summary,
    )
    out_html.write_text(html_text, encoding="utf-8")
    print(f"Saved {out_html} ({len(html_text) / (1024 * 1024):.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate room 3D views and interactive WebGL2 viewer.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--label", default="Room Reconstruction")
    args = parser.parse_args()
    visualize_room(Path(args.run_dir), Path(args.data_dir), args.label)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
