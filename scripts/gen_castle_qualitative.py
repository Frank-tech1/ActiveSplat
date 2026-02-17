#!/usr/bin/env python3
"""Generate Castle qualitative comparison: GT vs Baseline vs Ours.

3 rows (RGB, Depth, Surface Normal) x 3 columns (GT, Baseline, Ours).
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from diff_gaussian_rasterization import GaussianRasterizationSettings as Camera


def setup_camera(w, h, k, w2c, near=0.01, far=100):
    fx, fy, cx, cy = k[0][0], k[1][1], k[0][2], k[1][2]
    w2c = torch.tensor(w2c).cuda().float()
    cam_center = torch.inverse(w2c)[:3, 3]
    w2c = w2c.unsqueeze(0).transpose(1, 2)
    opengl_proj = torch.tensor([
        [2*fx/w, 0.0,    -(w - 2*cx)/w,             0.0],
        [0.0,    2*fy/h, -(h - 2*cy)/h,             0.0],
        [0.0,    0.0,     far/(far-near), -(far*near)/(far-near)],
        [0.0,    0.0,     1.0,                       0.0],
    ]).cuda().float().unsqueeze(0).transpose(1, 2)
    full_proj = w2c.bmm(opengl_proj)
    return Camera(
        image_height=h, image_width=w,
        tanfovx=w/(2*fx), tanfovy=h/(2*fy),
        bg=torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"),
        scale_modifier=1.0, viewmatrix=w2c, projmatrix=full_proj,
        sh_degree=0, campos=cam_center, prefiltered=False, debug=False)


def _build_rotation(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y),
    ]).reshape(3, 3)


def _quat_mult(q1, q2):
    if q1.dim() == 1:
        q1 = q1.unsqueeze(0)
    w1, x1, y1, z1 = q1[:, 0:1], q1[:, 1:2], q1[:, 2:3], q1[:, 3:4]
    w2, x2, y2, z2 = q2[:, 0:1], q2[:, 1:2], q2[:, 2:3], q2[:, 3:4]
    return torch.cat([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def w2c_to_quat_trans(w2c_np):
    R = w2c_np[:3, :3]
    t = w2c_np[:3, 3]
    r = Rotation.from_matrix(R)
    q_xyzw = r.as_quat()
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    return (torch.tensor(q_wxyz, device='cuda').float(),
            torch.tensor(t, device='cuda').float())


def render_at_pose(params, cam_rot_quat, cam_trans, cam_settings, identity_w2c):
    cam_rot = F.normalize(cam_rot_quat, dim=0)
    R = _build_rotation(cam_rot)
    means3D = params['means3D'].detach()
    pts4 = torch.cat((means3D, torch.ones(means3D.shape[0], 1, device='cuda')), dim=1)
    w2c = torch.eye(4, device='cuda')
    w2c[:3, :3] = R
    w2c[:3, 3] = cam_trans
    pts_cam = (w2c @ pts4.T).T[:, :3]

    unnorm_rots = params['unnorm_rotations'].detach()
    if unnorm_rots.shape[1] > 1:
        rots_cam = _quat_mult(cam_rot, F.normalize(unnorm_rots, dim=1))
    else:
        rots_cam = unnorm_rots

    ls = params['log_scales']
    if ls.shape[-1] == 1:
        ls = torch.tile(ls, (1, 3))
    base = dict(
        means3D=pts_cam,
        rotations=F.normalize(rots_cam),
        opacities=torch.sigmoid(params['logit_opacities']),
        scales=torch.exp(ls),
        means2D=torch.zeros_like(pts_cam, requires_grad=True, device="cuda"),
    )

    rv_rgb = {**base, 'colors_precomp': params['rgb_colors']}
    rgb, _, _, _ = Renderer(raster_settings=cam_settings)(**rv_rgb)

    pts4_cam = torch.cat((pts_cam, torch.ones_like(pts_cam[:, :1])), dim=-1)
    depth_z = (identity_w2c @ pts4_cam.T).T[:, 2]
    dsil = torch.zeros((pts_cam.shape[0], 3), device="cuda")
    dsil[:, 0] = depth_z
    dsil[:, 1] = 1.0
    dsil[:, 2] = depth_z * depth_z
    rv_ds = {**base, 'colors_precomp': dsil}
    depth_sil, _, _, _ = Renderer(raster_settings=cam_settings)(**rv_ds)

    return rgb, depth_sil[1, :, :], depth_sil[0, :, :]


def depth_to_normal(depth_map, fx, fy, cx, cy):
    H, W = depth_map.shape
    u = torch.arange(W, device=depth_map.device).float()
    v = torch.arange(H, device=depth_map.device).float()
    u, v = torch.meshgrid(u, v, indexing='xy')

    Z = depth_map.clone()
    X = (u - cx) * Z / fx
    Y = (v - cy) * Z / fy

    dXdu = torch.zeros_like(X)
    dYdu = torch.zeros_like(Y)
    dZdu = torch.zeros_like(Z)
    dXdu[:, 1:-1] = (X[:, 2:] - X[:, :-2]) / 2
    dYdu[:, 1:-1] = (Y[:, 2:] - Y[:, :-2]) / 2
    dZdu[:, 1:-1] = (Z[:, 2:] - Z[:, :-2]) / 2

    dXdv = torch.zeros_like(X)
    dYdv = torch.zeros_like(Y)
    dZdv = torch.zeros_like(Z)
    dXdv[1:-1, :] = (X[2:, :] - X[:-2, :]) / 2
    dYdv[1:-1, :] = (Y[2:, :] - Y[:-2, :]) / 2
    dZdv[1:-1, :] = (Z[2:, :] - Z[:-2, :]) / 2

    du = torch.stack([dXdu, dYdu, dZdu], dim=-1)
    dv = torch.stack([dXdv, dYdv, dZdv], dim=-1)
    normal = torch.cross(du, dv, dim=-1)
    norm = normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    normal = normal / norm
    return (normal * 0.5 + 0.5).clamp(0, 1)


def colorize_depth(depth_np, vmin, vmax):
    normed = np.clip((depth_np - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colored = plt.cm.turbo(normed)[:, :, :3]
    colored[depth_np <= 0] = 0
    return colored


def load_model(result_dir):
    gs_dir = os.path.join(result_dir, 'gaussians_data')
    data = np.load(os.path.join(gs_dir, 'params.npz'))
    return {k: torch.nn.Parameter(torch.from_numpy(data[k]).cuda().float())
            for k in data.files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--testset_dir', required=True)
    parser.add_argument('--result_bl', required=True)
    parser.add_argument('--result_ours', required=True)
    parser.add_argument('--vp', type=int, default=50)
    parser.add_argument('--out', default='figures/castle_qualitative_v50_rerun.png')
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()

    with open(os.path.join(args.testset_dir, 'testset.json')) as f:
        meta = json.load(f)
    frames = meta['frames']
    H = W = meta['img_res']
    intr = meta['intrinsics']
    fx, fy, cx, cy = intr['fx'], intr['fy'], intr['cx'], intr['cy']
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

    identity = np.eye(4, dtype=np.float32)
    cam = setup_camera(W, H, K, identity)
    identity_t = torch.from_numpy(identity).cuda().float()

    print("Loading models...")
    params_bl = load_model(args.result_bl)
    params_ours = load_model(args.result_ours)
    print(f"  Baseline: {params_bl['means3D'].shape[0]:,} Gaussians")
    print(f"  Ours:     {params_ours['means3D'].shape[0]:,} Gaussians")

    fr = frames[args.vp]
    w2c_np = np.array(fr['w2c'], dtype=np.float32)
    q, t = w2c_to_quat_trans(w2c_np)

    gt_rgb = cv2.cvtColor(
        cv2.imread(os.path.join(args.testset_dir, fr['file_path'])),
        cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    gt_depth = cv2.imread(
        os.path.join(args.testset_dir, fr['depth_path']),
        cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001

    print(f"Rendering VP {args.vp}...")
    with torch.no_grad():
        rgb_bl, sil_bl, dep_bl = render_at_pose(params_bl, q, t, cam, identity_t)
        rgb_ours, sil_ours, dep_ours = render_at_pose(params_ours, q, t, cam, identity_t)

    rgb_bl_np = rgb_bl.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    rgb_ours_np = rgb_ours.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    dep_bl_np = dep_bl.cpu().numpy()
    dep_ours_np = dep_ours.cpu().numpy()

    norm_bl = depth_to_normal(dep_bl, fx, fy, cx, cy).cpu().numpy()
    norm_ours = depth_to_normal(dep_ours, fx, fy, cx, cy).cpu().numpy()
    gt_norm = depth_to_normal(
        torch.from_numpy(gt_depth).cuda().float(), fx, fy, cx, cy).cpu().numpy()

    dmin = min(
        dep_bl_np[dep_bl_np > 0.1].min() if (dep_bl_np > 0.1).any() else 0,
        dep_ours_np[dep_ours_np > 0.1].min() if (dep_ours_np > 0.1).any() else 0,
        gt_depth[gt_depth > 0].min() if (gt_depth > 0).any() else 0)
    dmax = min(
        max(dep_bl_np.max(), dep_ours_np.max(), gt_depth.max()), 10.0)

    dep_bl_col = colorize_depth(dep_bl_np, dmin, dmax)
    dep_ours_col = colorize_depth(dep_ours_np, dmin, dmax)
    gt_dep_col = colorize_depth(gt_depth, dmin, dmax)

    cov_bl = (sil_bl.cpu().numpy() > 0.5).mean()
    cov_ours = (sil_ours.cpu().numpy() > 0.5).mean()

    # --- Compose figure ---
    fig = plt.figure(figsize=(14, 13), facecolor='white')
    gs = GridSpec(3, 3, figure=fig, wspace=0.03, hspace=0.08,
                  left=0.06, right=0.98, top=0.92, bottom=0.01)

    row_labels = ['RGB', 'Depth', 'Surface\nNormal']
    col_labels = [
        'Ground Truth',
        f'Baseline (Cov {cov_bl:.1%})',
        f'Ours (Cov {cov_ours:.1%})',
    ]

    images = [
        [gt_rgb,      rgb_bl_np,   rgb_ours_np],
        [gt_dep_col,  dep_bl_col,  dep_ours_col],
        [gt_norm,     norm_bl,     norm_ours],
    ]

    for row in range(3):
        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(images[row][col])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.5)
                spine.set_color('#aaaaaa')
            if row == 0:
                ax.set_title(col_labels[col], fontsize=14, fontweight='bold', pad=8)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=14, fontweight='bold',
                              rotation=0, labelpad=40, va='center')

    fig.suptitle(f'Castle Scene — Fixed Viewpoint {args.vp}',
                 fontsize=16, fontweight='bold', y=0.96)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight', facecolor='white')
    print(f"Saved to {args.out}  (DPI={args.dpi})")
    plt.close()


if __name__ == '__main__':
    main()
