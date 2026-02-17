#!/usr/bin/env python3
"""Generate qualitative comparison figure: Init-Only (λ=0) vs With Depth Loss (λ=0.5).

Renders RGB, Depth, and Surface Normal at selected fixed-testset viewpoints
from two Gaussian models and composes a side-by-side figure.

Usage:
    python scripts/gen_supervision_comparison.py \
        --testset_dir data/fixed_testset/skokloster-castle \
        --result_lw0  results/...castle_ours_rerun \
        --result_lw05 results/...castle_loss_on \
        --viewpoints 139 50 \
        --out figures/supervision_trap_comparison.png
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
    """Compute surface normals from a depth map via central differences."""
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
    normal_vis = (normal * 0.5 + 0.5).clamp(0, 1)
    return normal_vis


def colorize_depth(depth_np, vmin=None, vmax=None):
    """Apply turbo colormap to depth, returning (H,W,3) float in [0,1]."""
    if vmin is None:
        vmin = depth_np[depth_np > 0].min() if (depth_np > 0).any() else 0
    if vmax is None:
        vmax = depth_np.max()
    normed = np.clip((depth_np - vmin) / (vmax - vmin + 1e-8), 0, 1)
    colored = plt.cm.turbo(normed)[:, :, :3]
    colored[depth_np <= 0] = 0
    return colored


def load_model(result_dir):
    gs_dir = os.path.join(result_dir, 'gaussians_data')
    data = np.load(os.path.join(gs_dir, 'params.npz'))
    params = {k: torch.nn.Parameter(torch.from_numpy(data[k]).cuda().float())
              for k in data.files}
    return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--testset_dir', required=True)
    parser.add_argument('--result_lw0', required=True, help='Init-only (lambda=0) result dir')
    parser.add_argument('--result_lw05', required=True, help='With depth loss (lambda=0.5) result dir')
    parser.add_argument('--viewpoints', type=int, nargs='+', default=[139])
    parser.add_argument('--out', default='figures/supervision_trap_comparison.png')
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
    params_lw0 = load_model(args.result_lw0)
    params_lw05 = load_model(args.result_lw05)
    n0 = params_lw0['means3D'].shape[0]
    n5 = params_lw05['means3D'].shape[0]
    print(f"  Init-Only:       {n0:,} Gaussians")
    print(f"  With Depth Loss: {n5:,} Gaussians")

    best_vp = None
    best_diff = -1
    all_renders = {}

    for vp_idx in args.viewpoints:
        fr = frames[vp_idx]
        w2c_np = np.array(fr['w2c'], dtype=np.float32)
        q, t = w2c_to_quat_trans(w2c_np)

        gt_rgb_path = os.path.join(args.testset_dir, fr['file_path'])
        gt_depth_path = os.path.join(args.testset_dir, fr['depth_path'])
        gt_rgb = cv2.cvtColor(cv2.imread(gt_rgb_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        gt_depth = cv2.imread(gt_depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001

        with torch.no_grad():
            rgb0, sil0, dep0 = render_at_pose(params_lw0, q, t, cam, identity_t)
            rgb5, sil5, dep5 = render_at_pose(params_lw05, q, t, cam, identity_t)

        rgb0_np = rgb0.permute(1, 2, 0).cpu().numpy().clip(0, 1)
        rgb5_np = rgb5.permute(1, 2, 0).cpu().numpy().clip(0, 1)
        dep0_t = dep0.clone()
        dep5_t = dep5.clone()
        dep0_np = dep0.cpu().numpy()
        dep5_np = dep5.cpu().numpy()

        norm0 = depth_to_normal(dep0_t, fx, fy, cx, cy).cpu().numpy()
        norm5 = depth_to_normal(dep5_t, fx, fy, cx, cy).cpu().numpy()

        rgb_diff = np.abs(rgb0_np - rgb5_np).mean()
        dep_diff = np.abs(dep0_np - dep5_np).mean()
        total_diff = rgb_diff + dep_diff * 0.1
        print(f"  VP {vp_idx}: rgb_diff={rgb_diff:.4f}, depth_diff={dep_diff:.2f}m, combined={total_diff:.4f}")

        all_renders[vp_idx] = dict(
            gt_rgb=gt_rgb, gt_depth=gt_depth,
            rgb0=rgb0_np, rgb5=rgb5_np,
            dep0=dep0_np, dep5=dep5_np,
            norm0=norm0, norm5=norm5,
            sil0=sil0.cpu().numpy(), sil5=sil5.cpu().numpy(),
            diff=total_diff
        )
        if total_diff > best_diff:
            best_diff = total_diff
            best_vp = vp_idx

    print(f"\nBest viewpoint for differences: VP {best_vp} (diff={best_diff:.4f})")

    r = all_renders[best_vp]
    dmin = min(r['dep0'][r['dep0'] > 0.1].min() if (r['dep0'] > 0.1).any() else 0,
               r['dep5'][r['dep5'] > 0.1].min() if (r['dep5'] > 0.1).any() else 0,
               r['gt_depth'][r['gt_depth'] > 0].min() if (r['gt_depth'] > 0).any() else 0)
    dmax = max(r['dep0'].max(), r['dep5'].max(), r['gt_depth'].max())
    dmax = min(dmax, 10.0)

    dep0_col = colorize_depth(r['dep0'], dmin, dmax)
    dep5_col = colorize_depth(r['dep5'], dmin, dmax)
    gt_dep_col = colorize_depth(r['gt_depth'], dmin, dmax)

    fig = plt.figure(figsize=(15, 12), facecolor='white')
    gs = GridSpec(3, 3, figure=fig, wspace=0.04, hspace=0.12,
                  left=0.02, right=0.98, top=0.93, bottom=0.02)

    row_titles = ['RGB', 'Depth', 'Surface Normal']
    col_titles = ['Ground Truth', r'Ours: Init Only ($\lambda_\ell$=0)', r'With Depth Loss ($\lambda_\ell$=0.5)']

    images = [
        [r['gt_rgb'],    r['rgb0'],   r['rgb5']],
        [gt_dep_col,     dep0_col,    dep5_col],
        [np.ones_like(r['norm0']) * 0.5, r['norm0'],  r['norm5']],
    ]

    gt_norm_depth = torch.from_numpy(r['gt_depth']).cuda().float()
    gt_norm_vis = depth_to_normal(gt_norm_depth, fx, fy, cx, cy).cpu().numpy()
    images[2][0] = gt_norm_vis

    for row in range(3):
        for col in range(3):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(images[row][col])
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color('#999999')
                spine.set_linewidth(0.5)
            if row == 0:
                ax.set_title(col_titles[col], fontsize=13, fontweight='bold', pad=8)
            if col == 0:
                ax.set_ylabel(row_titles[row], fontsize=13, fontweight='bold',
                              rotation=90, labelpad=10)

    fig.suptitle(f'Castle Scene - Viewpoint {best_vp}  |  '
                 f'Init-Only: {n0:,} Gaussians  vs  Depth Loss: {n5:,} Gaussians',
                 fontsize=14, fontweight='bold', y=0.97)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"\nSaved to {args.out}")
    plt.close()

    per_pixel_diff = np.abs(r['rgb0'] - r['rgb5'])
    diff_amp = (per_pixel_diff * 5).clip(0, 1)
    diff_path = args.out.replace('.png', '_diff_rgb.png')
    fig2, axes2 = plt.subplots(1, 3, figsize=(12, 4), facecolor='white')
    axes2[0].imshow(r['rgb0'])
    axes2[0].set_title(r'Init Only ($\lambda_\ell$=0)', fontsize=11)
    axes2[1].imshow(r['rgb5'])
    axes2[1].set_title(r'Depth Loss ($\lambda_\ell$=0.5)', fontsize=11)
    axes2[2].imshow(diff_amp)
    axes2[2].set_title('|Difference| x5', fontsize=11)
    for ax in axes2:
        ax.set_xticks([]); ax.set_yticks([])
    fig2.suptitle(f'RGB Difference Map (VP {best_vp})', fontsize=13, fontweight='bold')
    fig2.tight_layout()
    fig2.savefig(diff_path, dpi=150, bbox_inches='tight', facecolor='white')
    print(f"Saved diff map to {diff_path}")
    plt.close()


if __name__ == '__main__':
    main()
