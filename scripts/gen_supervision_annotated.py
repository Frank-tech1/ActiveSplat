#!/usr/bin/env python3
"""Re-render the supervision trap comparison with red-dashed annotations.

Adds:
- Red dashed box + "Coverage gap" on lambda=0.5 RGB (right column, row 0)
- Red dashed box + "Depth artifacts" on lambda=0.5 Depth (right column, row 1)
"""
import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
    dXdu = torch.zeros_like(X); dYdu = torch.zeros_like(Y); dZdu = torch.zeros_like(Z)
    dXdu[:, 1:-1] = (X[:, 2:] - X[:, :-2]) / 2
    dYdu[:, 1:-1] = (Y[:, 2:] - Y[:, :-2]) / 2
    dZdu[:, 1:-1] = (Z[:, 2:] - Z[:, :-2]) / 2
    dXdv = torch.zeros_like(X); dYdv = torch.zeros_like(Y); dZdv = torch.zeros_like(Z)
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


def add_annotation_box(ax, x, y, w, h, label, label_pos='top',
                       color='red', lw=2, fontsize=10):
    """Draw a dashed rectangle with a text label."""
    rect = mpatches.FancyBboxPatch(
        (x, y), w, h, boxstyle="square,pad=0",
        linewidth=lw, edgecolor=color, facecolor='none',
        linestyle='--', zorder=10)
    ax.add_patch(rect)
    if label_pos == 'top':
        tx, ty = x + w / 2, y - 4
        va = 'bottom'
    elif label_pos == 'bottom':
        tx, ty = x + w / 2, y + h + 4
        va = 'top'
    elif label_pos == 'left':
        tx, ty = x - 4, y + h / 2
        va = 'center'
    else:
        tx, ty = x + w + 4, y + h / 2
        va = 'center'
    ax.text(tx, ty, label, color=color, fontsize=fontsize, fontweight='bold',
            ha='center', va=va,
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor=color, alpha=0.85),
            zorder=11)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--testset_dir', required=True)
    parser.add_argument('--result_lw0', required=True)
    parser.add_argument('--result_lw05', required=True)
    parser.add_argument('--vp', type=int, default=25)
    parser.add_argument('--out', default='figures/supervision_trap_comparison_annotated.png')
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
    params_lw0 = load_model(args.result_lw0)
    params_lw05 = load_model(args.result_lw05)
    n0 = params_lw0['means3D'].shape[0]
    n5 = params_lw05['means3D'].shape[0]
    print(f"  Init-Only (lw=0):       {n0:,} Gaussians")
    print(f"  With Depth Loss (lw=0.5): {n5:,} Gaussians")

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
        rgb0, sil0, dep0 = render_at_pose(params_lw0, q, t, cam, identity_t)
        rgb5, sil5, dep5 = render_at_pose(params_lw05, q, t, cam, identity_t)

    rgb0_np = rgb0.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    rgb5_np = rgb5.permute(1, 2, 0).cpu().numpy().clip(0, 1)
    dep0_np = dep0.cpu().numpy()
    dep5_np = dep5.cpu().numpy()
    sil5_np = sil5.cpu().numpy()

    norm0 = depth_to_normal(dep0, fx, fy, cx, cy).cpu().numpy()
    norm5 = depth_to_normal(dep5, fx, fy, cx, cy).cpu().numpy()
    gt_norm = depth_to_normal(
        torch.from_numpy(gt_depth).cuda().float(), fx, fy, cx, cy).cpu().numpy()

    dmin = min(
        dep0_np[dep0_np > 0.1].min() if (dep0_np > 0.1).any() else 0,
        dep5_np[dep5_np > 0.1].min() if (dep5_np > 0.1).any() else 0,
        gt_depth[gt_depth > 0].min() if (gt_depth > 0).any() else 0)
    dmax = min(max(dep0_np.max(), dep5_np.max(), gt_depth.max()), 10.0)

    dep0_col = colorize_depth(dep0_np, dmin, dmax)
    dep5_col = colorize_depth(dep5_np, dmin, dmax)
    gt_dep_col = colorize_depth(gt_depth, dmin, dmax)

    # --- Detect annotation regions automatically ---
    # Coverage gap: large black region in lambda=0.5 RGB
    rgb5_gray = rgb5_np.mean(axis=2)
    black_mask = (rgb5_gray < 0.05) & (sil5_np < 0.3)
    # Find bounding box of the largest connected black region
    black_u8 = (black_mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(black_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    gap_box = None
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 100:
            bx, by, bw, bh = cv2.boundingRect(largest)
            pad = 5
            gap_box = (max(0, bx - pad), max(0, by - pad),
                       min(bw + 2*pad, W - bx + pad), min(bh + 2*pad, H - by + pad))
    print(f"  Coverage gap box: {gap_box}")

    # Depth artifacts: blob region in lambda=0.5 depth with extreme deviation
    dep_diff = np.abs(dep5_np - dep0_np)
    artifact_mask = (dep_diff > 1.5) & (dep5_np > 0.1)
    art_u8 = (artifact_mask.astype(np.uint8) * 255)
    contours_d, _ = cv2.findContours(art_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    art_box = None
    if contours_d:
        largest_d = max(contours_d, key=cv2.contourArea)
        if cv2.contourArea(largest_d) > 50:
            bx, by, bw, bh = cv2.boundingRect(largest_d)
            pad = 8
            art_box = (max(0, bx - pad), max(0, by - pad),
                       min(bw + 2*pad, W - bx + pad), min(bh + 2*pad, H - by + pad))
    print(f"  Depth artifact box: {art_box}")

    # --- Compose figure ---
    fig = plt.figure(figsize=(15, 13), facecolor='white')
    gs = GridSpec(3, 3, figure=fig, wspace=0.03, hspace=0.08,
                  left=0.06, right=0.98, top=0.92, bottom=0.01)

    row_labels = ['RGB', 'Depth', 'Surface\nNormal']
    col_labels = [
        'Ground Truth',
        r'Ours: Init Only ($\lambda_\ell$=0)',
        r'With Depth Loss ($\lambda_\ell$=0.5)',
    ]

    images = [
        [gt_rgb,      rgb0_np,   rgb5_np],
        [gt_dep_col,  dep0_col,  dep5_col],
        [gt_norm,     norm0,     norm5],
    ]

    axes_grid = {}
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
                ax.set_title(col_labels[col], fontsize=13, fontweight='bold', pad=8)
            if col == 0:
                ax.set_ylabel(row_labels[row], fontsize=13, fontweight='bold',
                              rotation=0, labelpad=45, va='center')
            axes_grid[(row, col)] = ax

    # Annotate coverage gap on lambda=0.5 RGB (row=0, col=2)
    ax_rgb5 = axes_grid[(0, 2)]
    if gap_box:
        gx, gy, gw, gh = gap_box
        add_annotation_box(ax_rgb5, gx, gy, gw, gh,
                           'Coverage\ngap', label_pos='left',
                           color='#FF3333', lw=2.5, fontsize=11)

    # Annotate depth artifacts on lambda=0.5 Depth (row=1, col=2)
    ax_dep5 = axes_grid[(1, 2)]
    if art_box:
        ax2, ay2, aw2, ah2 = art_box
        add_annotation_box(ax_dep5, ax2, ay2, aw2, ah2,
                           'Depth\nartifacts', label_pos='left',
                           color='#FF3333', lw=2.5, fontsize=11)

    fig.suptitle(f'Supervision Trap — Castle VP {args.vp}  |  '
                 f'Init-Only: {n0:,}  vs  Depth Loss: {n5:,} Gaussians',
                 fontsize=14, fontweight='bold', y=0.96)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=args.dpi, bbox_inches='tight', facecolor='white')
    print(f"\nSaved to {args.out}  (DPI={args.dpi})")
    plt.close()


if __name__ == '__main__':
    main()
