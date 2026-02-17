#!/usr/bin/env python3
"""Evaluate Gaussian models on a trajectory-independent fixed testset.

Loads the testset produced by generate_fixed_testset.py, renders each
Gaussian model at the fixed viewpoints, and reports PSNR / SSIM / LPIPS
/ DL1 / Coverage.  All models are tested on the *exact same* views,
eliminating trajectory-dependent evaluation bias.

Usage
-----
python scripts/eval_fixed_viewpoints.py \
    --testset_dir data/fixed_testset/skokloster-castle \
    --results results/baseline/ results/ours/ \
    --labels Baseline Ours \
    --max_depth 3.5
"""
import os, sys, json, argparse, numpy as np, torch, cv2
import torch.nn.functional as F
from tqdm import tqdm
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from diff_gaussian_rasterization import GaussianRasterizationSettings as Camera
from pytorch_msssim import ms_ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# ============================================================
# Rendering helpers (shared with eval_comprehensive.py)
# ============================================================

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
    """Decompose a 4x4 w2c into (quaternion_wxyz, translation) as torch tensors."""
    R = w2c_np[:3, :3]
    t = w2c_np[:3, 3]
    r = Rotation.from_matrix(R)
    q_xyzw = r.as_quat()                          # scipy convention [x,y,z,w]
    q_wxyz = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    return (torch.tensor(q_wxyz, device='cuda').float(),
            torch.tensor(t,      device='cuda').float())


# ============================================================
# Core: render Gaussians at a w2c given as quaternion + translation
# ============================================================

def render_at_pose(params, cam_rot_quat, cam_trans, cam_settings, identity_w2c):
    """Render a Gaussian model at a specified camera pose.

    Returns: rgb (3,H,W), silhouette (H,W), depth (H,W)
    """
    cam_rot = F.normalize(cam_rot_quat, dim=0)
    R = _build_rotation(cam_rot)

    means3D = params['means3D'].detach()
    pts4 = torch.cat((means3D, torch.ones(means3D.shape[0], 1, device='cuda')), dim=1)
    w2c = torch.eye(4, device='cuda')
    w2c[:3, :3] = R
    w2c[:3, 3]  = cam_trans
    pts_cam = (w2c @ pts4.T).T[:, :3]

    unnorm_rots = params['unnorm_rotations'].detach()
    if unnorm_rots.shape[1] > 1:
        rots_cam = _quat_mult(cam_rot, F.normalize(unnorm_rots, dim=1))
    else:
        rots_cam = unnorm_rots

    # ---- rendervar ----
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

    # RGB
    rv_rgb = {**base, 'colors_precomp': params['rgb_colors']}
    rgb, _, _, _ = Renderer(raster_settings=cam_settings)(**rv_rgb)

    # Depth + silhouette
    pts4_cam = torch.cat((pts_cam, torch.ones_like(pts_cam[:, :1])), dim=-1)
    depth_z = (identity_w2c @ pts4_cam.T).T[:, 2]
    dsil = torch.zeros((pts_cam.shape[0], 3), device="cuda")
    dsil[:, 0] = depth_z
    dsil[:, 1] = 1.0
    dsil[:, 2] = depth_z * depth_z
    rv_ds = {**base, 'colors_precomp': dsil}
    depth_sil, _, _, _ = Renderer(raster_settings=cam_settings)(**rv_ds)

    return rgb, depth_sil[1, :, :], depth_sil[0, :, :]


# ============================================================
# Load helpers
# ============================================================

def load_testset(testset_dir):
    with open(os.path.join(testset_dir, "testset.json")) as f:
        meta = json.load(f)
    return meta


def load_gaussian_model(result_dir):
    gs_dir = os.path.join(result_dir, 'gaussians_data')
    data = np.load(os.path.join(gs_dir, 'params.npz'))
    params = {k: torch.nn.Parameter(torch.from_numpy(data[k]).cuda().float())
              for k in data.files}
    return params, gs_dir


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description='Evaluate Gaussian models on fixed testset')
    parser.add_argument('--testset_dir', required=True)
    parser.add_argument('--results', nargs='+', required=True,
                        help='Result directories for Gaussian models')
    parser.add_argument('--labels', nargs='+', default=None)
    parser.add_argument('--max_depth', type=float, default=3.5)
    args = parser.parse_args()

    labels = args.labels or [os.path.basename(r.rstrip('/')) for r in args.results]

    # ---- Load testset ----
    meta = load_testset(args.testset_dir)
    frames = meta['frames']
    n_frames = len(frames)
    H = meta['img_res']
    W = meta['img_res']
    intr = meta['intrinsics']
    K = np.array([[intr['fx'], 0, intr['cx']],
                   [0, intr['fy'], intr['cy']],
                   [0, 0, 1]], dtype=np.float32)

    # Camera with identity viewmatrix (points are pre-transformed by w2c)
    identity = np.eye(4, dtype=np.float32)
    cam = setup_camera(W, H, K, identity)
    identity_t = torch.from_numpy(identity).cuda().float()

    print(f"\n{'='*110}")
    print(f"FIXED-VIEWPOINT EVALUATION")
    print(f"  Testset : {args.testset_dir}  ({n_frames} viewpoints)")
    print(f"  Scene   : {meta['scene_id']}")
    print(f"  Models  : {', '.join(labels)}")
    print(f"  Max depth: {args.max_depth} m")
    print(f"{'='*110}\n")

    loss_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda()
    depth_scale = 0.001  # GT depth saved as uint16 mm

    # ---- Evaluate each model ----
    all_results = {}

    for label, rdir in zip(labels, args.results):
        print(f"\n--- Evaluating: {label} ({rdir}) ---")
        if not os.path.exists(os.path.join(rdir, 'gaussians_data', 'params.npz')):
            print(f"  SKIPPED (params.npz not found)")
            continue

        params, gs_dir = load_gaussian_model(rdir)
        n_gauss = params['means3D'].shape[0]

        psnr_l, ssim_l, lpips_l, dl1_l, cov_l = [], [], [], [], []

        for frame in tqdm(frames, desc=f"Eval {label}"):
            # Load GT
            rgb_path = os.path.join(args.testset_dir, frame['file_path'])
            depth_path = os.path.join(args.testset_dir, frame['depth_path'])
            gt_rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            gt_rgb_t = torch.from_numpy(gt_rgb).cuda().float().permute(2, 0, 1)
            gt_depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32) * depth_scale
            gt_depth_t = torch.from_numpy(gt_depth).cuda().float()

            # Decompose w2c
            w2c_np = np.array(frame['w2c'], dtype=np.float32)
            q, t = w2c_to_quat_trans(w2c_np)

            # Render
            rgb, sil, dep = render_at_pose(params, q, t, cam, identity_t)

            # Coverage
            mask = sil > 0.5
            cov = mask.float().mean().item()
            cov_l.append(cov)

            # PSNR
            mse = ((rgb - gt_rgb_t) ** 2).mean()
            psnr = (10 * torch.log10(1.0 / (mse + 1e-10))).item()
            psnr_l.append(psnr)

            # SSIM
            try:
                ssim_val = ms_ssim(rgb.unsqueeze(0).cpu(), gt_rgb_t.unsqueeze(0).cpu(),
                                   data_range=1.0, size_average=True).item()
            except Exception:
                ssim_val = 0.0
            ssim_l.append(ssim_val)

            # LPIPS
            lpips_val = loss_fn(
                torch.clamp(rgb.unsqueeze(0), 0, 1),
                torch.clamp(gt_rgb_t.unsqueeze(0), 0, 1)).item()
            lpips_l.append(lpips_val)

            # Depth L1
            valid = mask & (gt_depth_t > 0.01) & (gt_depth_t < args.max_depth)
            if valid.sum() > 0:
                dl1 = torch.abs(dep[valid] - gt_depth_t[valid]).mean().item()
                dl1_l.append(dl1)

        res = {
            'n_gaussians': n_gauss,
            'PSNR': float(np.mean(psnr_l)),
            'SSIM': float(np.mean(ssim_l)),
            'LPIPS': float(np.mean(lpips_l)),
            'DL1_cm': float(np.mean(dl1_l) * 100) if dl1_l else -1.0,
            'Coverage': float(np.mean(cov_l)),
            'n_eval': len(psnr_l),
        }
        all_results[label] = res

    # ---- Summary table ----
    SEP = '=' * 110
    print(f"\n{SEP}")
    print(f"RESULTS — Fixed-Viewpoint Evaluation ({meta['scene_id']}, {n_frames} views)")
    print(SEP)
    print(f"{'Label':25s} | {'#Gauss':>9s} | {'Cov%':>6s} | {'PSNR':>6s} | "
          f"{'SSIM':>6s} | {'LPIPS':>6s} | {'DL1cm':>6s}")
    print('-' * 110)

    for label in all_results:
        r = all_results[label]
        print(f"{label:25s} | {r['n_gaussians']:>9,} | {r['Coverage']:>5.1%} | "
              f"{r['PSNR']:>6.2f} | {r['SSIM']:>6.4f} | {r['LPIPS']:>6.4f} | "
              f"{r['DL1_cm']:>6.2f}")

    # Delta (if exactly 2 models)
    if len(all_results) == 2:
        keys = list(all_results.keys())
        a, b = all_results[keys[0]], all_results[keys[1]]
        print(f"\n  Delta ({keys[1]} - {keys[0]}):")
        for m in ['PSNR', 'SSIM', 'Coverage']:
            d = b[m] - a[m]
            print(f"    {m:12s}: {d:+.4f}")
        if a['DL1_cm'] > 0 and b['DL1_cm'] > 0:
            print(f"    {'DL1_cm':12s}: {b['DL1_cm'] - a['DL1_cm']:+.2f}")

    # ---- Save ----
    outdir = os.path.join(args.testset_dir, 'eval_results')
    os.makedirs(outdir, exist_ok=True)
    for label in all_results:
        safe = label.replace(' ', '_').replace('/', '_')
        with open(os.path.join(outdir, f'{safe}.json'), 'w') as f:
            json.dump(all_results[label], f, indent=2)
    # Also save a combined file
    combined = {
        'scene_id': meta['scene_id'],
        'n_views': n_frames,
        'max_depth': args.max_depth,
        'results': all_results,
    }
    with open(os.path.join(outdir, 'combined.json'), 'w') as f:
        json.dump(combined, f, indent=2)
    print(f"\nSaved to {outdir}/")


if __name__ == '__main__':
    main()
