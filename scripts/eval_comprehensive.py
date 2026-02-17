#!/usr/bin/env python3
"""Comprehensive evaluation: ActiveSplat full coverage + LiDAR advantage metrics.
Standalone - no ROS dependency."""
import os, sys, json, argparse, numpy as np, torch, cv2
from collections import Counter
from tqdm import tqdm

# Only import what we need without triggering ROS
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from diff_gaussian_rasterization import GaussianRasterizer as Renderer
from pytorch_msssim import ms_ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# ============================================================
# Inlined from SplaTAM (avoid ROS imports)
# ============================================================
from diff_gaussian_rasterization import GaussianRasterizationSettings as Camera

def setup_camera(w, h, k, w2c, near=0.01, far=100):
    fx, fy, cx, cy = k[0][0], k[1][1], k[0][2], k[1][2]
    w2c = torch.tensor(w2c).cuda().float()
    cam_center = torch.inverse(w2c)[:3, 3]
    w2c = w2c.unsqueeze(0).transpose(1, 2)
    opengl_proj = torch.tensor([[2*fx/w, 0.0, -(w - 2*cx)/w, 0.0],
                                [0.0, 2*fy/h, -(h - 2*cy)/h, 0.0],
                                [0.0, 0.0, far/(far-near), -(far*near)/(far-near)],
                                [0.0, 0.0, 1.0, 0.0]]).cuda().float().unsqueeze(0).transpose(1, 2)
    full_proj = w2c.bmm(opengl_proj)
    cam = Camera(
        image_height=h, image_width=w,
        tanfovx=w/(2*fx), tanfovy=h/(2*fy),
        bg=torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda"),
        scale_modifier=1.0, viewmatrix=w2c, projmatrix=full_proj,
        sh_degree=0, campos=cam_center, prefiltered=False, debug=False)
    return cam

def calc_psnr(img1, img2):
    mse = ((img1 - img2) ** 2).mean()
    return 10 * torch.log10(1.0 / (mse + 1e-10))

def _build_rotation(q):
    """Quaternion (w,x,y,z) -> 3x3 rotation matrix.  Accepts shape (4,)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack([
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)
    ]).reshape(3, 3)

def _quat_mult(q1, q2):
    """Hamilton product of two quaternion tensors (w,x,y,z).
    q1: (4,) or (1,4),  q2: (N,4)  →  (N,4)"""
    if q1.dim() == 1:
        q1 = q1.unsqueeze(0)
    w1, x1, y1, z1 = q1[:, 0:1], q1[:, 1:2], q1[:, 2:3], q1[:, 3:4]
    w2, x2, y2, z2 = q2[:, 0:1], q2[:, 1:2], q2[:, 2:3], q2[:, 3:4]
    return torch.cat([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2], dim=-1)

def transform_to_frame(params, time_idx):
    """Transform Gaussians to a specific frame's coordinate system.
    Matches the *actual* SplaTAM transform_to_frame — transforms both
    positions AND rotations (important for anisotropic Gaussians).

    Returns (transformed_means3D, transformed_unnorm_rotations).
    """
    cam_rot_raw = params['cam_unnorm_rots'][0, :, time_idx].detach()  # (4,)
    cam_tran = params['cam_trans'][0, :, time_idx].detach()            # (3,)
    cam_rot = torch.nn.functional.normalize(cam_rot_raw, dim=0)
    R = _build_rotation(cam_rot)

    means3D = params['means3D'].detach()
    pts_ones = torch.ones(means3D.shape[0], 1, device='cuda')
    pts4 = torch.cat((means3D, pts_ones), dim=1)
    rel_w2c = torch.eye(4, device='cuda')
    rel_w2c[:3, :3] = R
    rel_w2c[:3, 3] = cam_tran
    transformed_pts = (rel_w2c @ pts4.T).T[:, :3]

    # Transform rotations for anisotropic Gaussians
    unnorm_rots = params['unnorm_rotations'].detach()
    if unnorm_rots.shape[1] > 1:  # anisotropic needs rotation transform
        norm_rots = torch.nn.functional.normalize(unnorm_rots, dim=1)
        transformed_rots = _quat_mult(cam_rot, norm_rots)
    else:
        transformed_rots = unnorm_rots

    return transformed_pts, transformed_rots

def make_rendervar(params, transformed_pts, transformed_rots):
    """Build rendervar dict, tiling isotropic scales to 3D if needed."""
    log_scales = params['log_scales']
    if log_scales.shape[-1] == 1:
        log_scales = torch.tile(log_scales, (1, 3))
    return {
        'means3D': transformed_pts,
        'colors_precomp': params['rgb_colors'],
        'rotations': torch.nn.functional.normalize(transformed_rots),
        'opacities': torch.sigmoid(params['logit_opacities']),
        'scales': torch.exp(log_scales),
        'means2D': torch.zeros_like(transformed_pts, requires_grad=True, device="cuda")
    }

def make_depth_rendervar(params, transformed_pts, transformed_rots, w2c):
    """Build rendervar for depth+silhouette rendering.
    Matches SplaTAM's get_depth_and_silhouette exactly."""
    log_scales = params['log_scales']
    if log_scales.shape[-1] == 1:
        log_scales = torch.tile(log_scales, (1, 3))
    # Compute per-Gaussian depth in camera frame
    pts4 = torch.cat((transformed_pts, torch.ones_like(transformed_pts[:, :1])), dim=-1)
    pts_in_cam = (w2c @ pts4.T).T
    depth_z = pts_in_cam[:, 2]
    # depth + silhouette + depth^2  (channel layout matches SplaTAM)
    dsil_colors = torch.zeros((transformed_pts.shape[0], 3), device="cuda")
    dsil_colors[:, 0] = depth_z
    dsil_colors[:, 1] = 1.0
    dsil_colors[:, 2] = depth_z * depth_z
    return {
        'means3D': transformed_pts,
        'colors_precomp': dsil_colors,
        'rotations': torch.nn.functional.normalize(transformed_rots),
        'opacities': torch.sigmoid(params['logit_opacities']),
        'scales': torch.exp(log_scales),
        'means2D': torch.zeros_like(transformed_pts, requires_grad=True, device="cuda")
    }

# ============================================================
# Evaluation functions
# ============================================================
def load_experiment(result_dir):
    gs_dir = os.path.join(result_dir, 'gaussians_data')
    data = np.load(os.path.join(gs_dir, 'params.npz'))
    params = {k: torch.nn.Parameter(torch.from_numpy(data[k]).cuda().float()) for k in data.files}
    with open(os.path.join(gs_dir, 'transforms.json')) as f:
        tf = json.load(f)
    first_w2c = torch.from_numpy(data['w2c']).cuda().float()
    return params, tf, first_w2c, gs_dir

def eval_rendering(params, tf, first_w2c, gs_dir, n_eval=50, label='', max_depth=0.0):
    n_frames = len(tf['frames'])
    frame0 = tf['frames'][0]
    H, W = frame0['h'], frame0['w']
    intrinsics = np.array([[frame0['fl_x'],0,frame0['cx']],
                           [0,frame0['fl_y'],frame0['cy']],[0,0,1]], dtype=np.float32)
    cam = setup_camera(W, H, intrinsics, first_w2c.cpu().numpy())
    
    loss_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex', normalize=True).cuda()
    eval_idx = list(range(0, n_frames, max(1, n_frames // n_eval)))
    
    # GT depth is saved as (depth_meters * 1000).astype(uint16) — millimetres.
    # Reading back: uint16 * 0.001 = metres.
    depth_scale = 0.001
    
    psnr_l, ssim_l, lpips_l, depth_l1_l, cov_l = [], [], [], [], []
    psnr_textured, psnr_textureless, psnr_far = [], [], []
    dl1_textured, dl1_textureless, dl1_far = [], [], []
    
    diag_printed = False

    for idx in tqdm(eval_idx, desc=f"Eval {label}"):
        frame = tf['frames'][idx]
        rgb_path = os.path.join(gs_dir, frame['file_path'])
        depth_path = os.path.join(gs_dir, frame['depth_path'])
        if not os.path.exists(rgb_path): continue
        
        gt_rgb = cv2.imread(rgb_path)
        gt_rgb = cv2.cvtColor(gt_rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        gt_depth_raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(np.float32)
        gt_depth = gt_depth_raw * depth_scale
        
        gt_rgb_t = torch.from_numpy(gt_rgb).cuda().float().permute(2,0,1)
        gt_depth_t = torch.from_numpy(gt_depth).cuda().float().unsqueeze(0)
        
        # --- Transform Gaussians (positions + rotations) ---
        transformed_pts, transformed_rots = transform_to_frame(params, idx)

        # --- Render RGB ---
        rendervar = make_rendervar(params, transformed_pts, transformed_rots)
        im, _, _, _ = Renderer(raster_settings=cam)(**rendervar)
        
        # --- Render depth + silhouette ---
        depth_rendervar = make_depth_rendervar(params, transformed_pts, transformed_rots, first_w2c)
        depth_sil, _, _, _ = Renderer(raster_settings=cam)(**depth_rendervar)
        rendered_depth = depth_sil[0,:,:].unsqueeze(0)
        silhouette = depth_sil[1,:,:]
        
        mask = silhouette > 0.5
        cov_l.append(mask.float().mean().item())

        # --- Valid depth mask for DL1 ---
        # gt_depth > min_depth:  exclude invalid (zero) pixels
        # gt_depth < max_depth:  exclude saturated sensor readings at depth_max boundary
        #                        (e.g. baseline_gt clips at 10m → rendered can exceed → inflated L1)
        # This also ensures a FAIR comparison across configs that save different GT depth ranges
        # (baseline_gt saves 0-10m, baseline_real saves 0-3.5m with zeros beyond).
        min_eval_depth = 0.01
        if max_depth > 0:
            # User-specified cap — compare all configs over the same depth range
            valid_depth = (gt_depth_t > min_eval_depth) & (gt_depth_t < max_depth) & mask.unsqueeze(0)
        else:
            # Auto: exclude saturated values (within 1% of per-frame max)
            gt_max = gt_depth_t.max().item()
            upper = gt_max * 0.99 if gt_max > 1.0 else 1e6
            valid_depth = (gt_depth_t > min_eval_depth) & (gt_depth_t < upper) & mask.unsqueeze(0)

        # --- Diagnostics (first frame only) ---
        if not diag_printed:
            diag_printed = True
            print(f"\n  [DIAG {label}] frame {idx}, max_depth={'auto' if max_depth<=0 else f'{max_depth}m'}")
            print(f"    GT depth raw: dtype={gt_depth_raw.dtype}, range=[{gt_depth_raw.min():.1f}, {gt_depth_raw.max():.1f}]")
            print(f"    GT depth (m): range=[{gt_depth_t.min():.4f}, {gt_depth_t.max():.4f}]")
            print(f"    depth_sil shape: {depth_sil.shape}")
            for ch in range(min(depth_sil.shape[0], 3)):
                print(f"    depth_sil[{ch}] range: [{depth_sil[ch].min():.4f}, {depth_sil[ch].max():.4f}]")
            rd_valid = rendered_depth[valid_depth]
            gt_valid = gt_depth_t[valid_depth]
            if rd_valid.numel() > 0:
                print(f"    rendered depth (valid): range=[{rd_valid.min():.4f}, {rd_valid.max():.4f}], mean={rd_valid.mean():.4f}")
                print(f"    GT depth      (valid): range=[{gt_valid.min():.4f}, {gt_valid.max():.4f}], mean={gt_valid.mean():.4f}")
                print(f"    L1 (this frame): {torch.abs(rd_valid - gt_valid).mean().item()*100:.2f} cm")
                print(f"    silhouette > 0.5 coverage: {mask.float().mean().item()*100:.1f}%")
                print(f"    valid_depth pixels: {rd_valid.numel()} / {gt_depth_t.numel()}")
            print()

        # PSNR
        psnr = calc_psnr(im, gt_rgb_t).item()
        psnr_l.append(psnr)
        
        # SSIM
        try:
            ssim_val = ms_ssim(im.unsqueeze(0).cpu(), gt_rgb_t.unsqueeze(0).cpu(),
                              data_range=1.0, size_average=True).item()
        except:
            ssim_val = 0.0
        ssim_l.append(ssim_val)
        
        # LPIPS
        lpips_val = loss_fn(torch.clamp(im.unsqueeze(0),0,1),
                           torch.clamp(gt_rgb_t.unsqueeze(0),0,1)).item()
        lpips_l.append(lpips_val)
        
        # Depth L1
        if valid_depth.sum() > 0:
            dl1 = torch.abs(rendered_depth - gt_depth_t)[valid_depth].mean().item()
            depth_l1_l.append(dl1)
        
        # === Zone-Based (use the same valid_depth logic) ===
        gt_gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY)
        laplacian = np.abs(cv2.Laplacian(gt_gray, cv2.CV_32F))
        texture_mask = torch.from_numpy(laplacian > 0.03).cuda()
        far_mask = gt_depth_t[0] > 3.5
        
        im_cpu = im.detach().cpu().clamp(0,1)
        gt_cpu = gt_rgb_t.cpu()
        
        # valid_depth_2d: same as valid_depth but squeezed to 2D for zone masks
        valid_depth_2d = valid_depth[0]  # (H, W)

        # Textured
        tmask = texture_mask & mask
        if tmask.sum() > 100:
            mse_t = ((im_cpu[:,tmask.cpu()] - gt_cpu[:,tmask.cpu()])**2).mean()
            psnr_textured.append(-10*np.log10(mse_t.item()+1e-10))
            vd_t = valid_depth_2d & tmask
            if vd_t.sum() > 0:
                dl1_textured.append(torch.abs(rendered_depth[0][vd_t] - gt_depth_t[0][vd_t]).mean().item())
        
        # Textureless
        tl_mask = (~texture_mask) & mask
        if tl_mask.sum() > 100:
            mse_tl = ((im_cpu[:,tl_mask.cpu()] - gt_cpu[:,tl_mask.cpu()])**2).mean()
            psnr_textureless.append(-10*np.log10(mse_tl.item()+1e-10))
            vd_tl = valid_depth_2d & tl_mask
            if vd_tl.sum() > 0:
                dl1_textureless.append(torch.abs(rendered_depth[0][vd_tl] - gt_depth_t[0][vd_tl]).mean().item())
        
        # Far range
        far_m = far_mask & mask
        if far_m.sum() > 100:
            mse_f = ((im_cpu[:,far_m.cpu()] - gt_cpu[:,far_m.cpu()])**2).mean()
            psnr_far.append(-10*np.log10(mse_f.item()+1e-10))
            vd_f = valid_depth_2d & far_m
            if vd_f.sum() > 0:
                dl1_far.append(torch.abs(rendered_depth[0][vd_f] - gt_depth_t[0][vd_f]).mean().item())
    
    return {
        'PSNR': np.mean(psnr_l), 'SSIM': np.mean(ssim_l),
        'LPIPS': np.mean(lpips_l),
        'Depth_L1_cm': np.mean(depth_l1_l)*100 if depth_l1_l else -1,
        'Coverage': np.mean(cov_l),
        'PSNR_textured': np.mean(psnr_textured) if psnr_textured else 0,
        'PSNR_textureless': np.mean(psnr_textureless) if psnr_textureless else 0,
        'PSNR_far': np.mean(psnr_far) if psnr_far else 0,
        'DL1_textured_cm': np.mean(dl1_textured)*100 if dl1_textured else -1,
        'DL1_textureless_cm': np.mean(dl1_textureless)*100 if dl1_textureless else -1,
        'DL1_far_cm': np.mean(dl1_far)*100 if dl1_far else -1,
        'n_far_frames': len(psnr_far),
    }

def eval_exploration(result_dir, gs_dir):
    act_path = os.path.join(result_dir, 'actions.txt')
    acts = []
    if os.path.exists(act_path):
        with open(act_path) as f:
            acts = [int(l.strip()) for l in f.readlines()]
    
    with open(os.path.join(gs_dir, 'transforms.json')) as f:
        tf = json.load(f)
    positions = []
    for fr in tf['frames']:
        c2w = np.array(fr['transform_matrix']).T
        positions.append(c2w[:3, 3])
    positions = np.array(positions)
    path_len = np.sqrt(np.sum(np.diff(positions, axis=0)**2, axis=1)).sum()
    
    return {
        'path_length_m': path_len,
        'n_steps': len(acts),
        'action_dist': dict(Counter(acts)),
    }

# ============================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--results', nargs='+', required=True)
    parser.add_argument('--labels', nargs='+')
    parser.add_argument('--n_eval', type=int, default=50)
    parser.add_argument('--max_depth', type=float, default=0.0,
                        help='Max depth (m) for DL1 evaluation. 0 = auto (exclude saturated sensor values). '
                             'Set to e.g. 3.5 for fair cross-config comparison when some configs save degraded depth.')
    args = parser.parse_args()
    
    labels = args.labels or [os.path.basename(r) for r in args.results]
    
    print("\n" + "="*130)
    print("TIER 1: ActiveSplat Full Coverage")
    print("="*130)
    print(f"{'Label':25s} | {'#Gauss':>8s} | {'Cov%':>6s} | {'PSNR':>6s} | {'SSIM':>6s} | {'LPIPS':>6s} | {'DL1cm':>6s} | {'Path_m':>7s} | {'Steps':>5s}")
    print("-"*130)
    
    all_results = {}
    for label, rdir in zip(labels, args.results):
        if not os.path.exists(rdir):
            print(f"{label:25s} | NOT FOUND: {rdir}")
            continue
        params, tf, first_w2c, gs_dir = load_experiment(rdir)
        n_gauss = params['means3D'].shape[0]
        render_m = eval_rendering(params, tf, first_w2c, gs_dir, args.n_eval, label=label, max_depth=args.max_depth)
        explore_m = eval_exploration(rdir, gs_dir)
        
        print(f"{label:25s} | {n_gauss:>8,} | {render_m['Coverage']:>5.1%} | "
              f"{render_m['PSNR']:>6.2f} | {render_m['SSIM']:>6.4f} | {render_m['LPIPS']:>6.4f} | "
              f"{render_m['Depth_L1_cm']:>6.2f} | {explore_m['path_length_m']:>7.1f} | {explore_m['n_steps']:>5d}")
        
        all_results[label] = {**render_m, **explore_m, 'n_gaussians': n_gauss}
    
    print("\n" + "="*130)
    print("TIER 2: Zone-Based (LiDAR Advantage)")
    print("="*130)
    print(f"{'Label':25s} | {'PSNR_tex':>8s} | {'PSNR_notex':>10s} | {'PSNR_far':>8s} | "
          f"{'DL1_tex':>7s} | {'DL1_notex':>9s} | {'DL1_far':>7s} | {'#far':>4s}")
    print("-"*130)
    
    for label in all_results:
        m = all_results[label]
        print(f"{label:25s} | {m['PSNR_textured']:>8.2f} | {m['PSNR_textureless']:>10.2f} | "
              f"{m['PSNR_far']:>8.2f} | {m['DL1_textured_cm']:>7.2f} | "
              f"{m['DL1_textureless_cm']:>9.2f} | {m['DL1_far_cm']:>7.2f} | {m['n_far_frames']:>4d}")
    
    outdir = 'results/eval_comprehensive'
    os.makedirs(outdir, exist_ok=True)
    for label in all_results:
        with open(os.path.join(outdir, f'{label}.json'), 'w') as f:
            json.dump(all_results[label], f, indent=2, default=str)
    print(f"\nSaved to {outdir}/")
