#!/usr/bin/env python3
"""Zone-based evaluation on fixed testset.

Classifies every pixel into three (overlapping) zones:
  Textured   – GT-RGB Sobel gradient magnitude > GRAD_THRESH
  Low-texture – GT-RGB Sobel gradient magnitude ≤ GRAD_THRESH
  Far         – GT depth > FAR_THRESH (m)

Reports per-zone PSNR and Depth-L1 (cm) averaged across all viewpoints.

Usage:
  python scripts/eval_zone.py \
    --testset_dir data/fixed_testset/skokloster-castle \
    --results results/baseline/ results/ours/ \
    --labels Baseline Ours \
    --max_depth 3.5
"""
import os, sys, json, argparse, cv2, numpy as np, torch
import torch.nn.functional as F
from tqdm import tqdm
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))
from eval_fixed_viewpoints import (
    setup_camera, render_at_pose, w2c_to_quat_trans, load_gaussian_model, load_testset
)

GRAD_THRESH = 20      # Sobel magnitude threshold
FAR_THRESH  = 3.0     # metres
COV_THRESH  = 0.5     # silhouette coverage threshold


def sobel_magnitude(rgb_uint8):
    """Compute Sobel gradient magnitude on the grayscale image."""
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY)
    sx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return np.sqrt(sx**2 + sy**2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--testset_dir', required=True)
    ap.add_argument('--results', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--max_depth', type=float, default=3.5)
    ap.add_argument('--grad_thresh', type=float, default=GRAD_THRESH)
    ap.add_argument('--far_thresh', type=float, default=FAR_THRESH)
    ap.add_argument('--output_dir', default=None)
    args = ap.parse_args()

    labels = args.labels or [os.path.basename(r.rstrip('/')) for r in args.results]
    meta   = load_testset(args.testset_dir)
    frames = meta['frames']
    H = W  = meta['img_res']
    intr   = meta['intrinsics']
    K = np.array([[intr['fx'],0,intr['cx']],[0,intr['fy'],intr['cy']],[0,0,1]], dtype=np.float32)
    identity = np.eye(4, dtype=np.float32)
    cam      = setup_camera(W, H, K, identity)
    id_t     = torch.from_numpy(identity).cuda().float()
    depth_sc = 0.001

    if args.output_dir is None:
        args.output_dir = os.path.join(args.testset_dir, 'zone_results')
    os.makedirs(args.output_dir, exist_ok=True)

    # ---- pre-compute GT zone masks per frame ----
    gt_data = []
    for fr in tqdm(frames, desc='Loading GT'):
        rgb_u8  = cv2.cvtColor(cv2.imread(os.path.join(args.testset_dir, fr['file_path'])),
                                cv2.COLOR_BGR2RGB)
        gt_dep  = cv2.imread(os.path.join(args.testset_dir, fr['depth_path']),
                             cv2.IMREAD_UNCHANGED).astype(np.float32) * depth_sc
        grad    = sobel_magnitude(rgb_u8)
        textured = grad > args.grad_thresh
        lowtex   = ~textured
        far      = gt_dep > args.far_thresh
        gt_data.append(dict(
            rgb  = torch.from_numpy(rgb_u8.astype(np.float32)/255.).cuda().permute(2,0,1),
            dep  = torch.from_numpy(gt_dep).cuda(),
            textured = torch.from_numpy(textured).cuda(),
            lowtex   = torch.from_numpy(lowtex).cuda(),
            far      = torch.from_numpy(far).cuda(),
        ))

    # ---- evaluate each model ----
    all_results = {}
    for label, rdir in zip(labels, args.results):
        print(f'\n--- {label} ({rdir}) ---')
        params, _ = load_gaussian_model(rdir)

        # accumulators per zone: list of (sum_sq_err, n_pix) for PSNR
        zones = ['textured', 'lowtex', 'far']
        psnr_acc  = {z: [] for z in zones}
        dl1_acc   = {z: [] for z in zones}

        for i, fr in enumerate(tqdm(frames, desc=f'Eval {label}')):
            w2c_np = np.array(fr['w2c'], dtype=np.float32)
            q, t = w2c_to_quat_trans(w2c_np)
            rgb_r, sil_r, dep_r = render_at_pose(params, q, t, cam, id_t)

            gt = gt_data[i]
            cov = sil_r > COV_THRESH            # only evaluate covered pixels

            for z in zones:
                zmask_raw = gt[z]                # zone mask from GT
                zmask = zmask_raw & cov          # intersect with model coverage

                n = zmask.sum().item()
                if n < 10:
                    continue

                # PSNR
                mse = ((rgb_r[:, zmask] - gt['rgb'][:, zmask]) ** 2).mean()
                psnr_acc[z].append(
                    (10 * torch.log10(1.0 / (mse + 1e-10))).item())

                # DL1 (only where GT depth valid)
                dep_valid = zmask & (gt['dep'] > 0.01) & (gt['dep'] < args.max_depth)
                nv = dep_valid.sum().item()
                if nv > 0:
                    dl1_acc[z].append(
                        torch.abs(dep_r[dep_valid] - gt['dep'][dep_valid]).mean().item())

        res = {}
        for z in zones:
            res[f'PSNR_{z}'] = float(np.mean(psnr_acc[z])) if psnr_acc[z] else -1
            res[f'DL1_{z}_cm'] = float(np.mean(dl1_acc[z])*100) if dl1_acc[z] else -1
        all_results[label] = res

        del params
        torch.cuda.empty_cache()

    # ---- summary table ----
    SEP = '=' * 110
    zones = ['textured', 'lowtex', 'far']
    print(f'\n{SEP}')
    print(f'ZONE-BASED RESULTS — {meta["scene_id"]} ({len(frames)} views)')
    print(f'  Grad threshold: {args.grad_thresh},  Far threshold: {args.far_thresh} m')
    print(SEP)
    hdr = f'{"Label":20s}'
    for z in zones:
        hdr += f' | PSNR_{z:>7s}  DL1_{z:>7s}'
    print(hdr)
    print('-' * 110)
    for label in all_results:
        r = all_results[label]
        row = f'{label:20s}'
        for z in zones:
            p = r[f'PSNR_{z}']
            d = r[f'DL1_{z}_cm']
            row += f' |   {p:>6.2f}       {d:>6.2f}'
        print(row)

    # Delta
    if len(all_results) == 2:
        keys = list(all_results.keys())
        a, b = all_results[keys[0]], all_results[keys[1]]
        print(f'\nDelta ({keys[1]} - {keys[0]}):')
        for z in zones:
            dp = b[f'PSNR_{z}'] - a[f'PSNR_{z}']
            dd = b[f'DL1_{z}_cm'] - a[f'DL1_{z}_cm']
            print(f'  {z:12s}: PSNR {dp:+.2f}  DL1 {dd:+.2f} cm')

    # Save
    out = {'scene': meta['scene_id'], 'n_views': len(frames),
           'grad_thresh': args.grad_thresh, 'far_thresh': args.far_thresh,
           'results': all_results}
    with open(os.path.join(args.output_dir, 'zone_results.json'), 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved to {args.output_dir}/')


if __name__ == '__main__':
    main()
