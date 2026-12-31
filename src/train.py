#!/usr/bin/env python3
"""
train.py
========
Standalone PyTorch training and evaluation script for PLiNK v2
(McDermott & Rife, "A Probabilistic Formulation of LiDAR Mapping with
Neural Radiance Fields", IEEE / arXiv:2411.01725).

Supported inputs (--data):
  1. Ray-based `.npz` file containing:
       rays_o (N, 3), rays_d (N, 3), hit_ranges (N,), hit_masks (N,)
       and optional pose_indices (N,), sensor_positions (P, 3).
  2. Directory containing legacy PLiNK `.npy` files produced by
     `generate_training_data.ipynb`:
       images.npy (P, H, W, 2), rays_o.npy (P, H, W, 3), rays_d.npy (P, H, W, 3).
  3. `--synthetic-demo` to run a fast self-contained synthetic scene with a
     semi-transparent porous surface in front of a solid wall.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from metrics import evaluate_plink_heldout
from plink_model import (
    PLiNKCoarseNet,
    PLiNKFineNet,
    compute_coarse_proposal_loss,
    compute_fine_loss,
    render_plink_fine,
    sample_pdf_piecewise,
    save_checkpoint,
    smooth_coarse_weights,
)


# ==============================================================================
# 1. Dataset Loading & Pose-Based Splitting
# ==============================================================================


def generate_synthetic_scene(
    num_poses: int = 20,
    rays_per_pose: int = 4096,
    s_min: float = 0.5,
    s_max: float = 25.0,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generates a synthetic LiDAR dataset with a solid box room + a semi-transparent
    porous screen (50% transmission) to demonstrate PLiNK's multi-return CDF learning.
    """
    rng = np.random.default_rng(seed)
    angles = np.linspace(0.0, 2.0 * np.pi, num_poses, endpoint=False)
    sensor_positions = np.stack(
        [3.0 * np.cos(angles), 3.0 * np.sin(angles), np.full(num_poses, 1.5)], axis=-1
    ).astype(np.float32)

    ro_list, rd_list, hr_list, hm_list, pid_list = [], [], [], [], []
    wall_dist = 12.0
    screen_x = 6.0  # Semi-transparent porous plane at x = 6.0

    for pid in range(num_poses):
        origin = sensor_positions[pid]
        az = rng.uniform(-np.pi, np.pi, size=rays_per_pose)
        el = rng.uniform(-np.deg2rad(15.0), np.deg2rad(18.0), size=rays_per_pose)
        dx = np.cos(el) * np.cos(az)
        dy = np.cos(el) * np.sin(az)
        dz = np.sin(el)
        rd = np.stack([dx, dy, dz], axis=-1).astype(np.float32)
        ro = np.broadcast_to(origin, rd.shape).copy()

        # Intersect with enclosing walls |x|=12, |y|=12, z=0 (ground), sky (z>0 miss)
        t_best = np.full(rays_per_pose, np.inf, dtype=np.float32)
        for axis in (0, 1):
            for bound in (-wall_dist, wall_dist):
                denom = rd[:, axis]
                valid = np.abs(denom) > 1e-6
                t = np.where(valid, (bound - ro[:, axis]) / np.where(valid, denom, 1.0), np.inf)
                t = np.where(t > s_min, t, np.inf)
                t_best = np.minimum(t_best, t)
        # Ground plane z = 0
        valid_z = rd[:, 2] < -1e-6
        t_ground = np.where(valid_z, (0.0 - ro[:, 2]) / np.where(valid_z, rd[:, 2], -1.0), np.inf)
        t_ground = np.where(t_ground > s_min, t_ground, np.inf)
        t_best = np.minimum(t_best, t_ground)

        # Porous semi-transparent plane at x = screen_x (|y| < 5, 0 < z < 4): 50% hit probability
        valid_s = np.abs(rd[:, 0]) > 1e-6
        t_scr = np.where(valid_s, (screen_x - ro[:, 0]) / np.where(valid_s, rd[:, 0], 1.0), np.inf)
        y_scr = ro[:, 1] + t_scr * rd[:, 1]
        z_scr = ro[:, 2] + t_scr * rd[:, 2]
        on_scr = (t_scr > s_min) & (t_scr < t_best) & (np.abs(y_scr) < 5.0) & (z_scr > 0.0) & (z_scr < 4.0)
        scr_hit = on_scr & (rng.random(rays_per_pose) < 0.5)
        t_best = np.where(scr_hit, t_scr, t_best)

        hit_mask = (t_best >= s_min) & (t_best <= s_max)
        hit_range = np.where(hit_mask, t_best, s_max).astype(np.float32)

        ro_list.append(ro)
        rd_list.append(rd)
        hr_list.append(hit_range)
        hm_list.append(hit_mask.astype(np.float32))
        pid_list.append(np.full(rays_per_pose, pid, dtype=np.int32))

    return {
        "rays_o": np.concatenate(ro_list, axis=0),
        "rays_d": np.concatenate(rd_list, axis=0),
        "hit_ranges": np.concatenate(hr_list, axis=0),
        "hit_masks": np.concatenate(hm_list, axis=0),
        "pose_indices": np.concatenate(pid_list, axis=0),
        "sensor_positions": sensor_positions,
    }


def load_dataset(data_path: Path, legacy_scale: float = 1.0) -> Dict[str, np.ndarray]:
    """Loads either a ray-based `.npz` file or a directory of legacy PLiNK `.npy` files."""
    if data_path.is_file() and data_path.suffix == ".npz":
        npz = np.load(data_path, allow_pickle=True)
        rays_o = npz["rays_o"].astype(np.float32)
        rays_d = npz["rays_d"].astype(np.float32)
        # Ensure unit ray directions
        norms = np.linalg.norm(rays_d, axis=-1, keepdims=True).clip(min=1e-8)
        rays_d = rays_d / norms
        hit_ranges = npz["hit_ranges"].astype(np.float32)
        hit_masks = npz["hit_masks"].astype(np.float32)
        if "pose_indices" in npz:
            pose_indices = npz["pose_indices"].astype(np.int32)
        else:
            pose_indices = np.zeros(len(rays_o), dtype=np.int32)
        sensor_positions = (
            npz["sensor_positions"].astype(np.float32)
            if "sensor_positions" in npz
            else rays_o[:: max(1, len(rays_o) // 1000)]
        )
        return {
            "rays_o": rays_o,
            "rays_d": rays_d,
            "hit_ranges": hit_ranges,
            "hit_masks": hit_masks,
            "pose_indices": pose_indices,
            "sensor_positions": sensor_positions,
        }

    if data_path.is_dir():
        images = np.load(data_path / "images.npy").astype(np.float32)
        rays_o = np.load(data_path / "rays_o.npy").astype(np.float32) * legacy_scale
        rays_d = np.load(data_path / "rays_d.npy").astype(np.float32)
        # Normalize directions
        norms = np.linalg.norm(rays_d, axis=-1, keepdims=True).clip(min=1e-8)
        rays_d = rays_d / norms

        n_patches = images.shape[0]
        rays_per_patch = int(np.prod(images.shape[1:3]))
        hit_ranges = (images[..., 0] * legacy_scale).reshape(-1)
        hit_masks = (images[..., 1] > 0.5).astype(np.float32).reshape(-1)
        rays_o_flat = rays_o.reshape(-1, 3)
        rays_d_flat = rays_d.reshape(-1, 3)
        pose_indices = np.repeat(np.arange(n_patches, dtype=np.int32), rays_per_patch)
        sensor_positions = rays_o[:, 0, 0, :]
        return {
            "rays_o": rays_o_flat,
            "rays_d": rays_d_flat,
            "hit_ranges": hit_ranges,
            "hit_masks": hit_masks,
            "pose_indices": pose_indices,
            "sensor_positions": sensor_positions,
        }

    raise FileNotFoundError(f"Unsupported data path: {data_path} (expected .npz file or legacy .npy directory)")


def split_by_poses(
    raw: Dict[str, np.ndarray],
    holdout_stride: int = 5,
    holdout_offset: int = 2,
) -> Dict[str, Any]:
    """Splits rays into disjoint train and held-out test poses."""
    pose_indices = raw["pose_indices"]
    unique_poses = np.unique(pose_indices)

    if holdout_stride > 0 and len(unique_poses) > 1:
        test_poses = set(int(p) for p in unique_poses if (int(p) % holdout_stride) == holdout_offset)
        if not test_poses:
            test_poses = {int(unique_poses[-1])}
        train_poses = set(int(p) for p in unique_poses if int(p) not in test_poses)
    else:
        test_poses = set()
        train_poses = set(int(p) for p in unique_poses)

    is_test = np.isin(pose_indices, list(test_poses)) if test_poses else np.zeros(len(pose_indices), dtype=bool)
    is_train = ~is_test

    return {
        "train": {
            "rays_o": raw["rays_o"][is_train],
            "rays_d": raw["rays_d"][is_train],
            "hit_ranges": raw["hit_ranges"][is_train],
            "hit_masks": raw["hit_masks"][is_train],
            "pose_indices": pose_indices[is_train],
            "poses": sorted(train_poses),
        },
        "test": {
            "rays_o": raw["rays_o"][is_test],
            "rays_d": raw["rays_d"][is_test],
            "hit_ranges": raw["hit_ranges"][is_test],
            "hit_masks": raw["hit_masks"][is_test],
            "pose_indices": pose_indices[is_test],
            "poses": sorted(test_poses),
        },
        "sensor_positions": raw["sensor_positions"],
    }


# ==============================================================================
# 2. Training Loop
# ==============================================================================


def train_plink(
    split: Dict[str, Any],
    s_min: float,
    s_max: float,
    total_steps: int = 30000,
    warmup_steps: int = 2000,
    batch_size: int = 4096,
    n_coarse: int = 32,
    n_fine: int = 128,
    lr_fine: float = 5e-4,
    lr_coarse: float = 5e-4,
    lam_drop: float = 0.05,
    use_compile: bool = True,
    use_amp: bool = True,
    seed: int = 42,
    log_every: int = 2000,
    device: torch.device | None = None,
) -> Tuple[PLiNKCoarseNet, PLiNKFineNet, torch.Tensor, float, float]:
    """Trains PLiNK coarse + fine networks on the training rays."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = use_amp and (device.type == "cuda")
    compile_enabled = use_compile and (device.type == "cuda")

    tr = split["train"]
    ro_np = tr["rays_o"]
    rd_np = tr["rays_d"]
    hr_np = tr["hit_ranges"]
    hm_np = tr["hit_masks"]

    # Isotropic scene normalization into [-1, 1]^3 (Manuscript Section IV-B)
    hit_sel = (hm_np > 0.5) & (hr_np >= s_min) & (hr_np <= s_max)
    hit_pts = ro_np[hit_sel] + hr_np[hit_sel, None] * rd_np[hit_sel]
    stride = max(1, len(hit_pts) // 500_000)
    pts_sub = hit_pts[::stride]
    all_pts = np.concatenate([pts_sub, split["sensor_positions"]], axis=0) if len(pts_sub) else split["sensor_positions"]
    xyz_min = all_pts.min(axis=0).astype(np.float32)
    xyz_max = all_pts.max(axis=0).astype(np.float32)
    scene_center_np = 0.5 * (xyz_min + xyz_max)
    scene_scale = float(max(0.5 * np.max(xyz_max - xyz_min) * 1.05, 1.0))
    scene_center = torch.from_numpy(scene_center_np).to(device)

    print(
        f"[PLiNK] Device: {device} | Train rays: {len(ro_np):,} (hits: {int(hit_sel.sum()):,}) | "
        f"Scene center: {np.round(scene_center_np, 2)} | Scale: {scene_scale:.2f} m",
        flush=True,
    )

    ro_dev = torch.from_numpy(ro_np).to(device)
    rd_dev = torch.from_numpy(rd_np).to(device)
    hr_dev = torch.from_numpy(hr_np).to(device)
    hm_dev = (torch.from_numpy(hm_np).to(device) > 0.5).float()
    n_train = ro_dev.shape[0]

    coarse_net = PLiNKCoarseNet(pos_freqs=10, dir_freqs=4, depth=4, width=256).to(device)
    fine_net = PLiNKFineNet(pos_freqs=15, dir_freqs=5, depth=8, width=256).to(device)

    coarse_fwd = torch.compile(coarse_net) if compile_enabled else coarse_net
    fine_fwd = torch.compile(fine_net) if compile_enabled else fine_net

    opt_fine = torch.optim.Adam(fine_net.parameters(), lr=lr_fine)
    opt_coarse = torch.optim.Adam(coarse_net.parameters(), lr=lr_coarse)
    sched_fine = torch.optim.lr_scheduler.CosineAnnealingLR(opt_fine, T_max=total_steps, eta_min=2e-5)
    sched_coarse = torch.optim.lr_scheduler.CosineAnnealingLR(opt_coarse, T_max=total_steps, eta_min=2e-5)

    base_coarse_edges = torch.linspace(s_min, s_max, n_coarse + 1, device=device)
    coarse_bin_w = (s_max - s_min) / n_coarse
    n_resample = max(1, n_fine - n_coarse)

    t0 = time.perf_counter()
    running_lc = 0.0
    running_ldrop = 0.0
    running_lcoarse = 0.0
    log_cnt = 0

    for step in range(1, total_steps + 1):
        idx = torch.randint(0, n_train, (batch_size,), device=device)
        ro = ro_dev[idx]
        rd = rd_dev[idx]
        hr = hr_dev[idx]
        hm = hm_dev[idx]

        # 1. Coarse proposal pass on stratified uniform bins
        jitter_c = torch.rand((batch_size, n_coarse), device=device) * coarse_bin_w
        z_coarse = base_coarse_edges[:-1].unsqueeze(0) + jitter_c
        pts_c = ((ro.unsqueeze(1) + rd.unsqueeze(1) * z_coarse.unsqueeze(-1)) - scene_center) / scene_scale
        dirs_c = rd.unsqueeze(1).expand(batch_size, n_coarse, 3)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            raw_c = coarse_fwd(pts_c.reshape(-1, 3), dirs_c.reshape(-1, 3))
        raw_c = raw_c.float().view(batch_size, n_coarse)
        w_c = smooth_coarse_weights(raw_c, sigma=1.0, radius=3) + 1e-4
        coarse_probs = w_c / w_c.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # 2. Sample fine points along each ray
        bin_edges = base_coarse_edges.unsqueeze(0).expand(batch_size, n_coarse + 1)
        if step <= warmup_steps:
            u_lin = (
                torch.arange(n_fine, device=device, dtype=torch.float32).unsqueeze(0)
                + torch.rand((batch_size, n_fine), device=device)
            ) / n_fine
            z_fine = s_min + u_lin * (s_max - s_min)
        else:
            with torch.no_grad():
                z_imp = sample_pdf_piecewise(bin_edges, coarse_probs.detach(), n_resample, deterministic=False)
                z_fine, _ = torch.sort(torch.cat([z_coarse, z_imp], dim=-1), dim=-1)

        # 3. Fine pass + Eq. (10) & Eq. (13) losses
        cdf, p_mass, dists_norm, ray_drop_logit = render_plink_fine(
            fine_fwd, ro, rd, z_fine, s_max, scene_center, scene_scale, use_amp=amp_enabled
        )
        loss_fine, loss_c, loss_drop = compute_fine_loss(
            z_fine, cdf, dists_norm, ray_drop_logit, hr, hm, s_min=s_min, s_max=s_max, lam_drop=lam_drop
        )

        # 4. Coarse proposal loss (Eq. 12) with stop-gradient on fine mass
        loss_coarse = compute_coarse_proposal_loss(bin_edges, z_fine, p_mass, coarse_probs)

        # 5. Joint backward pass
        opt_fine.zero_grad(set_to_none=True)
        opt_coarse.zero_grad(set_to_none=True)
        (loss_fine + loss_coarse).backward()
        torch.nn.utils.clip_grad_norm_(fine_net.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(coarse_net.parameters(), 1.0)
        opt_fine.step()
        opt_coarse.step()
        sched_fine.step()
        sched_coarse.step()

        running_lc += float(loss_c.item())
        running_ldrop += float(loss_drop.item())
        running_lcoarse += float(loss_coarse.item())
        log_cnt += 1

        if step % log_every == 0 or step == 1 or step == total_steps:
            elapsed = time.perf_counter() - t0
            steps_per_s = step / max(elapsed, 1e-6)
            eta_s = (total_steps - step) / max(steps_per_s, 1e-6)
            print(
                f"  step {step:6d}/{total_steps} | "
                f"L_C={running_lc/log_cnt:.5f} L_drop={running_ldrop/log_cnt:.4f} "
                f"L_coarse={running_lcoarse/log_cnt:.4f} | "
                f"lr={sched_fine.get_last_lr()[0]:.2e} | "
                f"{steps_per_s:.1f} it/s | elapsed {elapsed/60:.1f}m | ETA {eta_s/60:.1f}m",
                flush=True,
            )
            running_lc = 0.0
            running_ldrop = 0.0
            running_lcoarse = 0.0
            log_cnt = 0

    train_time_s = time.perf_counter() - t0
    return coarse_net, fine_net, scene_center, scene_scale, train_time_s


# ==============================================================================
# 3. CLI Entrypoint
# ==============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate PLiNK v2 (PyTorch).")
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to a ray `.npz` dataset or a directory with legacy PLiNK `.npy` files.",
    )
    parser.add_argument(
        "--synthetic-demo",
        action="store_true",
        help="Run on a built-in synthetic porous-screen + room scene to verify setup.",
    )
    parser.add_argument(
        "--legacy-scale",
        type=float,
        default=1.0,
        help="Multiplier for legacy `.npy` data (e.g., 200.0 if data was shrunk by 0.005).",
    )
    parser.add_argument("--s-min", type=float, default=0.5, help="Minimum valid LiDAR range in meters.")
    parser.add_argument("--s-max", type=float, default=50.0, help="Maximum valid LiDAR range in meters.")
    parser.add_argument("--steps", type=int, default=30000, help="Total training steps (default: 30000).")
    parser.add_argument("--warmup-steps", type=int, default=2000, help="Uniform warmup steps (default: 2000).")
    parser.add_argument("--batch-size", type=int, default=4096, help="Rays per step (default: 4096).")
    parser.add_argument("--n-coarse", type=int, default=32, help="Coarse proposal bins (default: 32).")
    parser.add_argument("--n-fine", type=int, default=128, help="Fine samples per ray (default: 128).")
    parser.add_argument("--lr", type=float, default=5e-4, help="Initial Adam learning rate (default: 5e-4).")
    parser.add_argument("--lam-drop", type=float, default=0.05, help="Ray-drop BCE weight (default: 0.05).")
    parser.add_argument("--holdout-stride", type=int, default=5, help="Pose holdout stride (0 = train on all).")
    parser.add_argument("--holdout-offset", type=int, default=2, help="Pose holdout offset.")
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile.")
    parser.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast.")
    parser.add_argument("--log-every", type=int, default=2000, help="Logging interval in steps.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-ckpt", type=str, default=None, help="Path to save checkpoint (.pt).")
    parser.add_argument("--out-json", type=str, default=None, help="Optional path to save evaluation JSON.")
    parser.add_argument("--skip-eval", action="store_true", help="Skip held-out pose evaluation.")
    args = parser.parse_args()

    if not args.synthetic_demo and args.data is None:
        parser.error("Provide --data <path> or --synthetic-demo.")

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.synthetic_demo:
        s_min, s_max = args.s_min, min(args.s_max, 25.0)
        raw = generate_synthetic_scene(s_min=s_min, s_max=s_max, seed=args.seed)
    else:
        s_min, s_max = args.s_min, args.s_max
        raw = load_dataset(Path(args.data), legacy_scale=args.legacy_scale)

    split = split_by_poses(raw, holdout_stride=args.holdout_stride, holdout_offset=args.holdout_offset)

    coarse_net, fine_net, scene_center, scene_scale, train_time_s = train_plink(
        split=split,
        s_min=s_min,
        s_max=s_max,
        total_steps=args.steps,
        warmup_steps=min(args.warmup_steps, max(1, args.steps // 5)),
        batch_size=args.batch_size,
        n_coarse=args.n_coarse,
        n_fine=args.n_fine,
        lr_fine=args.lr,
        lr_coarse=args.lr,
        lam_drop=args.lam_drop,
        use_compile=not args.no_compile,
        use_amp=not args.no_amp,
        seed=args.seed,
        log_every=args.log_every,
        device=device,
    )

    if args.save_ckpt:
        save_checkpoint(
            args.save_ckpt,
            coarse_net=coarse_net,
            fine_net=fine_net,
            scene_center=scene_center,
            scene_scale=scene_scale,
            s_min=s_min,
            s_max=s_max,
            extra={"steps": args.steps, "train_time_s": float(train_time_s)},
        )
        print(f"[PLiNK] Saved checkpoint to {args.save_ckpt}", flush=True)

    if args.skip_eval or len(split["test"]["rays_o"]) == 0:
        return

    n_params_total = sum(p.numel() for p in coarse_net.parameters()) + sum(p.numel() for p in fine_net.parameters())
    map_mb_fp16 = (n_params_total * 2) / (1024 ** 2)
    map_mb_fp32 = (n_params_total * 4) / (1024 ** 2)

    eval_res = evaluate_plink_heldout(
        coarse_net=coarse_net,
        fine_net=fine_net,
        scene_center=scene_center,
        scene_scale=scene_scale,
        test_data=split["test"],
        s_min=s_min,
        s_max=s_max,
        n_coarse=args.n_coarse,
        n_fine=args.n_fine,
        use_amp=not args.no_amp,
        device=device,
    )

    result = {
        "method": "PLiNK v2 (PyTorch)",
        "steps": args.steps,
        "batch_size": args.batch_size,
        "n_coarse": args.n_coarse,
        "n_fine": args.n_fine,
        "total_params": n_params_total,
        "build_time_s": round(train_time_s, 2),
        "map_mb_fp16": round(map_mb_fp16, 2),
        "map_mb_fp32": round(map_mb_fp32, 2),
        **eval_res,
    }

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[PLiNK] Saved metrics to {out_path}")

    m3 = eval_res["plink_metrics"]
    m1 = eval_res["plink_metrics_1sample_median"]
    rl = eval_res["ray_losses"]
    print(
        f"\n[PLiNK v2 RESULTS]\n"
        f"  Train: {train_time_s/60:.2f} min | Map: {map_mb_fp16:.2f} MB (fp16) | "
        f"Infer: {eval_res['mean_scan_infer_ms']:.1f} ms/scan\n"
        f"  3-sample: C-l1={m3['chamfer_l1_cm']:.2f} cm | Comp={m3['completion_cm']:.2f} cm | "
        f"Acc={m3['accuracy_cm']:.2f} cm | F@10={m3['fscore_10cm']:.2f}% | F@20={m3['fscore_20cm']:.2f}%\n"
        f"  1-sample: C-l1={m1['chamfer_l1_cm']:.2f} cm | Comp={m1['completion_cm']:.2f} cm | "
        f"Acc={m1['accuracy_cm']:.2f} cm | F@10={m1['fscore_10cm']:.2f}% | F@20={m1['fscore_20cm']:.2f}%\n"
        f"  Rays:     p50={rl['p50_cm']:.2f} cm | W1={rl['w1_mae_cm']:.1f} cm | "
        f"DropAcc={rl['drop_acc_pct']:.2f}% | HitRec={rl['hit_recall_pct']:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
