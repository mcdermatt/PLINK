#!/usr/bin/env python3
"""
render.py
=========
Render synthetic LiDAR scans from a trained PLiNK v2 PyTorch checkpoint at
any novel sensor pose using either:
  - Stochastic multi-sample inverse-CDF rendering (Eq. 11), or
  - Deterministic quantile rendering C^{-1}(q) for any q in (0, 1)
    (e.g. q=0.1 for nearest surfaces/windows, q=0.5 for median, q=0.9 for deeper returns).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from plink_model import invert_cdf_samples, load_checkpoint, query_plink_rays


def build_spherical_rays(
    origin: np.ndarray,
    H: int = 64,
    W: int = 1024,
    phi_min_deg: float = -15.594,
    phi_max_deg: float = 17.743,
    yaw_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds unit ray origins and directions for a 360-degree spinning LiDAR scan."""
    az = np.linspace(-np.pi, np.pi, W, endpoint=False, dtype=np.float32) + np.deg2rad(yaw_deg)
    el = np.linspace(np.deg2rad(phi_min_deg), np.deg2rad(phi_max_deg), H, dtype=np.float32)
    az_grid, el_grid = np.meshgrid(az, el, indexing="xy")

    dx = np.cos(el_grid) * np.cos(az_grid)
    dy = np.cos(el_grid) * np.sin(az_grid)
    dz = np.sin(el_grid)
    rays_d = np.stack([dx, dy, dz], axis=-1).reshape(-1, 3).astype(np.float32)
    rays_o = np.broadcast_to(np.asarray(origin, dtype=np.float32), rays_d.shape).copy()
    return rays_o, rays_d


@torch.no_grad()
def render_scan(
    ckpt_path: Path,
    origin: np.ndarray,
    H: int = 64,
    W: int = 1024,
    phi_min_deg: float = -15.594,
    phi_max_deg: float = 17.743,
    yaw_deg: float = 0.0,
    mode: str = "stochastic",
    num_samples: int = 3,
    quantile: float = 0.5,
    n_coarse: int = 32,
    n_fine: int = 128,
    drop_thresh: float = 0.5,
    batch_size: int = 16384,
    seed: int = 42,
    device: str = "cuda",
) -> np.ndarray:
    """Renders a 3D point cloud (N, 3) in world coordinates from a trained PLiNK checkpoint."""
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    coarse_net, fine_net, meta = load_checkpoint(ckpt_path, device=dev)
    s_min = meta["s_min"]
    s_max = meta["s_max"]
    scene_center = meta["scene_center"]
    scene_scale = meta["scene_scale"]

    ro_np, rd_np = build_spherical_rays(
        origin=origin, H=H, W=W, phi_min_deg=phi_min_deg, phi_max_deg=phi_max_deg, yaw_deg=yaw_deg
    )
    gen = torch.Generator(device=dev).manual_seed(seed)
    pts_chunks = []

    for b0 in range(0, len(ro_np), batch_size):
        b1 = min(b0 + batch_size, len(ro_np))
        B = b1 - b0
        ro = torch.from_numpy(ro_np[b0:b1]).to(dev)
        rd = torch.from_numpy(rd_np[b0:b1]).to(dev)

        z_fine, cdf, _, p_hit = query_plink_rays(
            coarse_net=coarse_net,
            fine_net=fine_net,
            rays_o=ro,
            rays_d=rd,
            s_min=s_min,
            s_max=s_max,
            scene_center=scene_center,
            scene_scale=scene_scale,
            n_coarse=n_coarse,
            n_fine=n_fine,
            use_amp=(dev.type == "cuda"),
        )
        ray_ok = p_hit >= drop_thresh

        if mode == "stochastic":
            u = torch.rand((B, num_samples), device=dev, generator=gen)
        else:
            u = torch.full((B, 1), float(quantile), device=dev)

        ranges, hit = invert_cdf_samples(z_fine, cdf, u, s_min)
        valid = hit & ray_ok.unsqueeze(-1)
        pts = (ro.unsqueeze(1) + ranges.unsqueeze(-1) * rd.unsqueeze(1))[valid]
        if pts.numel() > 0:
            pts_chunks.append(pts.cpu().numpy())

    return np.concatenate(pts_chunks, axis=0) if pts_chunks else np.zeros((0, 3), dtype=np.float32)


def save_ply(path: Path, points: np.ndarray) -> None:
    """Writes an (N, 3) float32 point cloud to an ASCII PLY file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {len(points)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for p in points:
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a synthetic LiDAR scan from a PLiNK v2 checkpoint.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained PLiNK checkpoint (.pt).")
    parser.add_argument("--out", type=str, required=True, help="Output point cloud path (.npy or .ply).")
    parser.add_argument("--pose", type=float, nargs=3, default=[0.0, 0.0, 1.5], help="Sensor (x, y, z) in meters.")
    parser.add_argument("--yaw-deg", type=float, default=0.0, help="Sensor yaw rotation in degrees.")
    parser.add_argument("--height", type=int, default=64, help="Vertical LiDAR beams (default: 64).")
    parser.add_argument("--width", type=int, default=1024, help="Horizontal azimuth steps (default: 1024).")
    parser.add_argument("--phi-min-deg", type=float, default=-15.594, help="Min elevation angle in deg.")
    parser.add_argument("--phi-max-deg", type=float, default=17.743, help="Max elevation angle in deg.")
    parser.add_argument("--mode", choices=["stochastic", "quantile"], default="stochastic")
    parser.add_argument("--num-samples", type=int, default=3, help="Samples per ray in stochastic mode.")
    parser.add_argument("--quantile", type=float, default=0.5, help="CDF quantile C in (0, 1) in quantile mode.")
    parser.add_argument("--n-coarse", type=int, default=32)
    parser.add_argument("--n-fine", type=int, default=128)
    parser.add_argument("--drop-thresh", type=float, default=0.5, help="Minimum ray-hit probability.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pts = render_scan(
        ckpt_path=Path(args.ckpt),
        origin=np.asarray(args.pose, dtype=np.float32),
        H=args.height,
        W=args.width,
        phi_min_deg=args.phi_min_deg,
        phi_max_deg=args.phi_max_deg,
        yaw_deg=args.yaw_deg,
        mode=args.mode,
        num_samples=args.num_samples,
        quantile=args.quantile,
        n_coarse=args.n_coarse,
        n_fine=args.n_fine,
        drop_thresh=args.drop_thresh,
        seed=args.seed,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() == ".ply":
        save_ply(out_path, pts)
    else:
        np.save(out_path, pts)
    print(f"[PLiNK] Rendered {len(pts):,} points -> {out_path}")


if __name__ == "__main__":
    main()
