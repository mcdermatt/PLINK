"""
metrics.py
==========
Standalone PLiNK evaluation metrics (Section V of McDermott & Rife, arXiv:2411.01725):
  - 3D point-cloud reprojection metrics via cKDTree:
      Map Completion (cm), Map Accuracy (cm), L1-Chamfer (cm),
      F-Score / Precision / Recall @ 10 cm and 20 cm.
  - Ray-level probabilistic metrics:
      Wasserstein-1 (W1), CRPS, matched-hit median error (p50/p90/MAE),
      hit recall, and ray-drop classification accuracy.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

from plink_model import (
    PLiNKCoarseNet,
    PLiNKFineNet,
    invert_cdf_samples,
    query_plink_rays,
)


def plink_cloud_metrics(
    gt_pts: np.ndarray,
    pred_pts: np.ndarray,
    thresholds_m: Tuple[float, ...] = (0.10, 0.20),
) -> Dict[str, float]:
    """Computes PLiNK Section V 3D point-cloud metrics between a GT scan and predicted scan."""
    if len(gt_pts) == 0 or len(pred_pts) == 0:
        out: Dict[str, float] = {
            "completion_cm": float("nan"),
            "accuracy_cm": float("nan"),
            "chamfer_l1_cm": float("nan"),
            "n_gt": float(len(gt_pts)),
            "n_pred": float(len(pred_pts)),
        }
        for tau in thresholds_m:
            tag = int(round(tau * 100))
            out[f"precision_{tag}cm"] = 0.0
            out[f"recall_{tag}cm"] = 0.0
            out[f"fscore_{tag}cm"] = 0.0
        return out

    tree_pred = cKDTree(pred_pts)
    d_gt_to_pred, _ = tree_pred.query(gt_pts, k=1, workers=-1)

    tree_gt = cKDTree(gt_pts)
    d_pred_to_gt, _ = tree_gt.query(pred_pts, k=1, workers=-1)

    comp_cm = float(d_gt_to_pred.mean() * 100.0)
    acc_cm = float(d_pred_to_gt.mean() * 100.0)
    c_l1_cm = 0.5 * (comp_cm + acc_cm)

    out = {
        "completion_cm": comp_cm,
        "accuracy_cm": acc_cm,
        "chamfer_l1_cm": c_l1_cm,
        "comp_median_cm": float(np.median(d_gt_to_pred) * 100.0),
        "acc_median_cm": float(np.median(d_pred_to_gt) * 100.0),
        "n_gt": float(len(gt_pts)),
        "n_pred": float(len(pred_pts)),
    }
    for tau in thresholds_m:
        recall = float((d_gt_to_pred < tau).mean())
        prec = float((d_pred_to_gt < tau).mean())
        f1 = (2.0 * prec * recall / (prec + recall)) * 100.0 if (prec + recall) > 0.0 else 0.0
        tag = int(round(tau * 100))
        out[f"precision_{tag}cm"] = prec * 100.0
        out[f"recall_{tag}cm"] = recall * 100.0
        out[f"fscore_{tag}cm"] = f1
    return out


@torch.no_grad()
def evaluate_plink_heldout(
    coarse_net: PLiNKCoarseNet,
    fine_net: PLiNKFineNet,
    scene_center: torch.Tensor,
    scene_scale: float,
    test_data: Dict[str, Any],
    s_min: float,
    s_max: float,
    n_coarse: int = 32,
    n_fine: int = 128,
    n_stoch_samples: int = 3,
    ray_batch_size: int = 16384,
    use_amp: bool = True,
    device: torch.device | None = None,
) -> Dict[str, Any]:
    """Evaluates trained PLiNK on held-out novel poses (3-sample stochastic + 1-sample median)."""
    if device is None:
        device = next(fine_net.parameters()).device
    coarse_net.eval()
    fine_net.eval()

    ro_all = test_data["rays_o"]
    rd_all = test_data["rays_d"]
    gt_r_all = test_data["hit_ranges"]
    gt_m_all = test_data["hit_masks"] > 0.5
    poses_all = test_data["pose_indices"]
    unique_poses = test_data["poses"]

    N_test = len(ro_all)
    pred_r_med = np.zeros(N_test, dtype=np.float32)
    pred_h_med = np.zeros(N_test, dtype=bool)
    pred_r_stoch = np.zeros((N_test, n_stoch_samples), dtype=np.float32)
    pred_h_stoch = np.zeros((N_test, n_stoch_samples), dtype=bool)
    pred_p_hit = np.zeros(N_test, dtype=np.float32)
    w1_per_ray = np.zeros(N_test, dtype=np.float32)
    crps_per_ray = np.zeros(N_test, dtype=np.float32)

    gen = torch.Generator(device=device).manual_seed(12345)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_inf0 = time.perf_counter()

    for b0 in range(0, N_test, ray_batch_size):
        b1 = min(b0 + ray_batch_size, N_test)
        B = b1 - b0
        ro = torch.from_numpy(ro_all[b0:b1]).to(device)
        rd = torch.from_numpy(rd_all[b0:b1]).to(device)
        hr = torch.from_numpy(gt_r_all[b0:b1]).to(device)

        z_fine, cdf, dists_norm, p_hit = query_plink_rays(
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
            use_amp=use_amp,
        )
        ray_ok = p_hit >= 0.5

        gt_cdf = (z_fine >= hr.unsqueeze(-1)).float()
        dists_m = dists_norm * s_max
        cdf_eff = torch.where(ray_ok.unsqueeze(-1), cdf, torch.zeros_like(cdf))
        w1_m = (torch.abs(cdf_eff - gt_cdf) * dists_m).sum(dim=-1)
        crps_m = (((cdf_eff - gt_cdf) ** 2) * dists_m).sum(dim=-1)

        # 1-sample median C^{-1}(0.5)
        u_med = torch.full((B, 1), 0.5, device=device)
        r_med, h_med = invert_cdf_samples(z_fine, cdf, u_med, s_min)
        h_med = h_med.squeeze(-1) & ray_ok

        # Multi-sample stochastic CDF inversion (Eq. 11)
        u_st = torch.rand((B, n_stoch_samples), device=device, generator=gen)
        r_st, h_st = invert_cdf_samples(z_fine, cdf, u_st, s_min)
        h_st = h_st & ray_ok.unsqueeze(-1)

        pred_r_med[b0:b1] = r_med.squeeze(-1).cpu().numpy()
        pred_h_med[b0:b1] = h_med.cpu().numpy()
        pred_r_stoch[b0:b1] = r_st.cpu().numpy()
        pred_h_stoch[b0:b1] = h_st.cpu().numpy()
        pred_p_hit[b0:b1] = p_hit.cpu().numpy()
        w1_per_ray[b0:b1] = w1_m.cpu().numpy()
        crps_per_ray[b0:b1] = crps_m.cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    infer_time_s = time.perf_counter() - t_inf0

    valid_gt_hit = gt_m_all & (gt_r_all >= s_min) & (gt_r_all <= s_max)
    matched_hit = valid_gt_hit & pred_h_med
    w1_cm = float(w1_per_ray[valid_gt_hit].mean() * 100.0) if valid_gt_hit.any() else float("nan")
    crps_m_mean = float(crps_per_ray[valid_gt_hit].mean()) if valid_gt_hit.any() else float("nan")
    if matched_hit.any():
        abs_err_m = np.abs(np.clip(pred_r_med[matched_hit], s_min, s_max) - gt_r_all[matched_hit])
        p50_cm = float(np.median(abs_err_m) * 100.0)
        p90_cm = float(np.percentile(abs_err_m, 90) * 100.0)
        mae_matched_cm = float(np.mean(abs_err_m) * 100.0)
    else:
        p50_cm = p90_cm = mae_matched_cm = float("nan")
    hit_recall_pct = float(pred_h_med[valid_gt_hit].mean() * 100.0) if valid_gt_hit.any() else 0.0
    drop_acc_pct = float(((pred_p_hit >= 0.5) == gt_m_all).mean() * 100.0)

    per_pose_3s: List[Dict[str, float]] = []
    per_pose_1s: List[Dict[str, float]] = []

    for pid in unique_poses:
        sel = poses_all == pid
        gt_sel = sel & gt_m_all
        gt_pts = ro_all[gt_sel] + gt_r_all[gt_sel, None] * rd_all[gt_sel]
        if len(gt_pts) < 10:
            continue

        ro_p = ro_all[sel]
        rd_p = rd_all[sel]
        rs_p = pred_r_stoch[sel]
        hs_p = pred_h_stoch[sel]
        pts_3s_list = [
            ro_p[hs_p[:, s_idx]] + rs_p[hs_p[:, s_idx], s_idx : s_idx + 1] * rd_p[hs_p[:, s_idx]]
            for s_idx in range(n_stoch_samples)
            if hs_p[:, s_idx].any()
        ]
        pts_3s = np.concatenate(pts_3s_list, axis=0) if pts_3s_list else np.zeros((0, 3), dtype=np.float32)
        per_pose_3s.append(plink_cloud_metrics(gt_pts, pts_3s))

        hm_p = pred_h_med[sel]
        pts_1s = (
            ro_p[hm_p] + pred_r_med[sel][hm_p, None] * rd_p[hm_p]
            if hm_p.any()
            else np.zeros((0, 3), dtype=np.float32)
        )
        per_pose_1s.append(plink_cloud_metrics(gt_pts, pts_1s))

    metric_keys = [
        "completion_cm",
        "accuracy_cm",
        "chamfer_l1_cm",
        "fscore_10cm",
        "fscore_20cm",
        "precision_10cm",
        "recall_10cm",
        "precision_20cm",
        "recall_20cm",
    ]

    def _agg(rows: List[Dict[str, float]]) -> Dict[str, float]:
        if not rows:
            return {k: float("nan") for k in metric_keys}
        return {k: float(np.nanmean([r[k] for r in rows])) for k in metric_keys}

    mean_scan_infer_ms = (infer_time_s / max(len(unique_poses), 1)) * 1000.0
    return {
        "num_poses": len(per_pose_3s),
        "mean_scan_infer_ms": round(mean_scan_infer_ms, 2),
        "plink_metrics": _agg(per_pose_3s),
        "plink_metrics_1sample_median": _agg(per_pose_1s),
        "ray_losses": {
            "w1_mae_cm": round(w1_cm, 2),
            "crps_m": round(crps_m_mean, 5),
            "mae_matched_cm": round(mae_matched_cm, 2),
            "p50_cm": round(p50_cm, 2),
            "p90_cm": round(p90_cm, 2),
            "hit_recall_pct": round(hit_recall_pct, 2),
            "drop_acc_pct": round(drop_acc_pct, 2),
        },
    }
