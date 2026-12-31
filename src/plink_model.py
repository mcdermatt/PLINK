"""
plink_model.py
==============
Faithful, bug-fixed, GPU-optimized PyTorch implementation of PLiNK:
McDermott & Rife, "A Probabilistic Formulation of LiDAR Mapping with Neural
Radiance Fields" (IEEE / arXiv:2411.01725).

Includes all 7 formulation fixes relative to the original TensorFlow release:
  1. Eq. (10) L_C: weights (C(s) - u(d_k))^2 by actual quadrature interval width ds
     instead of an unweighted sum across non-uniform fine samples.
  2. Eq. (12) L_coarse: integrates fine probability mass dC_i = T_i * alpha_i directly
     into coarse bins via scatter_add (no double width multiplication, no CPU np.gradient).
  3. Final bin width padded with (s_max - z_last) instead of 100.0 (no artificial wall).
  4. Eq. (13) ray-drop: pools raw logits sum(w_i * phi_i) BEFORE sigmoid / BCEWithLogits.
  5. Eq. (11) inverse-CDF rendering: exact searchsorted + linear interpolation for both
     stochastic multi-sample and deterministic quantile rendering.
  6. Importance resampling covers the full [s_min, s_max] range including the final coarse
     bin, with clamped indices and proper 1D Gaussian smoothing along the ray axis.
  7. Removes broken inference-mode BatchNormalization in the coarse proposal network and
     uses softplus (instead of saturating sigmoid) for coarse density output.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Positional Encoding & Network Architectures
# ==============================================================================


class SinusoidalEncoding(nn.Module):
    """Sinusoidal positional encoding: [x, sin(2^k x), cos(2^k x)]."""

    def __init__(self, in_dims: int, num_freqs: int):
        super().__init__()
        self.in_dims = in_dims
        self.num_freqs = num_freqs
        self.out_dims = in_dims * (1 + 2 * num_freqs)
        freqs = 2.0 ** torch.arange(num_freqs, dtype=torch.float32)
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = x.unsqueeze(-1) * self.freqs  # (..., C, F)
        angles = angles.reshape(*x.shape[:-1], -1)
        return torch.cat([x, torch.sin(angles), torch.cos(angles)], dim=-1)


class PLiNKFineNet(nn.Module):
    """PLiNK fine network:
    8-layer x 256 LeakyReLU MLP with skip connection + LayerNorm at layer 4,
    concatenating encoded view direction into a 256 -> 128 -> 2 head (sigma, phi_drop).
    """

    def __init__(
        self,
        pos_freqs: int = 15,
        dir_freqs: int = 5,
        depth: int = 8,
        width: int = 256,
    ):
        super().__init__()
        self.pos_freqs = pos_freqs
        self.dir_freqs = dir_freqs
        self.depth = depth
        self.width = width

        self.pos_enc = SinusoidalEncoding(3, pos_freqs)
        self.dir_enc = SinusoidalEncoding(3, dir_freqs)
        pos_dim = self.pos_enc.out_dims
        dir_dim = self.dir_enc.out_dims

        self.skip_layer = depth // 2
        layers = []
        for i in range(depth):
            in_d = pos_dim if i == 0 else (width + pos_dim if i == self.skip_layer + 1 else width)
            layers.append(nn.Linear(in_d, width))
        self.pos_layers = nn.ModuleList(layers)
        self.skip_norm = nn.LayerNorm(width + pos_dim)

        self.head_1 = nn.Linear(width + dir_dim, 256)
        self.head_2 = nn.Linear(256, 128)
        self.head_out = nn.Linear(128, 2)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        # Initialize sigma bias slightly negative so initial CDF does not saturate everywhere
        nn.init.constant_(self.head_out.bias[0], -1.0)
        nn.init.constant_(self.head_out.bias[1], 0.0)

    def forward(self, pos: torch.Tensor, view_dir: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pe = self.pos_enc(pos)
        de = self.dir_enc(view_dir)
        h = pe
        for i, layer in enumerate(self.pos_layers):
            h = self.act(layer(h))
            if i == self.skip_layer:
                h = self.skip_norm(torch.cat([h, pe], dim=-1))
        h = torch.cat([h, de], dim=-1)
        h = self.act(self.head_1(h))
        h = self.act(self.head_2(h))
        out = self.head_out(h)
        # Softplus for smooth positive differential probability sigma(s) >= 0
        sigma = F.softplus(out[..., 0])
        phi_drop = out[..., 1]
        return sigma, phi_drop


class PLiNKCoarseNet(nn.Module):
    """PLiNK coarse proposal network (Eq. 12):
    4-layer x 256 LeakyReLU MLP with LayerNorm + skip connection, predicting
    unnormalized positive bin density along each ray.
    """

    def __init__(
        self,
        pos_freqs: int = 10,
        dir_freqs: int = 4,
        depth: int = 4,
        width: int = 256,
    ):
        super().__init__()
        self.pos_freqs = pos_freqs
        self.dir_freqs = dir_freqs
        self.depth = depth
        self.width = width

        self.pos_enc = SinusoidalEncoding(3, pos_freqs)
        self.dir_enc = SinusoidalEncoding(3, dir_freqs)
        pos_dim = self.pos_enc.out_dims
        dir_dim = self.dir_enc.out_dims

        self.skip_layer = depth // 2
        layers = []
        norms = []
        for i in range(depth):
            in_d = pos_dim if i == 0 else (width + pos_dim if i == self.skip_layer + 1 else width)
            layers.append(nn.Linear(in_d, width))
            norms.append(nn.LayerNorm(width))
        self.pos_layers = nn.ModuleList(layers)
        self.pos_norms = nn.ModuleList(norms)
        self.skip_norm = nn.LayerNorm(width + pos_dim)

        self.head_1 = nn.Linear(width + dir_dim, 128)
        self.head_out = nn.Linear(128, 1)
        self.act = nn.LeakyReLU(0.2, inplace=True)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, a=0.2, nonlinearity="leaky_relu")
                nn.init.zeros_(m.bias)

    def forward(self, pos: torch.Tensor, view_dir: torch.Tensor) -> torch.Tensor:
        pe = self.pos_enc(pos)
        de = self.dir_enc(view_dir)
        h = pe
        for i, (layer, norm) in enumerate(zip(self.pos_layers, self.pos_norms)):
            h = norm(self.act(layer(h)))
            if i == self.skip_layer:
                h = self.skip_norm(torch.cat([h, pe], dim=-1))
        h = torch.cat([h, de], dim=-1)
        h = self.act(self.head_1(h))
        # Softplus avoids sigmoid saturation while keeping densities strictly positive
        return F.softplus(self.head_out(h).squeeze(-1))


# ==============================================================================
# 2. Probabilistic Volumetric Rendering & Coarse-to-Fine Sampling
# ==============================================================================


def smooth_coarse_weights(weights: torch.Tensor, sigma: float = 1.0, radius: int = 3) -> torch.Tensor:
    """1D Gaussian blur along the ray-bin axis.

    Args:
        weights: (B, M) coarse bin densities.
        sigma: Gaussian standard deviation in bins.
        radius: half-width of the 1D kernel.
    """
    if radius <= 0 or sigma <= 0.0:
        return weights
    x = torch.arange(-radius, radius + 1, device=weights.device, dtype=weights.dtype)
    kernel = torch.exp(-0.5 * (x / sigma) ** 2)
    kernel = (kernel / kernel.sum()).view(1, 1, -1)
    padded = F.pad(weights.unsqueeze(1), (radius, radius), mode="replicate")
    return F.conv1d(padded, kernel).squeeze(1)


def sample_pdf_piecewise(
    bin_edges: torch.Tensor,
    bin_probs: torch.Tensor,
    n_samples: int,
    deterministic: bool = False,
) -> torch.Tensor:
    """Exact inverse-CDF piecewise-linear resampling over full [s_min, s_max] bin edges.

    Args:
        bin_edges: (B, M + 1) monotonically increasing bin edges covering [s_min, s_max].
        bin_probs: (B, M) non-negative probability mass per bin summing to 1.
        n_samples: number of importance samples to draw per ray.
        deterministic: if True, use stratified midpoints in (0, 1).
    Returns:
        samples: (B, n_samples) sample distances in [s_min, s_max].
    """
    B, M = bin_probs.shape
    device = bin_probs.device
    cdf = torch.cumsum(bin_probs, dim=-1)
    cdf = F.pad(cdf, (1, 0), value=0.0)  # (B, M + 1)
    cdf[..., -1] = 1.0

    if deterministic:
        u = torch.linspace(0.5 / n_samples, 1.0 - 0.5 / n_samples, n_samples, device=device)
        u = u.unsqueeze(0).expand(B, n_samples).contiguous()
    else:
        base = torch.arange(n_samples, device=device, dtype=torch.float32)
        u = (base.unsqueeze(0) + torch.rand((B, n_samples), device=device)) / n_samples

    idx = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True)
    idx_hi = idx.clamp(1, M)
    idx_lo = idx_hi - 1

    cdf_lo = torch.gather(cdf, 1, idx_lo)
    cdf_hi = torch.gather(cdf, 1, idx_hi)
    edge_lo = torch.gather(bin_edges, 1, idx_lo)
    edge_hi = torch.gather(bin_edges, 1, idx_hi)

    denom = (cdf_hi - cdf_lo).clamp(min=1e-6)
    t = ((u - cdf_lo) / denom).clamp(0.0, 1.0)
    return edge_lo + t * (edge_hi - edge_lo)


def render_plink_fine(
    fine_net: nn.Module,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    z_vals: torch.Tensor,
    s_max: float,
    scene_center: torch.Tensor,
    scene_scale: float,
    use_amp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluates PLiNK fine network along rays and computes Eq. (9) CDF & Eq. (13) ray-drop.

    Args:
        rays_o, rays_d: (B, 3) world-space ray origins and unit directions.
        z_vals: (B, N) sorted sample distances in meters within [s_min, s_max].
        s_max: maximum sensor range in meters.
        scene_center: (3,) world-space scene center.
        scene_scale: scalar half-extent mapping world coords into [-1, 1]^3.
    Returns:
        cdf: (B, N) cumulative return probability C(z_j) in [0, 1].
        p_mass: (B, N) per-bin return probability mass dC_j = T_j * alpha_j.
        dists_norm: (B, N) normalized quadrature interval widths ds_j / s_max.
        ray_drop_logit: (B,) pooled ray-hit logit (Eq. 13, before sigmoid).
    """
    B, N = z_vals.shape
    pts_world = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(-1)
    pts_norm = (pts_world - scene_center) / scene_scale
    dirs_exp = rays_d.unsqueeze(1).expand(B, N, 3)

    amp_enabled = use_amp and rays_o.is_cuda
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        sigma, phi_drop = fine_net(pts_norm.reshape(-1, 3), dirs_exp.reshape(-1, 3))
    sigma = sigma.float().view(B, N)
    phi_drop = phi_drop.float().view(B, N)

    # Interval widths ds_j in normalized [0, 1] range units (keeps sigma O(1) independent of s_max)
    z_norm = z_vals / s_max
    dz_mid = z_norm[:, 1:] - z_norm[:, :-1]
    dz_last = (1.0 - z_norm[:, -1:]).clamp(min=1e-4)
    dists_norm = torch.cat([dz_mid, dz_last], dim=-1)

    # Eq. (9): C(s_j) = 1 - exp(-sum_{k<=j} sigma_k * ds_k)
    hazard = (sigma * dists_norm).clamp(max=40.0)
    cum_hazard = torch.cumsum(hazard, dim=-1)
    survival = torch.exp(-cum_hazard)
    cdf = 1.0 - survival

    # Per-bin return probability mass dC_j = C_j - C_{j-1} = T_j * alpha_j
    cdf_prev = F.pad(cdf[:, :-1], (1, 0), value=0.0)
    p_mass = (cdf - cdf_prev).clamp(min=0.0)

    # Eq. (13): occlusion-weighted pooling of ray-drop logits BEFORE sigmoid
    # Small uniform floor ensures sky/non-return rays (where p_mass ~ 0) still receive clean gradients
    w_drop = p_mass.detach() + 1e-4 * dists_norm
    w_drop = w_drop / w_drop.sum(dim=-1, keepdim=True).clamp(min=1e-6)
    ray_drop_logit = (w_drop * phi_drop).sum(dim=-1)

    return cdf, p_mass, dists_norm, ray_drop_logit


def compute_fine_loss(
    z_vals: torch.Tensor,
    cdf: torch.Tensor,
    dists_norm: torch.Tensor,
    ray_drop_logit: torch.Tensor,
    hit_ranges: torch.Tensor,
    hit_masks: torch.Tensor,
    s_min: float,
    s_max: float,
    lam_drop: float = 0.05,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Eq. (10) quadrature CDF loss L_C + Eq. (13)/(15) ray-drop BCE loss.

    Args:
        z_vals: (B, N) sample distances in meters.
        cdf: (B, N) predicted cumulative return probability C(z_j).
        dists_norm: (B, N) normalized interval widths ds_j / s_max.
        ray_drop_logit: (B,) pooled ray-hit logit before sigmoid.
        hit_ranges: (B,) ground-truth LiDAR hit ranges in meters.
        hit_masks: (B,) binary float mask (1.0 = valid return, 0.0 = ray drop / sky).
    Returns:
        loss_fine: L_C + lam_drop * L_drop.
        loss_c: scalar quadrature CDF loss (Eq. 10).
        loss_drop: scalar ray-drop BCEWithLogits loss (Eq. 13).
    """
    gt_cdf = (z_vals >= hit_ranges.unsqueeze(-1)).float()
    valid_hit = hit_masks * ((hit_ranges >= s_min) & (hit_ranges <= s_max)).float()
    per_ray_lc = (((cdf - gt_cdf) ** 2) * dists_norm).sum(dim=-1)
    loss_c = (per_ray_lc * valid_hit).sum() / valid_hit.sum().clamp(min=1.0)
    loss_drop = F.binary_cross_entropy_with_logits(ray_drop_logit, hit_masks)
    loss_fine = loss_c + lam_drop * loss_drop
    return loss_fine, loss_c, loss_drop


def compute_coarse_proposal_loss(
    bin_edges: torch.Tensor,
    z_fine: torch.Tensor,
    p_mass_fine: torch.Tensor,
    coarse_probs: torch.Tensor,
) -> torch.Tensor:
    """Eq. (12) asymmetric coarse proposal loss with stop-gradient on fine mass.

    Penalizes any coarse bin m whose probability mass coarse_probs[:, m] underestimates
    the normalized fine-network probability mass falling inside bin m.
    """
    B, M = coarse_probs.shape
    p_fine_det = p_mass_fine.detach()
    p_sum = p_fine_det.sum(dim=-1, keepdim=True)
    valid_ray = (p_sum.squeeze(-1) > 1e-3).float()
    p_fine_norm = p_fine_det / p_sum.clamp(min=1e-6)

    idx = torch.searchsorted(bin_edges[:, 1:].contiguous(), z_fine.contiguous(), right=True)
    idx = idx.clamp(0, M - 1)

    fine_mass_in_coarse = torch.zeros((B, M), device=z_fine.device, dtype=torch.float32)
    fine_mass_in_coarse.scatter_add_(1, idx, p_fine_norm)

    under = F.relu(fine_mass_in_coarse - coarse_probs).sum(dim=-1)
    return (under * valid_ray).sum() / valid_ray.sum().clamp(min=1.0)


def invert_cdf_samples(
    z_vals: torch.Tensor,
    cdf: torch.Tensor,
    u: torch.Tensor,
    s_min: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eq. (11) inverse-CDF transform sampling with linear interpolation.

    Args:
        z_vals: (B, N) sample distances in meters.
        cdf: (B, N) cumulative return probability C(z_j).
        u: (B, S) target quantiles in (0, 1).
        s_min: minimum sensor range (start of ray where C(s_min) = 0).
    Returns:
        ranges: (B, S) interpolated hit ranges in meters.
        hit: (B, S) boolean mask indicating u <= C(s_max).
    """
    B, N = z_vals.shape
    z_ext = F.pad(z_vals, (1, 0), value=s_min)
    c_ext = F.pad(cdf, (1, 0), value=0.0)
    c_max = c_ext[:, -1:]

    hit = u <= c_max
    idx = torch.searchsorted(c_ext.contiguous(), u.contiguous(), right=True).clamp(1, N)
    idx_lo = idx - 1

    c0 = torch.gather(c_ext, 1, idx_lo)
    c1 = torch.gather(c_ext, 1, idx)
    z0 = torch.gather(z_ext, 1, idx_lo)
    z1 = torch.gather(z_ext, 1, idx)

    alpha = ((u - c0) / (c1 - c0).clamp(min=1e-6)).clamp(0.0, 1.0)
    ranges = z0 + alpha * (z1 - z0)
    return ranges, hit


@torch.no_grad()
def query_plink_rays(
    coarse_net: nn.Module,
    fine_net: nn.Module,
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    s_min: float,
    s_max: float,
    scene_center: torch.Tensor,
    scene_scale: float,
    n_coarse: int = 32,
    n_fine: int = 128,
    use_amp: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full deterministic coarse-to-fine forward pass for inference/rendering.

    Returns:
        z_fine: (B, n_fine) sorted sample distances in meters.
        cdf: (B, n_fine) predicted CDF C(z_fine).
        dists_norm: (B, n_fine) normalized interval widths ds / s_max.
        p_hit: (B,) predicted ray-hit probability sigmoid(ray_drop_logit).
    """
    B = rays_o.shape[0]
    device = rays_o.device
    base_edges = torch.linspace(s_min, s_max, n_coarse + 1, device=device)
    coarse_centers = 0.5 * (base_edges[:-1] + base_edges[1:])
    n_resample = max(1, n_fine - n_coarse)

    z_c = coarse_centers.unsqueeze(0).expand(B, n_coarse)
    pts_c = ((rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_c.unsqueeze(-1)) - scene_center) / scene_scale
    dirs_c = rays_d.unsqueeze(1).expand(B, n_coarse, 3)

    amp_enabled = use_amp and rays_o.is_cuda
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
        raw_c = coarse_net(pts_c.reshape(-1, 3), dirs_c.reshape(-1, 3))
    raw_c = raw_c.float().view(B, n_coarse)
    w_c = smooth_coarse_weights(raw_c, sigma=1.0, radius=3) + 1e-4
    coarse_probs = w_c / w_c.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    bin_edges = base_edges.unsqueeze(0).expand(B, n_coarse + 1)
    z_imp = sample_pdf_piecewise(bin_edges, coarse_probs, n_resample, deterministic=True)
    z_fine, _ = torch.sort(torch.cat([z_c, z_imp], dim=-1), dim=-1)

    cdf, _, dists_norm, ray_drop_logit = render_plink_fine(
        fine_net, rays_o, rays_d, z_fine, s_max, scene_center, scene_scale, use_amp=use_amp
    )
    p_hit = torch.sigmoid(ray_drop_logit)
    return z_fine, cdf, dists_norm, p_hit


# ==============================================================================
# 3. Checkpoint Save / Load Utilities
# ==============================================================================


def save_checkpoint(
    path: Union[str, Path],
    coarse_net: nn.Module,
    fine_net: nn.Module,
    scene_center: torch.Tensor,
    scene_scale: float,
    s_min: float,
    s_max: float,
    extra: Dict[str, Any] | None = None,
) -> None:
    """Saves a standalone PLiNK v2 checkpoint (.pt)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    c_raw = getattr(coarse_net, "_orig_mod", coarse_net)
    f_raw = getattr(fine_net, "_orig_mod", fine_net)
    payload: Dict[str, Any] = {
        "format": "plink_v2_pytorch",
        "s_min": float(s_min),
        "s_max": float(s_max),
        "scene_center": scene_center.detach().cpu(),
        "scene_scale": float(scene_scale),
        "coarse_cfg": {
            "pos_freqs": c_raw.pos_freqs,
            "dir_freqs": c_raw.dir_freqs,
            "depth": c_raw.depth,
            "width": c_raw.width,
        },
        "fine_cfg": {
            "pos_freqs": f_raw.pos_freqs,
            "dir_freqs": f_raw.dir_freqs,
            "depth": f_raw.depth,
            "width": f_raw.width,
        },
        "coarse_state_dict": {k: v.detach().cpu() for k, v in c_raw.state_dict().items()},
        "fine_state_dict": {k: v.detach().cpu() for k, v in f_raw.state_dict().items()},
    }
    if extra:
        payload.update(extra)
    torch.save(payload, str(path))


def load_checkpoint(
    path: Union[str, Path],
    device: Union[str, torch.device] = "cuda",
) -> Tuple[PLiNKCoarseNet, PLiNKFineNet, Dict[str, Any]]:
    """Loads a PLiNK v2 checkpoint (.pt) and returns (coarse_net, fine_net, metadata)."""
    dev = torch.device(device)
    ckpt = torch.load(str(path), map_location=dev, weights_only=False)
    coarse_cfg = ckpt.get("coarse_cfg", {})
    fine_cfg = ckpt.get("fine_cfg", {})

    coarse_net = PLiNKCoarseNet(**coarse_cfg).to(dev)
    fine_net = PLiNKFineNet(**fine_cfg).to(dev)
    coarse_net.load_state_dict(ckpt["coarse_state_dict"])
    fine_net.load_state_dict(ckpt["fine_state_dict"])
    coarse_net.eval()
    fine_net.eval()

    meta = {
        "s_min": float(ckpt["s_min"]),
        "s_max": float(ckpt["s_max"]),
        "scene_center": ckpt["scene_center"].to(dev),
        "scene_scale": float(ckpt["scene_scale"]),
    }
    return coarse_net, fine_net, meta

