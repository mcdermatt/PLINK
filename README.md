# PLINK (PyTorch v2)
**P**robabilistic **Li**DAR **N**eRF **K**odebase

> **Note on Branches & Reproducibility**  
> The `main` branch contains the **bug-fixed, GPU-optimized PyTorch (v2) reimplementation** of PLiNK that faithfully matches the mathematical formulation in the [PLiNK paper]([https://arxiv.org/abs/2411.01725](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=10947591)).  
> For exact reproducibility of the original 2024 TensorFlow codebase and environment, the original implementation is preserved untouched on the frozen [`v1.0-paper`](https://github.com/mcdermatt/PLINK/tree/v1.0-paper) branch.

---

## What Changed in PyTorch v2

During follow-up benchmarking of PLiNK, we identified **7 implementation discrepancies** in the original TensorFlow repository that prevented it from performing as well as the paper's formulation intended. This PyTorch v2 implementation fixes all 7 issues while adding mixed-precision (`bfloat16`) and `torch.compile` acceleration:

1. **Quadrature-Weighted CDF Loss — Eq. (10) ($L_C$):** Weights $(C(s_j) - u(d_k, s_j))^2$ by the actual non-uniform sample interval width $\Delta s_j$ instead of taking an unweighted sum over non-uniform fine samples.
2. **Exact Coarse Proposal Loss — Eq. (12) ($L_{\text{coarse}}$):** Integrates fine probability mass $\Delta C_i = T_i \alpha_i$ directly into coarse bins via `scatter_add_` with stop-gradient, eliminating double width multiplication and CPU `np.gradient` stalls.
3. **Far-Plane Interval Padding:** Pads the final sample interval with $(s_{\max} - z_{\text{last}})$ instead of a constant `100.0`, removing the artificial opaque wall at maximum range.
4. **Logit-Space Ray-Drop Pooling — Eq. (13):** Pools occlusion-weighted raw logits $\sum_i w_i \phi_i$ *before* applying sigmoid / `BCEWithLogitsLoss`, with a small uniform floor so sky/non-return rays receive clean gradients.
5. **Exact Inverse-CDF Rendering — Eq. (11):** Inverts the learned CDF directly via `torch.searchsorted` + linear interpolation for both stochastic multi-sample rendering and deterministic quantile rendering $C^{-1}(q)$ (replacing `argmax(roll < alpha)`).
6. **Full-Range Importance Resampling & 1D Smoothing:** Resamples across the full $[s_{\min}, s_{\max}]$ range (including the final coarse bin) with clamped indices and a proper 1D Gaussian convolution along the ray axis.
7. **Coarse Proposal Network Architecture:** Replaces broken inference-mode `BatchNormalization` with `LayerNorm` and uses `softplus` (instead of saturating `sigmoid`) for positive coarse bin density.

---

## Quickstart (PyTorch v2)

### Installation
```bash
pip install -r requirements.txt
```
*(Requires Python 3.10+ and PyTorch 2.1+ with CUDA recommended; CPU fallback is supported.)*

### 1. Verify Setup with Built-In Synthetic Scene
Run a fast self-contained test on a synthetic room containing a semi-transparent porous screen (no dataset download needed):
```bash
python src/train.py --synthetic-demo --steps 2000 --save-ckpt demo_plink.pt
```

### 2. Train on Your Own LiDAR Dataset
`src/train.py` supports both modern ray `.npz` datasets (`rays_o`, `rays_d`, `hit_ranges`, `hit_masks`, optional `pose_indices`) and legacy `.npy` directories produced by [`src/generate_training_data.ipynb`](src/generate_training_data.ipynb):

```bash
# Ray-based .npz dataset (automatic 80/20 pose holdout evaluation)
python src/train.py \
  --data path/to/training_scans.npz \
  --s-min 0.5 --s-max 50.0 \
  --steps 30000 \
  --save-ckpt checkpoints/scene_plink.pt \
  --out-json results/scene_metrics.json

# Legacy PLiNK .npy directory (images.npy, rays_o.npy, rays_d.npy)
python src/train.py \
  --data data/NewerCollegeDataset \
  --legacy-scale 200.0 \
  --s-min 0.5 --s-max 50.0 \
  --steps 30000 \
  --save-ckpt checkpoints/nc_plink.pt
```

### 3. Render Synthetic LiDAR Scans from Novel Poses
```bash
# 3-sample stochastic inverse-CDF rendering (Eq. 11)
python src/render.py --ckpt checkpoints/scene_plink.pt --pose 0.0 0.0 1.5 --mode stochastic --num-samples 3 --out scan_stoch.ply

# Deterministic quantile rendering (e.g. q=0.1 for nearest surfaces/windows, q=0.9 for surfaces behind)
python src/render.py --ckpt checkpoints/scene_plink.pt --pose 0.0 0.0 1.5 --mode quantile --quantile 0.1 --out scan_q10.ply
python src/render.py --ckpt checkpoints/scene_plink.pt --pose 0.0 0.0 1.5 --mode quantile --quantile 0.9 --out scan_q90.ply
```

---

## Codebase Overview

| File | Description |
|---|---|
| [`src/plink_model.py`](src/plink_model.py) | Core PyTorch models (`PLiNKCoarseNet`, `PLiNKFineNet`), Eq. (9)–(13) rendering/losses, importance resampling, and checkpoint helpers |
| [`src/train.py`](src/train.py) | Standalone training & held-out pose evaluation CLI (`.npz`, legacy `.npy`, and `--synthetic-demo`) |
| [`src/render.py`](src/render.py) | Novel-pose synthetic LiDAR scan renderer (stochastic & quantile modes, `.ply`/`.npy` export) |
| [`src/metrics.py`](src/metrics.py) | Section V 3D point-cloud metrics (Completion, Accuracy, Chamfer-$L_1$, F@10/20 cm) and ray metrics ($W_1$, CRPS, Ray-Drop Acc) |
| [`src/train_PLiNK.ipynb`](src/train_PLiNK.ipynb) | Interactive PyTorch training, evaluation, and quantile-rendering notebook |
| [`src/coarse_to_fine_demo.ipynb`](src/coarse_to_fine_demo.ipynb) | Interactive visualization of Eq. (12) asymmetric coarse proposal loss and importance resampling |
| [`src/generate_training_data.ipynb`](src/generate_training_data.ipynb) | Legacy ROS bag / ICET preprocessing pipeline for Newer College Dataset |

---

## Novel Viewpoint Generation
PLINK can be used to generate high quality synthetic LiDAR scans from previously unvisited locations. In the demo below, given a noisy trajectory of raw data (left), PLINK is able to accurately produce new LiDAR scans along an arbitrary sensor trajectory within that space (right).
PLINK is particularly well suited for handling unstructured and noisy environments with porous and partially reflective surfaces.

<table>
  <tr>
    <td style="text-align: center;">
      <strong>Raw LiDAR data used to train PLiNK</strong><br>
      <img src="./demo/trainingDataCourtyard.gif" width="400" />
    </td>
    <td style="text-align: center;">
      <strong>Synthetic LiDAR Scans Generated by PLiNK</strong><br>
      <img src="./demo/NCv14.gif" width="400" />
    </td>
  </tr>
</table>

## Learning a Probabilistic World Representation from LiDAR Data

Consecutive pulses from a static LiDAR sensor should in theory return the same range measurement every time. In practice, the interplay of semi-transparent surfaces, beam divergence, fluttering of loose foliage, discretization effects, and high sensitivity at sharp corners inevitably introduces a level of stochasticity into recorded data.
PLiNK reexamines the process through which a NeRF can be trained from LiDAR data in order to reconcile this difference from deterministic RGB data.

Because 3D structure is learned indirectly when training off image data, "floater" artifacts are produced in situations where degenerate geometry under-constrains the multi-view reconstruction problem. Training directly on depth information from LiDAR data alleviates this ambiguity; however, conflicting LiDAR data over-constrains the problem, introducing another kind of "phantom surface" as shown below. Attempting to directly optimize conflicting depth measurements using the traditional NeRF L2 loss regime will cause the network to learn phantom surfaces at compromise locations.

<img src="./demo/CDF.png" alt="CDF vs L2 Depth Loss" width="400"/>

By formulating loss as an integral of probability (rather than as an integral of optical density), PLiNK allows a network to learn multiple peaks for a given ray, allowing the sampling of first, $n^{\text{th}}$, or strongest returns from a single output channel.

In the figure below, the inverse cumulative distribution can be set to a low value to render nearest returns (left) or a high value to render more distant returns (right). The two renderings are different for directions viewing semi-transparent surfaces (windows) but identical for solid surfaces (walls).

<img src="./demo/10v90.png" alt="10th vs 90th percentile inverse CDF rendering" width="600"/>

The gif below demonstrates the resulting point clouds for a constant sensor pose as $C$ is adjusted over $(0, 1]$. For values close to 0, the rendering process produces points placed mostly on the first surface in each look direction, such as on windows and on the outermost leaves of the tree. As $C$ is increased, surfaces further along the CDF for each look direction are returned — revealing the rooms beyond the courtyard windows and the inner leaves of the tree. For values of $C$ close to 1, the NeRF reproduces view-dependent reflection artifacts occasionally present in the raw sensor data.

<img src="./demo/CDFslider2.gif" alt="CDF slider visualization" width="600"/>

Allowing the implicit representation to learn multiple peaks along a given ray allows PLiNK to outperform other LiDAR-based NeRF implementations in accurate scene completion.

---

## Citation

If you use this work, please cite it using the following BibTeX entry:

```bibtex
@article{mcdermott2024plink,
  title={A Probabilistic Formulation of LiDAR Mapping With Neural Radiance Fields},
  author={Matthew McDermott and Jason Rife},
  year={2024},
  journal={arXiv preprint arXiv:2411.01725}
}
```
