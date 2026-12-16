# MERIDIAN — Multi-Scale Particle-Mesh Manifold Embedding

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI version](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/meridian-embed/)

**MERIDIAN** is a zero-tuning PyTorch + Numba manifold embedding algorithm (no dataset-specific tuning knobs) built from one unified continuous formulation that balances **local neighborhood fidelity** with **long-range global geometry** in **2D, 3D, or arbitrary dimensions**, supports **Euclidean, cosine, correlation, precomputed sparse graphs, and `AnnData`**, runs **sub-second on GPU (`0.53–1.00 s` for 10k–70k in 2D and 3D)** and **faster than both default and opt-in Adam `umap-learn` on multi-core CPUs in 2D**, provides **zero-drift online `transform()` and incremental `partial_fit()`**, and scales on a single GPU to **100M+ points in ~24 seconds**.

https://github.com/user-attachments/assets/e0ce1ad6-e28f-4232-8fa7-b83f8a99a421

*MERIDIAN v0.4.0 — The Other Tusk (4:49 explainer; [full 1080p60 master MP4](https://github.com/openevidence/meridian/releases/download/v0.6.0/MERIDIAN_v040_explainer_1080p60.mp4)).*


```bash
pip install meridian-embed
```

## Benchmarks at a Glance

One single default `MERIDIAN()` with **zero dataset-specific tuning knobs** and **zero multi-tier heuristic rescue ladders** evaluated across **12 public benchmarks** (8 primary + 4 held-out), native **3D** benchmarks (GPU & compiled 8-core CPU), cosine metrics, the 102-case unrolling battery, AnchorMap 0.1.1 head-to-head on the same NVIDIA H200 GPU, and 100M-point scaling — jump to the [full benchmark tables ↓](#benchmarks):

| Metric | MERIDIAN v0.6.0 | `umap-learn 0.6.0` | Takeaway |
|---|---:|---:|---|
| **2D Local 15-NN Recall** (12 public sets) | **0.46** mean | 0.30 mean | **Wins 12 / 12** (+0.16 lift) |
| **2D Global Distance Rank `r`** (11 non-roll sets) | **0.77** mean | 0.46 mean | **Wins 11 / 11** (+0.31 lift) |
| **Native 3D (`n_components=3`, 8 public sets)** | **8 / 8 recall · 8 / 8 global** | 0 / 8 · 0 / 8 | Mammoth `R² = 0.961` vs `0.338` · Swiss `R² = 0.997` vs `0.385` |
| **GPU 2D & 3D Fit Time** (10k–70k, 1× NVIDIA H200) | **0.58–1.00 s** (2D) · **0.59–0.79 s** (3D) | 3.1–7.8 s (2D CPU) · 7.4–40.2 s (3D CPU) | Faster than AnchorMap 0.1.1 on 8 / 12 (4/8 2D & 4/4 3D) on same H200 |
| **8-Core CPU 2D & 3D Fit Time** | **1.99–4.46 s** (2D) · **5.2–8.0 s** (3D) | 3.05–7.77 s (2D) · 2.3–8.5 s (3D 8c) / 7.4–37.3 s (seeded) | **30 / 30 CPU 2D wins** · beats seeded UMAP 3D 4/4 (unseeded 8c UMAP 3D faster on 3/4) |
| **Developable Sheet Unrolling Battery** | **86 / 102** (zero-ladder Gauss law) | — | **62 / 78** sheets · **24 / 24** non-sheet controls strictly `alpha = 0` |
| **Cosine Metric (`metric="cosine"`, 6 sets)** | **18 / 18** wins | 0 / 18 | Recall, 100-NN recall & global cosine `r` (`0.65–0.96 s` GPU) |
| **100M × 48 Single-GPU Fit** (1× NVIDIA H200) | **23.8 s** (`6.80 GB` VRAM) | OOM without subsampling | **`0.0006%`** >5% replay (`0.0` drift) · **2M 10D in `6.1 s`** |

![MERIDIAN 2D gallery vs UMAP and PaCMAP](docs/meridian-fig1-gallery.png)

![MERIDIAN native 3D benchmarks vs UMAP 3D](docs/meridian-fig3-3d-benchmarks.png)

![CPU speed, unrolling battery, AnchorMap head-to-head, and mega-scale](docs/meridian-fig2-cpu-stability-scale.png)

## What Is New in v0.6.0 (Zero-Creep Canonicalization Release)

Following a full line-by-line audit of `src/meridian/`, **v0.6.0** removes every bespoke heuristic ladder, silent estimator split, and discontinuous threshold across the entire codebase, replacing them with single continuous mathematical laws (accepting honest score adjustments wherever a heuristic was removed):

1. **Single-Pass Zero-Constant Developable-Sheet Law (`geodesic.py`, `meridian.py`):**
   - Removed the entire 4-tier coiled-sheet detection ladder (Laman `2n-3` and Euler `3n-6` edge-count vetoes, `TOL = 0.01`, quartic step gate, `6n-12` denoised retry, `exactly-one-piece` veto, and `M_fine` / `+0.02` finer-patch adoption).
   - Replaced with one zero-constant Gauss Theorema Egregium equation on a single mutual-kNN patch graph: `alpha = sqrt(max(0, 1 - (e_chart + e_edge + e_thick) / e_bend))`.
   - Achieves **24 / 24** non-sheet controls and **7 / 7** real non-sheet benchmarks strictly at `alpha = 0.0`, while cleanly unrolling **62 / 78** sheets (`86 / 102` total; extreme noise `0.85–1.0` and tall `×5` sheets where single-pass coarse patches bridge layers are honestly reported as limitations rather than rescued by ad-hoc retries).
2. **Unified `transform()`, Novelty, & Streaming Threshold (`ood.py`, `megascale.py`, `meridian.py`, `_incremental.py`):**
   - Removed the `_atlas_sharp` placement split and `_stream_max` novelty split so small-N and mega-scale fits execute the **exact same** scale-invariant Weiszfeld placement and reference-null novelty law.
   - Replaced hardcoded `250,000` cutoffs with configurable `atlas_size` (default `200,000`), removed the `M < max(4, k)` small-batch skip cliff in `partial_fit()`, and replaced the discontinuous `beta < 0.98 * beta_cap` radius-ramp toggle with smooth continuous saturation damping `1 - max(0, vir_scale) * (beta / beta_cap)^4`.
   - Unified `fit_open_space_nd()` into a single dimension-independent verified-clearance open-space search for all `d >= 3`, and routed edgeless precomputed query rows to the map's verified open-space site.
3. **Fixed Mesh Resolution, Exact Bounding Box, & Smooth Far-Field Decay (`primitives.py`, `_nd.py`):**
   - Removed `N > 2000` quantile box trimming, dyadic grid halving, and the out-of-bounds decay patch during fitting: every epoch and frozen query grid share one fixed resolution (`512²` 2D, `80³` 3D) and exact bounding box `[min - pad, max + pad]`.
   - Replaced hard zeroing outside frozen query grids with smooth `C⁰` analytical Cauchy decay `1 / (1 + d_out²)`.
   - Removed the `_macro.py` `power == 1.0` clamp cliff and removed fabricated inter-component distances and landmark-0 gluing on disconnected precomputed graphs (`_metrics.py`).
4. **CPU / GPU Algorithmic Parity (`_charts.py`, `_charts_cuda.py`, `_cpu.py`, `primitives.py`):**
   - Unified overlapping Morton local chart refinement to the exact same `512`-point chart width and `20` steps on both CPU and CUDA across all `N >= 4` and all output dimensions `d >= 2` (cutting `100M × 48` GPU fit time to **`23.8 s`** and matching CPU↔GPU 3D recall within `0.007`).
   - Renamed `ivf_exact_knn` honestly to `ivf_knn` (exact blocked GEMM on CUDA and on CPU when `M_ivf <= n_probe`; `n_probe = 32` inverted-list search on CPU when `M_ivf > n_probe`, `96–99.98%` exact recall on structured/clustered benchmarks, with no arbitrary `N > 4,000` cliff).

## Installation & Setup (CPU & GPU)

Requires Python `>= 3.10` (macOS, Linux, or Windows). `MERIDIAN(device="auto")` automatically uses CUDA if available and falls back cleanly to compiled multi-core CPU kernels in both 2D and 3D.

```bash
pip install meridian-embed              # CPU (macOS, Linux, Windows) & portable PyTorch GPU
pip install "meridian-embed[cuda]"      # adds optional fused CUDA NVRTC kernels on NVIDIA GPUs
```

## Quickstart

```python
import numpy as np
from meridian import MERIDIAN, embed_anndata

model = MERIDIAN(n_components=2, metric="cosine", device="auto", seed=42)
Y_train = model.fit_transform(X_train)

# Native 3D (or arbitrary d-D) embedding
Y_3d = MERIDIAN(n_components=3, device="auto", seed=42).fit_transform(X_train)

# Zero-drift online projection + built-in per-point diagnostics
out = model.transform_with_diagnostics(X_new)
Y_new, novelty, distortion = out["Y"], out["novelty"], out["distortion_kl"]

# Incremental living-atlas append (freeze_reference=True guarantees 0.0 reference drift)
model.partial_fit(X_batch2, freeze_reference=True)

# Drop-in AnnData / Scanpy helper
embed_anndata(adata, use_rep="X_pca", metric="cosine", key_added="X_meridian")

# Save and reload cleanly (portable across CPU and CUDA)
model.save("atlas.meridian")
loaded = MERIDIAN.load("atlas.meridian")
```

<a id="benchmarks"></a>

## Benchmarks (v0.6.0)

### 2D Primary (8) & Held-Out (4) Public Benchmarks

One locked default `MERIDIAN()` across 8 primary benchmarks plus 4 held-out public datasets (`digits`, `USPS`, `KMNIST`, `Covertype 581k × 10`), compared against `umap-learn 0.6.0` (GPU times on 1× NVIDIA H200):

| Dataset (`N`) | 15-NN Recall (M / UMAP) | Global `r` (M / UMAP) | 15-NN Purity (M / UMAP) | Silhouette (M / UMAP) | GPU Time (M) |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.780** / 0.716 | **0.980** / 0.824 | 0.960 / **0.966** | **0.34** / 0.26 | **0.62 s** |
| **MNIST** (70k) | **0.358** / 0.129 | **0.558** / 0.299 | 0.953 / **0.955** | 0.30 / **0.55** | **1.00 s** |
| **Fashion-MNIST** (70k) | **0.378** / 0.156 | **0.857** / 0.640 | **0.777** / 0.742 | 0.09 / **0.17** | **0.95 s** |
| **Human Immune** (33.5k) | **0.280** / 0.139 | **0.928** / 0.564 | **0.929** / 0.926 | **0.14** / 0.06 | **0.67 s** |
| **Hydra Atlas** (22.7k) | **0.393** / 0.250 | **0.911** / 0.340 | **0.869** / 0.864 | 0.26 / **0.31** | **0.63 s** |
| **Human Heart** (60.7k) | **0.333** / 0.166 | **0.765** / 0.556 | **0.742** / 0.725 | -0.27 / **-0.25** | **0.85 s** |
| **Cluster Tree** (30k) | **0.200** / 0.046 | **0.951** / 0.172 | **1.000** / **1.000** | **0.79** / 0.66 | **0.61 s** |
| **Swiss Roll** (15k) | **0.882** / 0.730 | 0.373 / **0.392** | 0.960 / **0.962** | 0.20 / **0.23** | **0.58 s** |
| *Digits* (1.8k, held-out) | **0.598** / 0.536 | **0.583** / 0.368 | 0.974 / **0.975** | 0.52 / **0.65** | **0.53 s** |
| *USPS* (9.3k, held-out) | **0.429** / 0.302 | **0.650** / 0.440 | 0.949 / **0.952** | 0.41 / **0.55** | **0.57 s** |
| *KMNIST* (70k, held-out) | **0.363** / 0.164 | **0.544** / 0.378 | **0.954** / 0.950 | 0.10 / **0.17** | **0.96 s** |
| *Covertype* (581k, held-out) | **0.561** / 0.230 | **0.792** / 0.485 | **0.789** / 0.758 | — | **2.24 s** |

### Native 3D Benchmarks (`n_components=3`, GPU & Compiled 8-Core CPU vs CPU UMAP 3D)

| Dataset (`N`) | 3D 15-NN Recall (M / UMAP) | 3D Global `r` (M / UMAP) | 3D 15-NN Purity (M / UMAP) | 3D `R²` vs True XYZ | MERIDIAN GPU / CPU 8c / UMAP Seeded |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.856** / 0.733 | **0.982** / 0.864 | 0.963 / **0.967** | **0.961** / 0.338 | **0.61 s** / **5.7 s** / 16.0 s |
| **Swiss Roll** (15k) | **0.872** / 0.757 | **0.996** / 0.533 | 0.958 / **0.964** | **0.997** / 0.385 | **0.59 s** / **5.2 s** / 7.4 s |
| **Cluster Tree** (30k) | **0.216** / 0.056 | **0.949** / 0.081 | **1.000** / **1.000** | — | **0.63 s** / — / 16.6 s |
| **Hydra Atlas** (22.7k) | **0.419** / 0.294 | **0.933** / 0.312 | **0.877** / 0.872 | — | **0.61 s** / — / 12.8 s |
| **Human Immune** (33.5k) | **0.302** / 0.168 | **0.954** / 0.482 | **0.931** / 0.931 | — | **0.65 s** / **6.5 s** / 19.8 s |
| **Human Heart** (60.7k) | **0.360** / 0.218 | **0.822** / 0.570 | **0.741** / 0.729 | — | **0.74 s** / — / 34.6 s |
| **MNIST** (70k) | **0.365** / 0.239 | **0.603** / 0.298 | 0.956 / **0.957** | — | **0.78 s** / **8.0 s** / 37.3 s |
| **Fashion-MNIST** (70k) | **0.403** / 0.267 | **0.889** / 0.605 | **0.779** / 0.747 | — | **0.79 s** / — / 40.2 s |

### Head-to-Head vs [AnchorMap 0.1.1](https://github.com/jacobgil/anchormap) (Same NVIDIA H200 GPU, Default Parameters)

| Benchmark | 15-NN Recall (M / AM) | Global `r` (M / AM) | Silhouette (M / AM) | GPU Fit Time (M / AM) |
|---|---:|---:|---:|---:|
| **2D Swiss Roll** (15k) | **0.882** / 0.804 (`t-r` **1.000** / 0.802) | 0.373 / **0.410** | 0.20 / **0.22** | **0.58 s** / 0.79 s |
| **2D Mammoth** (10k) | **0.780** / 0.778 | **0.980** / 0.930 | **0.34** / 0.28 | **0.62 s** / 0.78 s |
| **2D Cluster Tree** (30k) | **0.200** / 0.135 | **0.951** / 0.918 | **0.79** / **0.79** | 0.61 s / **0.57 s** |
| **2D Hydra** (22.7k) | 0.393 / **0.408** | **0.911** / 0.808 | **0.26** / 0.15 | **0.63 s** / 0.80 s |
| **2D Immune** (33.5k) | **0.280** / 0.271 | **0.928** / 0.871 | **0.14** / 0.08 | 0.67 s / **0.58 s** |
| **2D Heart** (60.7k) | **0.333** / 0.312 | **0.765** / 0.720 | **-0.27** / -0.28 | **0.85 s** / 0.93 s |
| **2D MNIST** (70k) | **0.358** / 0.335 | 0.558 / **0.585** | **0.30** / 0.19 | 1.00 s / **0.97 s** |
| **2D Fashion-MNIST** (70k) | **0.378** / 0.370 | 0.857 / **0.867** | **0.09** / 0.08 | 0.95 s / **0.94 s** |
| **3D Mammoth** (10k) | **0.856** / 0.782 (`R²` 0.961 / **0.968**) | **0.982** / 0.971 | **0.31** / 0.30 | **0.61 s** / 1.52 s |
| **3D Swiss Roll** (15k) | **0.872** / 0.792 (`R²` **0.997** / 0.483) | **0.996** / 0.537 | **0.19** / 0.18 | **0.59 s** / 2.07 s |
| **3D Immune** (33.5k) | **0.302** / 0.290 | **0.954** / 0.923 | **0.19** / 0.12 | **0.65 s** / 1.07 s |
| **3D MNIST** (70k) | **0.365** / 0.361 | 0.603 / **0.677** | **0.40** / 0.22 | **0.78 s** / 1.83 s |

*(On the same NVIDIA H200 GPU (`nested × 48`), AnchorMap 0.1.1 takes `98.6 s` / `101.8 GB` VRAM at `10M`, whereas MERIDIAN v0.6.0 fits `100M` (`10×` larger) in `23.8 s` using `6.80 GB` VRAM. On 8-core CPU 2D, MERIDIAN runs `1.4–4.1×` faster than AnchorMap `2.70 / 6.30 / 18.40 s`.)*

### CPU Speed, Cosine, Mega-Scale & Stability Highlights

- **Warmed 8-core CPU 2D speed vs unseeded `umap-learn 0.6.0` (30 / 30 wins):** `Mammoth` **2.00 s** (`1.53×` default, `1.03×` Adam), `Immune 33k` **2.98 s** (`2.01×` default, `1.10×` Adam), `MNIST 70k` **4.46 s** (`1.75×` default, `1.47×` Adam).
- **Warmed 8-core CPU 3D speed (identical `80³` grid + `512`-pt charts to GPU):** `Mammoth` **5.72 s**, `Swiss Roll` **5.22 s**, `Immune 33k` **6.49 s** (`R15 = 0.299` vs GPU `0.302`), `MNIST 70k` **8.02 s** (`R15 = 0.366` vs GPU `0.365`).
- **Cosine metric (`metric="cosine"`, 6 sets):** Beats `UMAP(metric="cosine")` on **18 / 18** metrics in **`0.65–0.96 s` on GPU**.
- **Mega-scale GPU scaling (1× NVIDIA H200, unified `transform()`):**
  - **Covertype 581k:** `2D` **2.24 s** (`3 / 581,012` >5% replay, `R15 = 0.561`, `GSp = 0.792`) · `3D` **2.08 s** (`4 / 581,012`, `R15 = 0.589`, `GSp = 0.825`).
  - **2M × 48 `nested`:** `2D` **3.61 s** (`0 / 2M` >5% replay) · `3D` **3.83 s** (`0 / 2M` >5% replay) · **`10D` `6.14 s`** (`R15 = 0.392`, `Pur = 0.9997`, `0` >5% replay).
  - **100M × 48 `nested`:** **`23.82 s` (`6.80 GB` VRAM)**, `GSp = 0.758`, `0.0006%` (`613 / 100M`) >5% replay under unified novelty scoring, `0.0` reference drift.
- **8-start random-init stability:** Median Procrustes `R²` across 8 primary benchmarks is **0.90–1.00** (`MNIST 0.981`, `FMNIST 0.989`, `Mammoth 0.993`, `Tree 0.984`, `Swiss 0.999`).

## Known Limitations

- **Single-pass developable unrolling:** Under the zero-ladder Gauss Theorema Egregium law, coiled sheets with heavy ambient noise (`noise >= 0.85`), extreme aspect ratios (`height_x5`, and 1/3 seeds of `height_x3`), sparse sampling (`n1500` 1/3 seeds), holed tall noisy rolls (`holed_x3_noise0.5` 2/3 seeds), or dense multi-roll blends (`two_rolls+blobs` partial unrolling) can miss the 0.95 pass bar rather than risking false unrolling on non-sheets. Because the law is strictly isometry-invariant, flat non-convex ribbons (such as a 2D spiral or U-strip) also have geodesic arc > chord and are straightened unless `use_geodesic=False`.
- **Determinism:** CPU fits are bit-identical for a fixed seed and thread count; changing thread counts or running CUDA fits (which use atomic-scatter local chart refinement) introduces small run-to-run coordinate jitter while preserving metric quality and global layout.
- **Design constants:** See [`docs/design-constants.md`](docs/design-constants.md) for the complete zero-creep architecture and constant audit.

## Citation

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {{MERIDIAN}: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.6.0},
  url     = {https://github.com/openevidence/meridian}
}
```

## License

MIT License — see [LICENSE](LICENSE).
