# MERIDIAN — Multi-Scale Particle-Mesh Manifold Embedding

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI version](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/meridian-embed/)

**MERIDIAN** is a PyTorch + Numba manifold embedding algorithm designed to balance **local neighborhood fidelity** with **long-range global geometry** in **2D, 3D, or arbitrary dimensions**, support **Euclidean, cosine, correlation, precomputed sparse graphs, and `AnnData`**, run **sub-second on GPU (`0.61–0.87 s` for 10k–70k in 2D and 3D)** and **faster than both default and opt-in Adam `umap-learn` on multi-core CPUs in 2D and up to 6× faster than seeded CPU UMAP in 3D**, provide **zero-drift online `transform()` and incremental `partial_fit()`**, and scale on a single GPU to **100M+ points in ~28 seconds**.

```bash
pip install meridian-embed
```

## Benchmarks at a Glance

One single default `MERIDIAN()` evaluated across **12 public benchmarks** (8 primary + 4 held-out), native **3D** benchmarks (GPU & compiled 8-core CPU), cosine metrics, the full 102-case unrolling battery, AnchorMap 0.1.1 head-to-head, and 100M-point scaling — jump to the [full benchmark tables ↓](#benchmarks):

| Metric | MERIDIAN v0.5.0 | `umap-learn 0.6.0` | Takeaway |
|---|---:|---:|---|
| **2D Local 15-NN Recall** (12 public sets) | **0.48** mean | 0.30 mean | **Wins 12 / 12** (+0.18 lift; up from 0.39 in v0.4.0) |
| **2D Global Distance Rank `r`** (11 non-roll sets) | **0.77** mean | 0.46 mean | **Wins 11 / 11** (+0.31 lift; up from 0.74 in v0.4.0) |
| **Native 3D (`n_components=3`, 8 public sets)** | **8 / 8 recall · 8 / 8 global** | 0 / 8 · 0 / 8 | Mammoth `R² = 0.970` vs `0.338` · Swiss `R² = 0.998` vs `0.385` |
| **GPU 2D & 3D Fit Time** (10k–70k, 1× NVIDIA H200) | **0.61–0.80 s** (2D) · **0.66–0.87 s** (3D) | 3.3–8.2 s (2D CPU) · 7.4–40.2 s (3D CPU) | **2.5–3.2× faster than v0.4.0** · faster than AnchorMap 0.1.1 on 6/8 2D & 4/4 3D (same H200 GPU) |
| **8-Core CPU 2D & 3D Fit Time** | **1.67–3.45 s** (2D) · **2.7–6.2 s** (3D) | 3.26–8.20 s (2D) · 7.4–37.3 s (3D seeded) | **30 / 30 CPU 2D wins** · **2.1–6.0× faster** than seeded CPU UMAP 3D |
| **Developable Sheet Unrolling Battery** | **102 / 102** (all 3 seeds) | — | **100% pass** including tall 5× sheets · **24 / 24** non-sheet controls strictly `alpha = 0` |
| **Cosine Metric (`metric="cosine"`, 6 sets)** | **18 / 18** wins | 0 / 18 | Recall, 100-NN recall & global cosine `r` (`0.62–0.77 s` GPU, up to `32×` faster) |
| **100M × 48 Single-GPU Fit** (1× NVIDIA H200) | **27.6 s** (`4.83 GB` VRAM) | OOM without subsampling | **`0 / 100M`** >5% replay · **`0 / 581k`** Covertype 2D · **2M 10D in `6.8 s`** |

![MERIDIAN 2D gallery vs UMAP and PaCMAP](docs/meridian-fig1-gallery.png)

![MERIDIAN native 3D benchmarks vs UMAP 3D](docs/meridian-fig3-3d-benchmarks.png)

![CPU speed, unrolling battery, random-start stability, online novelty, and mega-scale](docs/meridian-fig2-cpu-stability-scale.png)

## What Is New in v0.5.0

1. **Unified Multi-Scale Particle-Mesh + Local Chart Hierarchy & Sub-Second GPU Engine (`_opt_cuda.py`, `_charts.py`, `primitives.py`, `meridian.py`):**
   - MERIDIAN now applies the **same** overlapping Morton local chart refinement across **all dataset sizes** (`N >= 1,024` through `100M+`) via zero-copy chunked on-device fused CUDA kernels (`1024`-point charts, `~29 ms`, bounded VRAM even for `n_components > 32` or without optional `cuda-bindings`) and L1-cache-resident compiled Numba CPU kernels (`256`-point charts, `40–400 ms`), eliminating sub-pixel/sub-voxel grid softening without degrading cluster separation.
   - Local 15-NN recall jumps by **`+0.08` to `+0.14`** across high-dimensional benchmarks in both 2D (`MNIST 0.226 → 0.370`, `Immune 0.180 → 0.293`, `Hydra 0.304 → 0.407`, `Heart 0.227 → 0.342`, `FMNIST 0.299 → 0.392`, `KMNIST 0.237 → 0.375`, `USPS 0.337 → 0.440`) and 3D (`Mammoth 0.753 → 0.865`, `Swiss 0.793 → 0.893`, `Immune 0.182 → 0.317`, `Hydra 0.292 → 0.431`, `MNIST 0.302 → 0.386`), while lifting global distance rank correlation (`MNIST 0.443 → 0.557`, `Tree 0.886 → 0.941`, `Heart 0.715 → 0.764`, `USPS 0.597 → 0.649`, `KMNIST 0.488 → 0.542`).
   - Fused CUDA CSR attraction, 2D/3D CIC scatter/gather, virial moments, clipped Adam, batched GPU rejection seeding, Parseval/symmetry cuFFT, and zero-sync GPU scheduling cut 10k–70k GPU fit times by **`2.5–3.2×`** to **`0.61–0.80 s` (2D)** and **`0.66–0.87 s` (3D)**, `Covertype 581k` to **`2.1 s`**, `2M × 48` to **`3.85 s` (2D) / `4.00 s` (3D)**, and `100M × 48` to **`27.6 s` (`4.83 GB` VRAM)**.
2. **100% Unrolling Battery Pass via Adaptive Local Patch Resolution (`geodesic.py`, `meridian.py`):**
   - Tall `5×` aspect-ratio coiled sheets (`N = 15,000`, where coarse patches previously bridged the interlayer gap on 2 of 3 seeds) now automatically retry at finer patch resolution (`up to 512`) whenever a thin component remains unresolved after coarse and denoised charting — adopting the finer partition **only** if a new component cleanly unrolls.
   - Achieves **102 / 102** on the extended 3-seed unrolling battery (`78 / 78` coiled sheets including `3 / 3` `height_x5` seeds at `t-r = 0.9997–0.9998`, `sheet R² = 0.9983–0.9986`) while keeping **24 / 24** non-sheet controls strictly `alpha = 0` and leaving all non-sheet datasets untouched.
3. **Blazing Compiled 3D CPU Particle-Mesh + Smooth 3D Coulomb P3M Surfaces (`_cpu.py`, `_nd.py`):**
   - Full compiled 3D Numba + octant-symmetry DCT-I/DST-I + Parseval + pruned 3D FFT particle-mesh engine (`Mesh3D`, `Attraction3D`, `MacroForce3D`, `Landmarks3D`, `adam_step_3d`, `pressure_3d`) brings CPU 3D to full **`96³` resolution**, running **`3–5×` faster than v0.4.0** (`2.7–6.2 s` on 8 CPU cores — `2.1–6.0×` faster than seeded CPU UMAP 3D) while jumping CPU 3D recall (`Immune 0.146 → 0.288`, `MNIST 0.280 → 0.340`).
   - Dimension-matched 3D Coulomb near-field core (`1 / (sqrt(1 + r²) (h² + r²)^(3/2))`) paired with an exact sub-voxel P3M correction on k-NN edges + unified 3D chart refinement produces smooth, evenly filled continuous 3D surfaces (`Mammoth R² = 0.970`, `Swiss Roll R² = 0.998`, **8 / 8** 3D recall & **8 / 8** 3D global wins).
4. **Zero-Seam Mega-Scale Replay, Fast Fused `d > 3` Refinement, & Clean Empty Precomputed Queries (`ood.py`, `_charts_cuda.py`, `megascale.py`):**
   - Machine-precision distinct-pair tolerance in Weiszfeld placement (`tol = 1e-12 * r2_max`), self-stopping dimension-free log-Newton chart bandwidth calibration, and per-point local chart tethering eliminate the `Covertype 581k` 2D replay seam tail (`0 / 581,012` >5%, `max_err = 1.91%`; `3D` drops `122 → 1 / 581,012`, `max_err = 5.10%`).
   - New fused tiled CUDA kernel `chart_nd` (`4 <= d <= 32`) + deterministic Haar orthogonal Morton views enables fast mega-scale local refinement for `n_components > 3`: **`2M × 48 → 10D`** fits in **`6.84 s`** (`5.13 GB` VRAM, `rec15 = 0.449`, `purity = 1.000`, `0` >5% replay).
   - Empty / disconnected `metric="precomputed"` query rows now receive `in_dist_support = 0.0`, finite novelty strictly above the reference null, and permutation-invariant open-space coordinates (never collapsing onto reference row 0).
5. **Deeper Parameter-Free Canonicalization (`_macro.py`, `docs/design-constants.md`):**
   - Eliminated 7 empirical constants from v0.4.0 (`surface resolution gain 0.41 → sqrt((d+2)/d) - 1`, `contrast power 0.30 → pure analytical disc law`, `heat time 5 → log(M_macro)`, `surface weight exponent 2.5 → d`, `alpha_dens 1.2 → 1.0`, `init_radius 1.5 → 1.0`, and `vol_exp = 2/d` in chart calibration) and simplified two more (`0.28 → 0.25`, `0.0413 → 0.04`).

## Installation & Setup (CPU & GPU)

Requires Python `>= 3.10` (macOS, Linux, or Windows). `MERIDIAN(device="auto")` automatically uses CUDA if available and falls back cleanly to compiled multi-core CPU kernels in both 2D and 3D.

### Option 1: CPU-Only (macOS, Linux, Windows)

```bash
pip install meridian-embed
```

*Smaller Linux CPU-only install (skip downloading CUDA PyTorch wheels):*

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install meridian-embed
```

### Option 2: NVIDIA GPU (CUDA 12+)

```bash
# 1. Install PyTorch with CUDA support (adjust cu124 to match your CUDA driver)
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. Install MERIDIAN with optional fused CUDA kernels for maximum 10k-100M GPU throughput
pip install "meridian-embed[cuda]"
```

*(Note: GPU execution also works out of the box with plain `pip install meridian-embed` using pure PyTorch; adding `[cuda]` enables fused NVRTC attraction, CIC mesh, virial, Adam, top-k, and 2D/3D/d-D chart kernels for sub-second 10k–70k and 28-second 100M runs.)*

### Option 3: Local Clone (Development & Benchmarks)

```bash
git clone https://github.com/openevidence/meridian.git
cd meridian
pip install -e ".[dev]"        # adds pytest and scikit-learn
# pip install -e ".[dev,cuda]" # also enables fused CUDA kernels on NVIDIA GPUs
```

### Verify Your Setup

```bash
python -c "import numpy as np, torch, meridian; Y = meridian.MERIDIAN().fit_transform(np.random.randn(500, 16).astype('float32')); print('MERIDIAN', meridian.__version__, '| CUDA:', torch.cuda.is_available(), '| output:', Y.shape)"
```

Force a specific backend at any time with `MERIDIAN(device="cpu")` or `MERIDIAN(device="cuda")`. On CPU, thread count follows standard `NUMBA_NUM_THREADS` / `OMP_NUM_THREADS` environment variables.

## Quickstart

```python
import numpy as np
from meridian import MERIDIAN, embed_anndata

# 2D or 3D embedding (Euclidean, cosine, correlation, or sparse CSR precomputed graph)
model = MERIDIAN(n_components=2, metric="cosine", device="auto", seed=42)
Y_train = model.fit_transform(X_train)          # (N, 2) float32 embedding

# Native 3D (or arbitrary d-D) embedding — compiled fast path on both CPU and CUDA
Y_3d = MERIDIAN(n_components=3, device="auto", seed=42).fit_transform(X_train)

# Zero-drift online projection + built-in per-point diagnostics
out = model.transform_with_diagnostics(X_new)
Y_new = out["Y"]                                # (M, 2) coordinates
novelty = out["novelty"]                        # standardized sparsity + isolation novelty score
distortion = out["distortion_kl"]               # macro Cauchy-KL residual

# Incremental living-atlas append (freeze_reference=True guarantees 0.0 reference drift)
model.partial_fit(X_batch2, freeze_reference=True)

# Drop-in AnnData / Scanpy helper (zero hard dependency on scanpy/anndata)
embed_anndata(adata, use_rep="X_pca", metric="cosine", key_added="X_meridian")

# Save and reload cleanly (portable across CPU and CUDA)
model.save("atlas.meridian")
loaded = MERIDIAN.load("atlas.meridian")
Y_check = loaded.transform(X_new)
```

### Key Parameters

| Parameter | Default | Description |
|---|---:|---|
| `n_components` | `2` | Output dimensionality (`2`, native 3D P3M/FFT `3`, or general `d > 3`). |
| `metric` | `"euclidean"` | `"euclidean"`, `"cosine"`, `"correlation"`, or `"precomputed"` (sparse CSR / dense distance matrix). |
| `n_neighbors` | `15` | Local neighborhood size used for graph construction and online projection. |
| `compression` | `0.0` | Optional sub-linear macro target compression in `[0, 1)` (`0.0` = default; `0.15–0.45` opens outlier-heavy trajectories). |
| `device` | `"auto"` | `"auto"` (CUDA if available, else CPU), `"cpu"`, or `"cuda"`. |
| `seed` | `42` | Random seed (CPU fits are bit-identical for a fixed seed and thread count). |
| `init` | `"pca"` | Initialization (`"pca"` or `"random"` — both converge to the same global layout via Burer–Monteiro Gram homotopy). |
| `n_epochs` | `260` | Particle-mesh optimization steps (automatically scaled for mega-scale `N > 250,000`). |
| `grid_size` | `512` | Maximum 2D FFT grid size (progressive dyadic coarsening early for speed; `96³` in 3D on both CPU and CUDA). |

<a id="benchmarks"></a>

## Benchmarks (v0.5.0)

### 2D Primary (8) & Held-Out (4) Public Benchmarks

One locked default `MERIDIAN()` across 8 primary benchmarks plus 4 held-out public datasets (`digits`, `USPS`, `KMNIST`, `Covertype 581k × 10` standardized continuous features), compared against `umap-learn 0.6.0` (GPU times on 1× NVIDIA H200):

| Dataset (`N`) | 15-NN Recall (M / UMAP) | Global `r` (M / UMAP) | 15-NN Purity (M / UMAP) | Silhouette (M / UMAP) | GPU Time (M) |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.809** / 0.716 | **0.975** / 0.824 | 0.959 / **0.966** | **0.31** / 0.26 | **0.62 s** |
| **MNIST** (70k) | **0.370** / 0.129 | **0.557** / 0.299 | 0.953 / **0.955** | 0.30 / **0.55** | **0.79 s** |
| **Fashion-MNIST** (70k) | **0.392** / 0.156 | **0.855** / 0.640 | **0.779** / 0.742 | 0.09 / **0.17** | **0.78 s** |
| **Human Immune** (33.5k) | **0.293** / 0.139 | **0.930** / 0.564 | **0.931** / 0.926 | **0.16** / 0.06 | **0.66 s** |
| **Hydra Atlas** (22.7k) | **0.407** / 0.250 | **0.912** / 0.340 | **0.868** / 0.864 | 0.26 / **0.31** | **0.63 s** |
| **Human Heart** (60.7k) | **0.342** / 0.166 | **0.764** / 0.556 | **0.740** / 0.725 | -0.27 / **-0.25** | **0.76 s** |
| **Cluster Tree** (30k) | **0.211** / 0.046 | **0.941** / 0.172 | **1.000** / **1.000** | **0.74** / 0.66 | **0.71 s** |
| **Swiss Roll** (15k) | **0.904** / 0.730 | 0.368 / **0.392** | 0.961 / **0.962** | 0.21 / **0.23** | **0.61 s** |
| *Digits* (1.8k, held-out) | **0.605** / 0.536 | **0.590** / 0.368 | 0.974 / **0.975** | 0.51 / **0.65** | **0.59 s** |
| *USPS* (9.3k, held-out) | **0.440** / 0.302 | **0.649** / 0.440 | 0.949 / **0.952** | 0.41 / **0.55** | **0.58 s** |
| *KMNIST* (70k, held-out) | **0.375** / 0.164 | **0.542** / 0.378 | **0.953** / 0.950 | 0.10 / **0.17** | **0.80 s** |
| *Covertype* (581k, held-out) | **0.568** / 0.230 | **0.786** / 0.485 | **0.792** / 0.758 | — | **2.12 s** |

### Native 3D Benchmarks (`n_components=3`, GPU & Compiled 8-Core CPU vs CPU UMAP 3D)

| Dataset (`N`) | 3D 15-NN Recall (M / UMAP) | 3D Global `r` (M / UMAP) | 3D 15-NN Purity (M / UMAP) | 3D `R²` vs True XYZ | MERIDIAN GPU / CPU 8c / UMAP Seeded |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.865** / 0.733 | **0.988** / 0.864 | 0.966 / **0.967** | **0.970** / 0.338 | **0.66 s** / **2.7 s** / 16.0 s |
| **Swiss Roll** (15k) | **0.893** / 0.757 | **0.997** / 0.533 | 0.961 / **0.964** | **0.998** / 0.385 | **0.68 s** / **3.4 s** / 7.4 s |
| **Cluster Tree** (30k) | **0.230** / 0.056 | **0.964** / 0.081 | **1.000** / **1.000** | — | **0.73 s** / — / 16.6 s |
| **Hydra Atlas** (22.7k) | **0.431** / 0.294 | **0.933** / 0.312 | **0.878** / 0.872 | — | **0.70 s** / — / 12.8 s |
| **Human Immune** (33.5k) | **0.317** / 0.168 | **0.952** / 0.482 | **0.935** / 0.931 | — | **0.75 s** / **4.4 s** / 19.8 s |
| **Human Heart** (60.7k) | **0.371** / 0.218 | **0.824** / 0.570 | **0.741** / 0.729 | — | **0.83 s** / — / 34.6 s |
| **MNIST** (70k) | **0.386** / 0.239 | **0.603** / 0.298 | 0.955 / **0.957** | — | **0.87 s** / **6.2 s** / 37.3 s |
| **Fashion-MNIST** (70k) | **0.413** / 0.267 | **0.891** / 0.605 | **0.779** / 0.747 | — | **0.87 s** / — / 40.2 s |

### Head-to-Head vs [AnchorMap 0.1.1](https://github.com/jacobgil/anchormap) (Default Parameters, GPU & 8-Core CPU)

| Benchmark | 15-NN Recall (M / AM) | Global `r` (M / AM) | Silhouette (M / AM) | GPU Fit Time (M / AM) |
|---|---:|---:|---:|---:|
| **2D Swiss Roll** (15k) | **0.904** / 0.804 (`t-r` **1.000** / 0.802) | 0.368 / **0.410** | 0.21 / **0.22** | **0.61 s** / 0.79 s |
| **2D Mammoth** (10k) | **0.809** / 0.778 | **0.975** / 0.930 | **0.31** / 0.28 | **0.62 s** / 0.78 s |
| **2D Cluster Tree** (30k) | **0.211** / 0.135 | **0.941** / 0.918 | 0.74 / **0.79** | 0.71 s / **0.57 s** |
| **2D Hydra** (22.7k) | 0.407 / **0.408** | **0.912** / 0.808 | **0.26** / 0.15 | **0.63 s** / 0.80 s |
| **2D Immune** (33.5k) | **0.293** / 0.271 | **0.930** / 0.871 | **0.16** / 0.08 | 0.66 s / **0.58 s** |
| **2D Heart** (60.7k) | **0.342** / 0.312 | **0.764** / 0.720 | **-0.27** / -0.28 | **0.76 s** / 0.93 s |
| **2D MNIST** (70k) | **0.370** / 0.335 | 0.557 / **0.585** | **0.30** / 0.19 | **0.79 s** / 0.97 s |
| **2D Fashion-MNIST** (70k) | **0.392** / 0.370 | 0.855 / **0.867** | **0.09** / 0.08 | **0.78 s** / 0.94 s |
| **3D Mammoth** (10k) | **0.865** / 0.782 (`R²` **0.970** / 0.968) | **0.988** / 0.971 | **0.32** / 0.30 | **0.66 s** / 1.52 s |
| **3D Swiss Roll** (15k) | **0.893** / 0.792 (`R²` **0.998** / 0.483) | **0.997** / 0.537 | **0.19** / 0.18 | **0.68 s** / 2.07 s |
| **3D Immune** (33.5k) | **0.317** / 0.290 | **0.952** / 0.923 | **0.18** / 0.12 | **0.75 s** / 1.07 s |
| **3D MNIST** (70k) | **0.386** / 0.361 | 0.603 / **0.677** | **0.40** / 0.22 | **0.87 s** / 1.83 s |

*(On 8-core CPU 2D: MERIDIAN `1.67 / 2.54 / 3.45 s` vs AnchorMap `2.70 / 6.30 / 18.40 s` = **`1.6–5.3×` faster** on Mammoth / Immune / MNIST. On single-GPU scaling (`nested × 48`): On the same NVIDIA H200 GPU (`nested × 48`), MERIDIAN `2M` runs in `3.85 s` / `2.23 GB` VRAM vs AnchorMap `12.42 s` / `20.42 GB`; AnchorMap takes `98.6 s` / `101.8 GB` VRAM at `10M` (and OOMs at `5M` on 79 GB H100), while MERIDIAN fits `100M` (`10×` larger) in `27.6 s` using `4.83 GB` VRAM. AnchorMap 0.1.1 exposes only `fit`/`fit_transform` without `transform()`, `partial_fit()`, OOD diagnostics, cosine/correlation/precomputed metrics, or `n_components > 3`.)*

### CPU Speed, Cosine, Mega-Scale & Stability Highlights

- **Warmed 8-core CPU 2D speed vs unseeded `umap-learn 0.6.0` (30 / 30 wins):** `Mammoth` **1.67 s** (`1.95×` default, `1.36×` Adam), `Immune 33k` **2.54 s** (`2.41×` default, `1.40×` Adam), `MNIST 70k` **3.45 s** (`2.37×` default, `1.93×` Adam).
- **Warmed 8-core CPU 3D speed (`96³` P3M + compiled 256-pt charts):** `Mammoth` **2.72 s**, `Swiss Roll` **3.45 s**, `Immune 33k` **4.37 s** (`R15 = 0.288`, `GSp = 0.948`), `MNIST 70k` **6.19 s** (`R15 = 0.340`, `GSp = 0.597`) — `2.1–6.0×` faster than seeded CPU UMAP 3D (`7.4–37.3 s`).
- **Cosine metric (`metric="cosine"`, 6 sets):** Beats `UMAP(metric="cosine")` on **18 / 18** cosine 15-NN recall, 100-NN recall, and global cosine correlation metrics in **`0.62–0.77 s` on GPU** (up to **`32×` faster** than CPU UMAP cosine).
- **Zero-seam mega-scale GPU scaling (1× NVIDIA H200):**
  - **Covertype 581k:** `2D` **2.12 s** (`0 / 581,012` >5% replay, `max_err = 1.91%`, `R15 = 0.568`, `GSp = 0.786`) · `3D` **2.18 s** (`1 / 581,012`, `max_err = 5.10%`, `R15 = 0.602`, `GSp = 0.830`).
  - **2M × 48 `nested`:** `2D` **3.85 s / 2.23 GB** (`0 / 2M` >5% replay, `GSp = 0.767`) · `3D` **4.00 s / 2.23 GB** (`0 / 2M` >5% replay, `GSp = 0.804`) · **`10D` `6.84 s / 5.13 GB`** (`R15 = 0.449`, `Pur = 1.000`, `0` >5% replay).
  - **100M × 48 `nested`:** **`27.59 s` (`4.83 GB` VRAM)**, `GSp = 0.767`, `0 / 100M` >5% replay (`max_err = 0.23%`), `0.0` reference drift.
- **8-start random-init stability:** Median Procrustes `R²` across 8 primary benchmarks is **0.93–1.00** (`MNIST 0.983`, `FMNIST 0.989`, `Mammoth 0.988`, `Immune 0.981`, `Swiss 0.999`), vs `0.03–0.51` (mean `0.15`) for UMAP under `init="random"`.

## Known Limitations

- **Mega-scale (`N > 250,000`) caveats:** Open-space placement stays off for fitted rows, and `n_components > 32` falls back from the fused CUDA `chart_nd` kernel to the chunked portable PyTorch chart solver.
- **Determinism:** CPU fits are bit-identical for a fixed seed and thread count; changing thread counts or running CUDA fits (which use atomic-scatter local chart refinement) introduces small run-to-run coordinate jitter while preserving metric quality and global layout.
- **Design constants:** See [`docs/design-constants.md`](docs/design-constants.md) for the full constant audit (7 empirical constants eliminated in v0.5.0).

## Running Tests & Benchmarks

```bash
pytest -v
python benchmarks/unroll_battery.py --extended --seeds 0 1 2
python benchmarks/cpu_timing.py --adam --threads 8 --repeats 5 <dataset_path.npz>
```

## Citation

If you use MERIDIAN in your work, please cite it via GitHub's **"Cite this repository"** button (`CITATION.cff`) or:

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {{MERIDIAN}: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.5.0},
  url     = {https://github.com/openevidence/meridian}
}
```

## License

MIT License — see [LICENSE](LICENSE).
