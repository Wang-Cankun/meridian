# MERIDIAN — Multi-Scale Particle-Mesh Manifold Embedding

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI version](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/meridian-embed/)

**MERIDIAN** is a PyTorch + Numba manifold embedding algorithm designed to balance **local neighborhood fidelity** with **long-range global geometry**, unroll **general coiled 2D surfaces**, run **faster than both default and opt-in Adam `umap-learn` on multi-core CPUs**, support **zero-drift online `transform()`**, and scale on a single GPU to **100M+ points in ~32–39 seconds**.

```bash
pip install meridian-embed
```

## Benchmarks at a Glance

One single default `MERIDIAN()` configuration evaluated across **12 public benchmarks** (8 primary + 4 held-out) and 100M-point synthetic stress tests — jump to the [full benchmark tables ↓](#benchmarks):

| Metric | MERIDIAN v0.3.0 | `umap-learn 0.6.0` | Takeaway |
|---|---:|---:|---|
| **Local 15-NN Recall** (12 public sets) | **0.39** mean | 0.30 mean | **Wins 12 / 12** benchmarks |
| **Global Distance Rank `r`** (11 non-roll sets) | **0.74** mean | 0.46 mean | **Wins 11 / 11** (+0.28 mean lift) |
| **8-Core CPU Fit Time** (Mammoth / Immune / MNIST) | **1.50 / 2.14 / 3.11 s** | 3.42 / 5.59 / 8.71 s | **2.3–2.8× faster** vs default · **1.5–2.1×** vs Adam (`30/30` wins) |
| **8-Start Random-Init Stability** (median `R²`) | **0.94–1.00** (mean **0.98**) | 0.03–0.51 (mean 0.15) | Consistent global layout from random starts |
| **Coiled 2D Surface Unrolling** (50-case battery) | **49 / 50** pass (`t ≥ 0.99`) | Fails roll/hole/noise | Tall ×3, short /4, holed, noisy, roll + blobs (`0` false positives on 24 controls) |
| **100M × 48 Single-GPU Fit** (1× H100) | **31.8–38.5 s** (`4.82 GB` alloc) | OOM without subsampling | **0 / 100M** rows >5% replay · **0.0** reference drift |

![MERIDIAN v0.3.0 vs UMAP and PaCMAP](https://raw.githubusercontent.com/openevidence/meridian/main/docs/meridian-fig1-gallery.png)

![CPU speed, unrolling battery, random-start stability, online novelty, and 100M scaling](https://raw.githubusercontent.com/openevidence/meridian/main/docs/meridian-fig2-cpu-stability-scale.png)

## What Is New in v0.3.0

1. **Intrinsic-Dimension Scaling, Singularity-Free Macro Equilibrium & Heat-Kernel Virial (`meridian.py`):**
   - Continuous Levina–Bickel 2D weight `w_2d` (estimated from distinct non-duplicate 15-NN distances) adapts map resolution (`delta_eff = 0.195 * (1 + 0.41 * w_2d)`), high-D macro contrast, and density-mass attenuation smoothly—lifting `Mammoth` to `R15 = 0.772 / Pur = 0.967` (beating UMAP's `0.716 / 0.966`) while keeping `MNIST` unbroken (`1.0` piece/digit) and `Fashion-MNIST` at `1.5` pieces/class.
   - Replacing the singular macro denominator `0.02 → 0.25` with exact post-clamp mass-orthogonal radial projection (`_project_macro`) and a mass-conserving graph heat-kernel virial (`_heat_virial_operator`, replacing `_component_projector`) lifts `MNIST` silhouette `0.457 → 0.531` (CPU `0.550`), raises `Immune` recall `0.145 → 0.173` and cuts `Immune`/`Hydra` pieces to `3.4`/`1.8` (beating UMAP's `3.6`/`1.9`), keeps radial `max/q99 ≤ 1.12` across all 8 primary benchmarks, and eliminates spiky radial filaments on large imbalanced multi-density atlases (narrow ridges `25.9% → 0.94%` on 2M branching stress).
2. **Per-Component Local-Chart Geodesic Unrolling (`geodesic.py`):**
   - Each connected component of the mutual-$k$-NN patch graph independently fits a flat 2D chart to local ($\le 3$-hop) geodesics and accepts it via a self-calibrated flat-world residual test (with a diffusion-denoised retry for noisy sheets).
   - Unrolls **standard** (`t`-Spearman `0.9999`), **tall ×3** (`0.9993`), **short /4** (`0.9962–0.9998`), **holed** (`0.9995`), **small `N = 3000`** (`0.9994`), **noise 1.0** (`0.9974`), **50-D**, **S-curve**, and **multi-component roll + Gaussian blobs** (`0.992–0.9999`, blob purity `1.000`), while staying identically `alpha = 0.0` on 24 non-sheet controls (`sphere`, `torus`, `cylinder`, `saddle`, `paraboloid`, `helicoid`, `ball`, Gaussians, clusters) and all clustered benchmarks (`benchmarks/unroll_battery.py`).
3. **2.3–2.8× Faster Than Default UMAP & 1.5–2.1× Faster Than Opt-In Adam UMAP on CPU (`_cpu.py`):**
   - Vectorized per-query IVF search, Parseval/parity 2D FFT reduction, progressive dyadic mesh (`h ≤ 2·lr`, max `512²`), and fused compiled pressure win **30 / 30** alternating warmed 8-core CPU races against unseeded `umap-learn 0.6.0` (both default legacy and opt-in `compatibility_layout=False` Adam pipelines) with bit-identical CPU repeats at a fixed thread count (`benchmarks/cpu_timing.py`).
4. **4-Angle Morton Chart Refinement & Packed Query Selector (`megascale.py`, `_charts*.py`, `_atlas.py`, `_cuda.py`):**
   - On **100M × 48** synthetic benchmarks (1× H100 with optional `cuda-bindings`), fits **nested** in **31.8 s** (`R15 = 0.132`, **26.4×** v0.1 / **1.45×** v0.2, `13.4 s` full 100M replay) and **continuous sheet** in **38.5 s** (`R15 = 0.220`, **10.6×** v0.1 / **1.26×** v0.2, `19.6 s` replay), both at **4.82 GB** peak allocated VRAM (**7.38 GB** reserved) with **0 / 100M** rows moving `> 5%` of map width.
   - Blind public `Covertype` (581k × 10 continuous features) fits in **3.73 s** (`2.20 GB` VRAM, `R15 = 0.570` vs UMAP `0.230`, `Pur = 0.790` vs `0.675`, `GSp = 0.774` vs `0.485`, `0 / 581k` >5% replay).
5. **Two-Reading Novelty & Distance-Transform Open-Space Placement (`ood.py`):**
   - Separately standardizes neighborhood sparsity and relative isolation from the existing 15-NN distances (removing the whitening matrix and $N \times k \times D$ gather), beating plain 15-NN distance across multi-split averages on 4 of 5 evaluated datasets (`Immune +0.061`, `Hydra +0.044`, `MNIST +0.053`, `Fashion-MNIST +0.011` within noise; `Heart -0.012 to -0.029`; `benchmarks/novelty_splits.py`).
   - Distance-transform open-space pockets with a continuous `min(1, d_min / s)` near-reference taper place `41–48%` of unseen `Immune` and `42%` of unseen `Hydra` cells clear of fitted reference points (vs `2%` for familiar test cells), with zero perturbation discontinuities and lazy backward-compatible `MERIDIAN.load()` for v0.2.0 files on both CPU and GPU.

### API Changes Since v0.2.0
- Removed the unused `ood_whiten_power` constructor argument on `MERIDIAN(...)`.
- Updated internal helper signatures for `fit_ood_state`, `score_ood`, and `compute_developable_macro_metric`. Saved v0.2.0 `.meridian` files continue to load cleanly via `MERIDIAN.load()` (query state is rebuilt lazily on first use).

## Installation & Setup (CPU & GPU)

Requires Python `>= 3.10` (macOS, Linux, or Windows). `MERIDIAN(device="auto")` automatically uses CUDA if available and falls back cleanly to compiled multi-core CPU kernels.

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

# 2. Install MERIDIAN with optional fused CUDA kernels for maximum 10M-100M GPU throughput
pip install "meridian-embed[cuda]"
```

*(Note: GPU execution also works out of the box with plain `pip install meridian-embed` using pure PyTorch; adding `[cuda]` enables fused NVRTC top-k and chart kernels for the fastest 10M–100M runs.)*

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
from meridian import MERIDIAN

# X_train: (N, D) float32/float64 array (e.g., PCA features or embeddings)
model = MERIDIAN(device="auto", seed=42)
Y_train = model.fit_transform(X_train)          # (N, 2) float32 embedding

# Zero-drift online projection for new samples (reference points never move)
Y_new = model.transform(X_new)

# Online projection with built-in per-point diagnostics
out = model.transform_with_diagnostics(X_new)
Y_new = out["Y"]                                # (M, 2) coordinates
novelty = out["novelty"]                        # standardized sparsity + isolation novelty score
distortion = out["distortion_kl"]               # macro Cauchy-KL residual
anisotropy = out["crowding_anisotropy"]         # local sensitivity anisotropy

# Save and reload with exact transform consistency (CPU <-> CUDA portable)
model.save("atlas.meridian")
loaded = MERIDIAN.load("atlas.meridian")
Y_check = loaded.transform(X_new)
```

### Key Parameters

| Parameter | Default | Description |
|---|---:|---|
| `n_neighbors` | `15` | Local neighborhood size used for graph construction and online projection. |
| `device` | `"auto"` | `"auto"` (CUDA if available, else CPU), `"cpu"`, or `"cuda"`. |
| `seed` | `42` | Random seed (CPU fits are bit-identical for a fixed seed and thread count). |
| `init` | `"pca"` | Initialization (`"pca"` or `"random"` — both converge to the same global layout via Burer–Monteiro Gram homotopy). |
| `n_epochs` | `260` | Particle-mesh optimization steps (automatically scaled for mega-scale `N > 250,000`). |
| `grid_size` | `512` | Maximum 2D FFT grid size (uses progressive dyadic coarsening early for speed). |

<a id="benchmarks"></a>

## Benchmarks (v0.3.0)

One locked default `MERIDIAN()` across 8 primary benchmarks plus 4 held-out public datasets never used in selection (`digits`, `USPS`, `KMNIST`, `Covertype 581k × 10` standardized continuous features). Stability is reported as **median / min** Procrustes $R^2$ over **8 fully reseeded random starts (`init="random"`)** vs the PCA-seed-42 layout:

| Dataset | 15-NN Recall (v0.3 / UMAP) | Label Purity (v0.3 / UMAP) | Global Spearman (v0.3 / UMAP) | Silhouette (v0.3 / UMAP) | Pieces/Class (v0.3 / UMAP) | 8-Start Stab (med / min) |
|---|---:|---:|---:|---:|---:|---:|
| `mnist70k` | **0.226** / 0.129 | **0.953** / 0.952 | **0.446**† / 0.299 | 0.53 / **0.55** | **1.0** / 1.0 | **0.977** / 0.789 |
| `fmnist70k` | **0.300** / 0.156 | **0.773** / 0.709 | **0.831** / 0.640 | 0.13 / **0.18** | 1.5 / **1.1** | **0.993** / 0.988 |
| `immune33k` | **0.173** / 0.139 | **0.927** / 0.922 | **0.931** / 0.564 | **0.11** / 0.00 | **3.4** / 3.6 | **0.974** / 0.957 |
| `hydra22k` | **0.290** / 0.250 | **0.865** / 0.862 | **0.918** / 0.340 | 0.28 / **0.30** | **1.8** / 1.9 | **0.940** / 0.900 |
| `heart60k` | **0.226** / 0.166 | **0.729** / 0.721 | **0.716** / 0.556 | **-0.24** / -0.27 | 3.4 / **3.0** | **0.980** / 0.957 |
| `mammoth` (10k) | **0.772** / 0.716 | **0.967** / 0.966 | **0.964** / 0.824 | **0.30** / 0.26 | **1.8**‡ / 2.2 | **0.991** / 0.986 |
| `hier30k` (60 cls) | **0.122** / 0.046 | **1.000** / 1.000 | **0.889** / 0.172 | 0.69 / **0.97** | **1.0** / 1.0 | **0.966** / 0.960 |
| `swiss15k` | **0.830** / 0.730 | 0.960 / **0.962** | 0.366* / 0.392 | 0.20 / **0.31** | **1.0** / 1.0 | **0.997** / 0.990 |
| *Held-out* `digits` | **0.556** / 0.536 | **0.977** / 0.975 | **0.577** / 0.368 | 0.56 / **0.61** | **1.5** / 1.6 | **0.986** / 0.937 |
| *Held-out* `USPS` | **0.337** / 0.302 | 0.953 / **0.955** | **0.611** / 0.440 | 0.49 / **0.60** | **1.0** / 1.0 | **0.996** / 0.995 |
| *Held-out* `KMNIST` | **0.236** / 0.164 | **0.953** / 0.951 | **0.491** / 0.378 | **0.15** / 0.12 | 3.0 / **2.8** | **0.958** / 0.915 |
| *Held-out* `Covertype` (581k × 10) | **0.570** / 0.230 | **0.790** / 0.675 | **0.774** / 0.485 | — | — | 0/581k >5% replay |

*\*On `swiss15k`, intrinsic `t`-parameter rank correlation is **0.9999** (`T15 = 1.000`, flat unrolled ribbon); ambient Euclidean global Spearman drops as expected for an unrolled surface.*
*†`mnist70k` GPU seed 42 is `0.446` (5-seed GPU mean `0.456`, CPU seed 42 `0.459`).*
*‡`mammoth` GPU seed 42 is `1.82` pieces (5-seed GPU mean `1.64`, CPU seed 42 `1.55`).*

*Stability note:* Under `init="random"`, UMAP's 8-start medians are `0.03–0.51` (mean `0.15`) vs MERIDIAN's `0.94–1.00` (mean `0.98`). Under UMAP's default spectral initialization reseeded, UMAP is much steadier—beating MERIDIAN on `MNIST` (`0.993` vs `0.977` med / `0.789` min) while still trailing on `Immune` (`0.716` vs `0.974`), `Digits` (`0.786` vs `0.986`), `Swiss Roll` (`0.888` vs `0.997`), and `Mammoth` (`0.935` vs `0.991`).

### Fair Paired 8-Thread CPU Speed (Warmed, Alternating Fresh Fits ×5)
Pinned to 8 CPU cores (`taskset -c 0-7`), both methods warmed, against unseeded `umap.UMAP(n_jobs=8, random_state=None)` (`umap-learn 0.6.0`, both default legacy and opt-in `compatibility_layout=False` Adam pipelines — **30 / 30** races won, smallest single-run win `1.365×`):
- **Mammoth (10k):** **1.50 s** — **2.29×** faster than default UMAP (`3.42 s`) / **1.52×** faster than Adam UMAP (`2.27 s`)
- **Immune (33.5k):** **2.14 s** — **2.62×** faster than default UMAP (`5.59 s`) / **1.59×** faster than Adam UMAP (`3.40 s`)
- **MNIST (70k):** **3.11 s** — **2.80×** faster than default UMAP (`8.71 s`) / **2.06×** faster than Adam UMAP (`6.39 s`; all-row purity **0.958**, `Sil = 0.550`, `pieces = 1.0`)

### Mega-Scale GPU Throughput (1× H100, with optional `cuda-bindings`)
- **Blind `Covertype` (581k × 10 continuous features):** **3.73 s**, **2.20 GB** peak allocated VRAM, `R15 = 0.570` (**2.48×** UMAP), `Pur = 0.790`, `GSp = 0.774`, **0 / 581,012** rows moved `> 5%` of map width on reprojection.
- **100M × 48 Multiscale Nested Synthetic:** **31.8 s** fit (`13.4 s` full 100M replay), **4.82 GB** peak allocated VRAM (**7.38 GB** reserved), exact 15-NN recall **26.4×** higher than v0.1 (`0.005 → 0.132`, purity `1.000`, `GSp = 0.728`), **0 / 100,000,000** rows moved `> 5%` of map width (`max 1.06%`), `0.0` reference drift.
- **100M × 48 Continuous Sheet Synthetic:** **38.5 s** fit (`19.6 s` full 100M replay), **4.82 GB** peak allocated VRAM (**7.38 GB** reserved), exact 15-NN recall **10.6×** higher than v0.1 (`0.021 → 0.220`, `GSp = 0.572`), **0 / 100,000,000** rows moved `> 5%` of map width (`max 1.76%`).
- **2M Imbalanced Branching & Gaussian Null:** Branching stress eliminates spiky radial needles (`narrow ridges 25.9% → 0.94%`, `occupancy 9.1% → 17.5%`, `R15 0.076 → 0.115`, `GSp 0.934`, `0` >5% replay). Gaussian null forms one diffuse disk with no false islands (`0.036%` >5% replay in the outer radial decile).
- *Note:* `4.82 GB` is PyTorch tensor peak allocation (`7.38 GB` reserved by the CUDA caching allocator), not a minimum GPU card-size guarantee; without optional `cuda-bindings`, the mega-scale path falls back cleanly to pure PyTorch.

### Known Tradeoffs & Limitations (Disclosed Plainly)
- **Extreme roll aspect ratios:** Per-component chart unrolling passes 49 / 50 cases on the extended battery (up through `height ×3` and `/8`), failing on `height ×5` at `N = 15k` on 2 of 3 seeds because a macro patch (`≤ 384` total) exceeds the inter-layer gap. Very narrow strips (`height /4`, `/8`, slit) preserve roll order (`t ≥ 0.996`) with some gentle curving rather than strict isometry.
- **CPU vs GPU single-seed differences:** CPU and GPU use different random draw streams under the same density law; on CPU seed 42 specifically, `Mammoth` all-row purity is `0.964` (vs `0.967` GPU) and `Fashion-MNIST` is `1.7` pieces (vs `1.5` GPU), while `MNIST` CPU silhouette is higher (`0.550` vs `0.531` GPU).
- **OOD novelty & placement tradeoffs:** The two-reading novelty score beats plain 15-NN distance across multi-split means on 4 of 5 evaluated datasets (`Immune +0.061` 13/17, `Hydra +0.044` 14/17, `MNIST +0.053` 14/14, `Fashion-MNIST +0.011 ± 0.006` 8/13 within noise), while trailing plain 15-NN on `Heart` (`-0.012` to `-0.029`). Open-space placement raises unseen biological clearance (`41–48%` Immune, `42%` Hydra), at a small `0.003–0.004` (`~2%` relative) 15-NN recall cost on in-distribution test queries (`purity` rises slightly by `+0.0003–0.0009`). On streaming fits (`N > 250k`), the open-space move is gated above the maximum novelty seen during the stream, so most new points stay at local placement unless strongly out-of-distribution.
- **Mega-scale `transform()` granularity:** Reprojection stays within 5% of map width for 100% of structured 100M rows, while `transform()` runs at frozen-atlas granularity (lower 15-NN recall than the chart-refined `fit()` coordinates).
- **Determinism & Serialization:** CPU fits are bit-identical for a fixed seed and thread count (changing thread count shifts points by up to ~2.5% of map width); mega-scale `_choose_atlas` is bit-identical on both CPU and CUDA, while CUDA fits can show minor float32 atomic reduction differences across runs (up to ~3.4% of map width on 300k streaming refits). `save()` / `load()` uses Python `pickle`; load only trusted model files.

## Tests & Reproducible Benchmarks

```bash
pytest -v
python benchmarks/ablation.py <dataset.npz>
python benchmarks/unroll_battery.py --seeds 0 1 2
python benchmarks/novelty_splits.py <dataset.npz>
python benchmarks/cpu_timing.py --adam <mammoth.npz> <immune.npz> <mnist.npz>
python benchmarks/scaling.py --kind branch --n 2000000 --name branch2m --out out.json
```

## Citation

If you use MERIDIAN in your work, please cite it via GitHub's **"Cite this repository"** button (`CITATION.cff`) or:

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {{MERIDIAN}: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/openevidence/meridian}
}
```

## License

MIT License — see [LICENSE](LICENSE).
