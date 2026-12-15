# MERIDIAN — Multi-Scale Particle-Mesh Manifold Embedding

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/meridian/blob/main/paper/MERIDIAN.pdf)
[![PyPI version](https://img.shields.io/pypi/v/meridian-embed.svg)](https://pypi.org/project/meridian-embed/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://pypi.org/project/meridian-embed/)

**MERIDIAN** is a PyTorch + Numba manifold embedding algorithm designed to balance **local neighborhood fidelity** with **long-range global geometry** in **2D, 3D, or arbitrary dimensions**, support **Euclidean, cosine, correlation, precomputed sparse graphs, and `AnnData`**, run **faster than both default and opt-in Adam `umap-learn` on multi-core CPUs**, provide **zero-drift online `transform()` and incremental `partial_fit()`**, and scale on a single GPU to **100M+ points in ~30 seconds**.

```bash
pip install meridian-embed
```

## Benchmarks at a Glance

One single default `MERIDIAN()` evaluated across **12 public benchmarks** (8 primary + 4 held-out), native **3D** benchmarks, cosine metrics, and 100M-point scaling — jump to the [full benchmark tables ↓](#benchmarks):

| Metric | MERIDIAN v0.4.0 | `umap-learn 0.6.0` | Takeaway |
|---|---:|---:|---|
| **2D Local 15-NN Recall** (12 public sets) | **0.39** mean | 0.30 mean | **Wins 12 / 12** benchmarks |
| **2D Global Distance Rank `r`** (11 non-roll sets) | **0.74** mean | 0.46 mean | **Wins 11 / 11** (+0.28 mean lift) |
| **Native 3D Global Shape (`n_components=3`)** | **8 / 8** wins | 0 / 8 | Mammoth `R² = 0.95` vs `0.45` · Swiss `R² = 0.99` vs `0.47` |
| **Cosine Metric (`metric="cosine"`, 6 sets)** | **18 / 18** wins | 0 / 18 | Recall, 100-NN recall & global cosine `r` (up to `50×` faster on GPU) |
| **8-Core CPU Fit Time** (Mammoth / Immune / MNIST) | **1.17–1.48 / 1.69–2.31 / 2.61–3.23 s** | 3.05 / 5.31 / 8.28 s | **2.1–3.4× faster** vs default · **1.6–2.3×** vs Adam (`30/30` wins) |
| **100M × 48 Single-GPU Fit** (1× H100) | **29.8 s** (`4.82 GB` alloc) | OOM without subsampling | **`4.2×` sharper OOS `transform()`** · **6.8 ms / 10k queries** · **0 / 100M** >5% replay |

![MERIDIAN 2D gallery vs UMAP and PaCMAP](https://raw.githubusercontent.com/openevidence/meridian/main/docs/meridian-fig1-gallery.png)

![MERIDIAN native 3D benchmarks vs UMAP 3D](https://raw.githubusercontent.com/openevidence/meridian/main/docs/meridian-fig3-3d-benchmarks.png)

![CPU speed, unrolling battery, random-start stability, online novelty, and 100M scaling](https://raw.githubusercontent.com/openevidence/meridian/main/docs/meridian-fig2-cpu-stability-scale.png)

## What Is New in v0.4.0

1. **Native 3D (`n_components=3`) and general `n_components > 3` embeddings (`_nd.py`, `_charts_cuda.py`):**
   - **3D (`n_components=3`):** Rank-3 Burer–Monteiro initialization, progressive dyadic 3D FFT particle-mesh repulsion (`64³` CPU / `96³` CUDA), batched `3×3` damped Newton `transform()`, 3D EDT open-space placement, and **native 3D mega-scale streaming** with 3D Morton Z-order charts and a fused `chart3d` CUDA kernel (`3D 2M` fits in `6.0 s / 2.23 GB` with `0` >5% replay). Recovers 3D Mammoth at `Procrustes R² = 0.954` vs UMAP 3D `0.450` and wins global rank correlation on **8 / 8** public benchmarks in `1.9–2.6 s` on an H100.
   - **Higher dimensions (`n_components > 3`, e.g., 10D / 32D):** Rank-$d$ Burer–Monteiro initialization, stratified sampled Cauchy repulsion ($O(N \cdot S \cdot d)$), and batched $d\times d$ damped Newton `transform()`, beating 10D UMAP on both recall and global correlation (`Immune`: `0.276 vs 0.192` recall, `0.968 vs 0.228` global `r`, `18×` faster).
2. **Native `metric="cosine" | "correlation" | "precomputed"` + `embed_anndata()` (`_metrics.py`, `anndata.py`):**
   - Exact float64 chordal-sphere embeddings for `cosine` and `correlation` across CPU, CUDA, mega-scale, `transform()`, and `save()`/`load()`, plus sparse CSR / dense `precomputed` k-NN distance graphs with parallel Numba Dijkstra landmarks (no `N×N` densification). Beats `UMAP(metric="cosine")` on **18 / 18** recall and global cosine metrics across 6 datasets.
   - Drop-in zero-hard-dependency `meridian.embed_anndata(adata, use_rep="X_pca", metric="cosine", key_added="X_meridian")` helper supporting both `obsm` matrices and `obsp` precomputed neighbor graphs.
3. **4–7× sharper mega-scale `transform()` + incremental `partial_fit()` (`_incremental.py`, `megascale.py`, `ood.py`):**
   - Post-refinement atlas synchronization and strictly scale-invariant Weiszfeld placement jump out-of-sample 15-NN recall on 2M megasets by **4.2×** (`nested`: `0.053 → 0.225`), **2.5×** (`sheet`), and **7.1×** (`branch`) at `6–10 ms` per 10k queries, while **100M × 48** fits in **29.8 s** (`4.82 GB` allocated VRAM, `0 / 100M` >5% replay, `0.0` drift).
   - Incremental `model.partial_fit(X_new, freeze_reference=True | False)` supports zero-drift living-atlas appends (`ref_drift == 0.0`) and warm-started joint updates (`Immune` 6-batch cosine `partial_fit` reaches `0.923` purity vs `0.920` from scratch).
4. **Open developmental trajectories & constant audit (`_macro.py`, `docs/design-constants.md`):**
   - Mass-weighted median pair-scale calibration + disc-law contrast bound (zero new constants) opens outlier-heavy developmental hubs like Hydra by **`1.52–1.74×`** (`rec15 0.290 → 0.304`, `stab8 0.940 → 0.973`) and cuts Fashion-MNIST fragmentation (`1.5 → 1.3`), with an optional `compression` in `[0, 1)` knob (`default = 0.0`) for stronger trajectory opening.
5. **Zero-warning PEP 639 packaging & `conda-forge` recipe:**
   - Modern SPDX `license = "MIT"` metadata (`python -W error -m build` and `twine check --strict` emit zero warnings) plus a verified `packaging/conda-forge/recipe.yaml` and full 17-constant sensitivity audit in [`docs/design-constants.md`](docs/design-constants.md).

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

*(Note: GPU execution also works out of the box with plain `pip install meridian-embed` using pure PyTorch; adding `[cuda]` enables fused NVRTC top-k and 2D/3D chart kernels for the fastest 10M–100M runs.)*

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

# Native 3D (or arbitrary d-D) embedding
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

# Save and reload with exact transform consistency (CPU <-> CUDA portable)
model.save("atlas.meridian")
loaded = MERIDIAN.load("atlas.meridian")
Y_check = loaded.transform(X_new)
```

### Key Parameters

| Parameter | Default | Description |
|---|---:|---|
| `n_components` | `2` | Output dimensionality (`2`, native 3D FFT `3`, or general `d > 3`). |
| `metric` | `"euclidean"` | `"euclidean"`, `"cosine"`, `"correlation"`, or `"precomputed"` (sparse CSR / dense distance matrix). |
| `n_neighbors` | `15` | Local neighborhood size used for graph construction and online projection. |
| `compression` | `0.0` | Optional sub-linear macro target compression in `[0, 1)` (`0.0` = default; `0.15–0.45` opens outlier-heavy trajectories). |
| `device` | `"auto"` | `"auto"` (CUDA if available, else CPU), `"cpu"`, or `"cuda"`. |
| `seed` | `42` | Random seed (CPU fits are bit-identical for a fixed seed and thread count). |
| `init` | `"pca"` | Initialization (`"pca"` or `"random"` — both converge to the same global layout via Burer–Monteiro Gram homotopy). |
| `n_epochs` | `260` | Particle-mesh optimization steps (automatically scaled for mega-scale `N > 250,000`). |
| `grid_size` | `512` | Maximum 2D FFT grid size (progressive dyadic coarsening early for speed; `64³`/`96³` in 3D). |

<a id="benchmarks"></a>

## Benchmarks (v0.4.0)

### 2D Primary (8) & Held-Out (4) Public Benchmarks

One locked default `MERIDIAN()` across 8 primary benchmarks plus 4 held-out public datasets (`digits`, `USPS`, `KMNIST`, `Covertype 581k × 10` standardized continuous features), compared against `umap-learn 0.6.0`:

| Dataset (`N`) | 15-NN Recall (M / UMAP) | Global `r` (M / UMAP) | 15-NN Purity (M / UMAP) | Silhouette (M / UMAP) | Pieces/Class (M / UMAP) |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.773** / 0.716 | **0.963** / 0.824 | **0.967** / 0.966 | **0.30** / 0.26 | **1.8** / 2.2 |
| **MNIST** (70k) | **0.226** / 0.129 | **0.443** / 0.299 | 0.953 / **0.955** | 0.53 / **0.55** | **1.0** / 1.1 |
| **Fashion-MNIST** (70k) | **0.299** / 0.156 | **0.831** / 0.640 | **0.773** / 0.742 | 0.13 / **0.17** | **1.3** / 1.7 |
| **Human Immune** (33.5k) | **0.180** / 0.139 | **0.921** / 0.564 | **0.929** / 0.926 | **0.11** / 0.06 | **3.4** / 3.6 |
| **Hydra Atlas** (22.7k) | **0.304** / 0.250 | **0.903** / 0.340 | **0.866** / 0.864 | 0.29 / **0.31** | **1.8** / 1.9 |
| **Human Heart** (60.7k) | **0.227** / 0.166 | **0.715** / 0.556 | **0.729** / 0.725 | **-0.24** / -0.25 | **3.4** / 3.5 |
| **Cluster Tree** (30k) | **0.122** / 0.046 | **0.886** / 0.172 | **1.000** / **1.000** | **0.70** / 0.66 | **1.0** / 1.0 |
| **Swiss Roll** (15k) | **0.830** / 0.730 | 0.366 / **0.392** | 0.960 / **0.962** | 0.20 / **0.23** | **1.0** / 1.0 |
| *Digits* (1.8k, held-out) | **0.555** / 0.536 | **0.577** / 0.368 | **0.978** / 0.975 | 0.56 / **0.65** | **1.4** / 1.5 |
| *USPS* (9.3k, held-out) | **0.337** / 0.302 | **0.597** / 0.440 | **0.953** / 0.952 | 0.48 / **0.55** | **1.0** / 1.1 |
| *KMNIST* (70k, held-out) | **0.237** / 0.164 | **0.488** / 0.378 | **0.953** / 0.950 | 0.15 / **0.17** | **3.1** / 3.2 |
| *Covertype* (581k, held-out) | **0.566** / 0.230 | **0.768** / 0.485 | **0.793** / 0.758 | — | — |

### Native 3D Benchmarks (`n_components=3`, H100 vs Seeded CPU UMAP 3D)

| Dataset (`N`) | 3D 15-NN Recall (M / UMAP) | 3D Global `r` (M / UMAP) | 3D 15-NN Purity (M / UMAP) | 3D `R²` vs True XYZ | MERIDIAN GPU / UMAP CPU |
|---|---:|---:|---:|---:|---:|
| **Mammoth** (10k) | **0.753** / 0.730 | **0.978** / 0.858 | 0.966 / **0.967** | **0.954** / 0.450 | **1.9 s** / 9.0 s |
| **Swiss Roll** (15k) | **0.793** / 0.756 | **0.994** / 0.525 | 0.960 / **0.964** | **0.995** / 0.470 | **1.9 s** / 5.8 s |
| **Cluster Tree** (30k) | **0.106** / 0.058 | **0.900** / 0.146 | **1.000** / **1.000** | — | **2.1 s** / 13.4 s |
| **Hydra Atlas** (22.7k) | 0.292 / **0.293** | **0.924** / 0.314 | **0.876** / 0.874 | — | **2.1 s** / 10.1 s |
| **Human Immune** (33.5k) | **0.182** / 0.170 | **0.947** / 0.512 | **0.934** / 0.931 | — | **2.1 s** / 15.8 s |
| **Human Heart** (60.7k) | **0.241** / 0.217 | **0.787** / 0.554 | **0.736** / 0.731 | — | **2.4 s** / 28.4 s |
| **MNIST** (70k) | **0.302** / 0.241 | **0.509** / 0.297 | **0.957** / 0.956 | — | **2.6 s** / 30.6 s |
| **Fashion-MNIST** (70k) | **0.337** / 0.266 | **0.860** / 0.603 | **0.777** / 0.746 | — | **2.6 s** / 32.4 s |

### CPU Speed, Cosine, Mega-Scale & Stability Highlights

- **Warmed 8-core CPU speed vs unseeded `umap-learn 0.6.0` (30 / 30 wins):** `Mammoth` **1.17–1.48 s** (`2.1–2.6×` default, `1.6×` Adam), `Immune 33k` **1.69–2.31 s** (`2.3–3.1×` default, `1.7×` Adam), `MNIST 70k` **2.61–3.23 s** (`2.7–3.2×` default, `2.1–2.3×` Adam) with equal or higher purity.
- **Cosine metric (`metric="cosine"`, 6 sets):** Beats `UMAP(metric="cosine")` on **18 / 18** cosine 15-NN recall, 100-NN recall, and global cosine correlation metrics (e.g., `Immune 33k`: `0.174 vs 0.137` recall, `0.890 vs 0.544` global cosine `r`, `1.44 s` GPU vs `60.7 s` CPU UMAP).
- **100M-point single-GPU scaling (`100M × 48`, 1× H100):** `nested` **29.8 s** fit (`4.82 GB` allocated VRAM, `R15 = 0.214`, `purity = 1.000`, `GSp = 0.724`, `tr10k = 6.8 ms`, `0 / 100M` >5% replay, `0.0` drift); **3D 2M `nested`** **6.0–6.4 s** (`2.23 GB` VRAM, `0 / 2M` >5% replay).
- **8-start random-init stability:** Median Procrustes `R²` across 8 primary benchmarks is **0.96–1.00** (`Hydra` rose `0.940 → 0.973`, `min 0.922`), vs `0.03–0.51` (mean `0.15`) for UMAP under `init="random"`. Under UMAP's default spectral start reseeded, UMAP is steadier on `MNIST` (`0.993` vs MERIDIAN `0.978` med / `0.789` min) while trailing sharply on `Immune` (`0.716` vs `0.974`), `Mammoth` (`0.935` vs `0.991`), and `Digits` (`0.786` vs `0.988`).

## Known Limitations

- **Tall 5× aspect-ratio coiled sheets** still stay coiled on 2 of 3 seeds at `N = 15,000` (default macro patches span the interlayer gap; passing `n_macro=384` unrolls them).
- **3D on CPU** uses a `64³` grid (vs `96³` on CUDA) and takes ~16–32 s on 33k–70k sets; 3D embeddings of continuous thin surfaces (Mammoth, Swiss Roll) can appear slightly filamentous compared to 2D filled islands.
- **Mega-scale (`N > 250,000`) caveats:** Open-space placement stays off for fitted rows, `n_components > 3` skips 2D/3D Morton chart refinement (using atlas placement directly), and on `Covertype 581k` post-refine atlas sync leaves a tiny `0.0012%` (2D) / `0.018%` (3D) seam replay tail >5%.
- **Determinism:** CPU fits are bit-identical for a fixed seed and thread count; changing thread counts or running streaming CUDA fits produces small floating-point variations.
- **Design constants:** See [`docs/design-constants.md`](docs/design-constants.md) for a full 17-constant sensitivity audit.

## Running Tests & Benchmarks

```bash
pytest -v
python benchmarks/unroll_battery.py --seeds 0
python benchmarks/cpu_timing.py --adam --threads 8 --repeats 5 <dataset_path.npz>
```

## Citation

If you use MERIDIAN in your work, please cite it via GitHub's **"Cite this repository"** button (`CITATION.cff`) or:

```bibtex
@software{tarashansky2026meridian,
  author  = {Tarashansky, Alexander},
  title   = {{MERIDIAN}: Multi-Scale Particle-Mesh Manifold Embedding},
  year    = {2026},
  version = {0.4.0},
  url     = {https://github.com/openevidence/meridian}
}
```

## License

MIT License — see [LICENSE](LICENSE).
