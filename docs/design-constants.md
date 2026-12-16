# Design Constants & Zero-Creep Architecture (v0.6.0)

`MERIDIAN()` requires **zero dataset-specific tuning knobs**: every benchmark number in
`README.md` comes from the same default call. In **v0.6.0**, every bespoke multi-tier
decision ladder, silent estimator split, and discontinuous regime cliff identified by
line-by-line source audit was removed and replaced by a single continuous mathematical
formulation.

## Unified Continuous Rules (Zero Bespoke Branches)

- **Developable-sheet macro metric (`geodesic.py`)**: One single pass on the symmetric
  mutual-kNN patch graph (`MIN_MUTUAL = 2`) computes four dimensionless RMS length ratios
  per connected component (with `>= 6` patches and `>= 4`-neighbor coplanarity check):
  global chart distortion `e_chart`, local edge distortion `e_edge`, out-of-2D-tangent-plane
  thickness `e_thick`, and extrinsic bending `e_bend`. The blend weight is one zero-constant
  equation:
  `alpha = sqrt(max(0, 1 - (e_chart + e_edge + e_thick) / e_bend))`.
  All Laman/Euler edge-count vetoes (`2n-3`, `3n-6`, `6n-12`), `TOL = 0.01`, quartic gates,
  denoised retries, `exactly-one-piece` vetoes, and finer-patch adoption ladders from
  v0.5.0 have been removed.
- **Pure analytical disc-law macro target (`_macro.py`)**: High-dimensional pair targets
  follow the exact pair-distance CDF of a uniform disc at each finite pair's mass-weighted
  rank (`(1 - blend) * x + blend * disc`), with zero `power == 1` clamp cliff. Disconnected
  pairs in precomputed graphs remain `inf` with zero macro weight (no fabricated
  inter-component distances and no landmark-0 fallback for isolated nodes).
- **Fixed particle-mesh grid & exact bounding box (`primitives.py`, `_nd.py`)**: Every
  training epoch and the frozen query grid share the exact same grid resolution (`512²` in
  2D, `80³` in 3D by default) and the exact bounding box `[min - pad, max + pad]` — no
  `N > 2000` tail-trimming cliff, no dyadic coarsening cliff, and no out-of-bounds decay
  patch during fitting. Frozen query lookups outside the box decay smoothly as
  `1 / (1 + d_out²)` (`C⁰` continuous, no hard zero wall).
- **Unified online placement & novelty (`ood.py`, `megascale.py`)**: One scale-invariant
  perplexity-calibrated Weiszfeld placement solver and one reference-null rank novelty law
  run identically across all dataset sizes (`N = 4` to `100M+`), with no `_atlas_sharp` or
  `_stream_max` splits across `atlas_size` (default `200,000`, configurable via
  `MERIDIAN(atlas_size=...)`). Dimension-independent verified-clearance open-space search
  (`fit_open_space_nd`) runs uniformly for all `d >= 3`.
- **Unified local chart refinement (`_charts.py`, `_charts_cuda.py`, `_cpu.py`)**: Identical
  `512`-point chart width and `20` refinement steps run on both CPU and CUDA across all
  dataset sizes `N >= 4` and all output dimensions `d >= 2`.
- **Smooth Phase-B radius ramp (`meridian.py`, `_incremental.py`)**: Continuous saturation
  damping `w_ramp = 1 - max(0, vir_scale) * (beta / beta_cap)^4` replaces the discontinuous
  `beta < 0.98 * beta_cap or vir_scale <= 0` toggle. Incremental `partial_fit()` relaxes
  every batch size `M >= 1` uniformly with no small-batch skip cliff.
- **Honest k-NN dispatch (`primitives.py`)**: `ivf_knn` uses exact blocked GEMM on CUDA
  (and on CPU whenever `M_ivf <= n_probe`) and approximate inverted-list search
  (`n_probe = 32`, `96–99.98%` exact recall on structured benchmarks) on CPU when `M_ivf > n_probe` — a pure
  runtime/memory scaling path with no arbitrary `N > 4,000` jump.

## Principal Fixed Dimensionless Constants Remaining

Key dimensionless algorithmic ratios and defaults (independent of input units; internal numerical floors such as `1e-12` and kernel tuning constants live in source):

| Constant | Value | Role |
|---|---:|---|
| `n_neighbors` | `15` | Local k-NN graph size |
| `n_epochs` | `260` | Annealed optimization steps (25% Phase A, 75% Phase B) |
| `early_exag` | `7.0` | Phase-A local attraction multiplier |
| `delta_res` | `0.195` | Target inter-point spacing scale (`rms_target`) |
| `gamma_macro` | `0.65` | Global macro coupling weight |
| `beta_cap` | `0.65` | Upper bound on adaptive repulsion strength |
| Phase-B base step | `0.04` | Cosine-annealed step size in units of `R_rms` |
| Coercive tail weight | `0.01` | Pseudo-Huber tail on k-NN attraction |
| P3M sub-voxel ratio | `h / 2.5` | Exact 3D Coulomb near-field sub-voxel softening |
| Chart width / steps | `512` / `20` | Unified overlapping Morton local chart refinement (CPU & CUDA) |
| Chart log-Newton tol / deriv floor / clamp | `0.02` / `0.15` / `±2.5` | Self-stopping chart bandwidth solver convergence guard |
| `atlas_size` | `200,000` | Memory/runtime streaming threshold for mega-scale fits |
| `grid_size` (2D / 3D cap) | `512` / `80` | Fixed FFT particle-mesh resolution |
| `n_probe` (CPU IVF) | `32` | Inverted lists probed on CPU when `M_ivf > 32` |
