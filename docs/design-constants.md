# Design constants

`MERIDIAN()` takes no data-dependent setting: every number in the benchmark tables comes
from the same default call. This page lists what the method reads off the data, what
v0.5.0 canonicalized into exact geometric or data-driven rules, and every fixed number
that remains.

## Read off the data or derived geometrically at fit time

- **Input scale**: features are centred and divided by their root-mean-square size (or
  L2-normalized onto the unit sphere for `cosine` and `correlation`).
- **Neighbour bandwidths**: one per point, calibrated on its own neighbour distances.
- **Intrinsic dimension**: a harmonic maximum-likelihood estimate from neighbour distances;
  the surface weight `(d / max(d, d_lb))^d` uses the exact output dimension `d` as its
  volume-ratio exponent (eliminating the empirical `2.5` exponent from v0.4.0).
- **Surface resolution gain**: `sqrt((d + 2) / d) - 1` (the exact radius-to-RMS ratio of
  a uniform `d`-ball, `sqrt(2) - 1 = 0.414` in 2D and `sqrt(5/3) - 1 = 0.291` in 3D,
  eliminating the empirical `0.41` constant from v0.4.0).
- **Unrolling & adaptive local patch resolution**: each connected component is charted and
  unrolled only if a flat chart explains its local distances as well as a truly flat sheet
  would. If a thin component remains unresolved after coarse and denoised charting (e.g. a
  tall 5× aspect-ratio coiled sheet whose interlayer gap is narrower than one coarse patch),
  MERIDIAN automatically retries at finer patch resolution (`min(512, max(2*M, 384), N//16)`)
  and adopts the finer partition only if a new component cleanly unrolls (closing the v0.4.0 tall 5× sheet failure at N=15k to reach 102/102 on the
  extended battery while keeping non-sheet controls strictly `alpha = 0`).
- **Macro scale & contrast**: target and map distances are divided by their mass-weighted
  median over patch pairs; in high dimensions, pair targets follow the exact analytical
  pair-distance CDF of a uniformly filled disc at each pair's mass-weighted rank,
  eliminating the empirical `0.30` contrast exponent from v0.4.0.
- **Virial heat time**: `log(M_macro)`, the natural graph mixing-time scale of the macro
  patch graph (eliminating the empirical `tau = 5` constant from v0.4.0).
- **Repulsion strength**: follows a virial balance of local forces during the descent.
- **3D near-field & sub-voxel P3M**: in 3D, the mesh kernel uses the dimension-matched 3D
  Laplacian Green's function (`1 / (sqrt(1 + r^2) * (h^2 + r^2)^(3/2))`) paired with an
  exact sub-voxel P3M correction on k-NN edges in Phase B.
- **Mega-scale chart bandwidth & seam anchoring**: chart bandwidth `h` is solved via
  dimension-free self-stopping log-Newton iteration (`d(log count)/d(log h^2)`), and each
  point's chart tether uses its own local edge support (eliminating the `2 / d` fixed-step
  heuristic and eliminating replay seam tails on 2D/3D/d-D megasets).
- **Novelty of a query**: scored against the reference's own leave-one-out distances.

## Fixed numbers that remain

Each is a dimensionless ratio or exponent, so none depends on the unit of the input.
Compared to v0.4.0 (17 constants), v0.5.0 eliminates 7 empirical constants (`0.41`, `0.30`,
`tau=5`, `2.5`, `alpha_dens=1.2 -> 1.0`, `init_radius=1.5 -> 1.0`, and `vol_exp=2/d` in
charts) and simplifies two others to clean fractions (`0.28 -> 0.25`, `0.0413 -> 0.04`). The last three
columns record the smallest and largest change from our reference v0.4.0
half-to-double sweep over eight public benchmarks (Mammoth, Swiss
roll, hierarchical tree, Hydra, Immune, MNIST, Fashion-MNIST, Heart), when the constant is
halved and when it is doubled: global distance Spearman, 15-neighbour recall, and label
silhouette.

| Constant | Value | What it sets | Global Spearman | 15-NN recall | Silhouette |
|---|---|---|---|---|---|
| `delta_res` | 0.195 | Map radius in units of the repulsion kernel width (mean spacing of points on a filled disc) | -0.012 … +0.017 | -0.087 … +0.099 | -0.024 … +0.038 |
| `gamma_macro` | 0.65 | Strength of the macro force relative to local forces | -0.035 … +0.026 | -0.019 … +0.026 | -0.132 … +0.046 |
| `n_epochs` | 260 | Length of the annealed descent | -0.029 … +0.018 | -0.040 … +0.017 | -0.080 … +0.026 |
| repulsion ceiling | 0.65 | Largest repulsion strength the virial balance may reach | -0.037 … +0.015 | -0.040 … +0.038 | -0.138 … +0.092 |
| second-phase step | 0.04 | Step length of the second phase, in units of the map radius (`1/25`) | -0.016 … +0.019 | -0.059 … +0.012 | -0.043 … +0.058 |
| macro core | 0.25 | Softening of the macro force between coincident patches (`0.5^2`) | -0.011 … +0.010 | -0.018 … +0.017 | -0.044 … +0.039 |
| patch count | 1.5 sqrt(N) | Base number of macro patches (between 48 and 384; adaptively refined up to 512 for tall coiled sheets) | -0.020 … +0.003 | -0.009 … +0.007 | -0.050 … +0.012 |
| exaggeration share | 0.25 | Share of the descent spent with exaggerated attraction (one quarter) | -0.035 … +0.009 | -0.014 … +0.004 | -0.023 … +0.012 |
| `early_exag` | 7 | Attraction multiplier in the first phase | -0.010 … +0.010 | -0.017 … +0.006 | -0.031 … +0.025 |
| virial gain | 0.12 | Rate at which repulsion follows the virial balance | -0.019 … +0.007 | -0.015 … +0.006 | -0.012 … +0.022 |
| `alpha_seed` | 0.5 | Density tempering of patch seeding (`sqrt` tempering) | -0.006 … +0.008 | -0.006 … +0.004 | -0.012 … +0.024 |

*(Default `alpha_dens = 1.0` and `init_radius = 1.0` are now clean unit scales rather than tuned constants.)*

## Not derived, and why

- **Map radius and macro strength.** No invariant of the data fixes how much room a map
  should give to neighbours versus to global distances; both ends of each dial are valid
  maps. `compression` (default 0) is the one such dial exposed for hub-and-spoke data.
- **Length of the descent & step length.** The arrangement of patches keeps moving through
  the whole second phase and settles because the step is annealed, not because a stationary
  point is reached, so there is no plateau to stop on; `0.04` (`1/25` of map radius) keeps
  explicit updates stable across short and long schedules alike.
