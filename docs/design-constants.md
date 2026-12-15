# Design constants

`MERIDIAN()` takes no data-dependent setting: every number in the benchmark tables comes
from the same default call. This page lists what the method reads off the data, and every
fixed number that remains, with how much each one matters.

## Read off the data at fit time

- **Input scale**: features are centred and divided by their root-mean-square size.
- **Neighbour bandwidths**: one per point, calibrated on its own neighbour distances.
- **Intrinsic dimension**: a harmonic maximum-likelihood estimate from neighbour distances;
  it decides how far the data is from a surface.
- **Unrolling**: each connected component is charted and unrolled only if a flat chart
  explains its local distances as well as a truly flat sheet would.
- **Macro scale**: target and map distances are each divided by their mass-weighted median
  over patch pairs.
- **Macro contrast**: bounded by the pair-distance law of a uniformly filled disc at each
  pair's mass-weighted rank.
- **Repulsion strength**: follows a virial balance of local forces during the descent.
- **Novelty of a query**: scored against the reference's own leave-one-out distances.

## Fixed numbers

Each is a ratio or an exponent, so none depends on the unit of the input. The last three
columns give the smallest and largest change, over eight public benchmarks (Mammoth, Swiss
roll, hierarchical tree, Hydra, Immune, MNIST, Fashion-MNIST, Heart), when the constant is
halved and when it is doubled: global distance Spearman, 15-neighbour recall, and label
silhouette.

| Constant | Value | What it sets | Global Spearman | 15-NN recall | Silhouette |
|---|---|---|---|---|---|
| `delta_res` | 0.195 | Map radius in units of the repulsion kernel width (mean spacing of points on a filled disc) | -0.012 … +0.017 | -0.087 … +0.099 | -0.024 … +0.038 |
| `gamma_macro` | 0.40 | Strength of the macro force relative to local forces | -0.035 … +0.026 | -0.019 … +0.026 | -0.132 … +0.046 |
| `n_epochs` | 260 | Length of the annealed descent | -0.029 … +0.018 | -0.040 … +0.017 | -0.080 … +0.026 |
| repulsion ceiling | 0.65 | Largest repulsion strength the virial balance may reach | -0.037 … +0.015 | -0.040 … +0.038 | -0.138 … +0.092 |
| second-phase step | 0.0413 | Step length of the second phase, in units of the map radius | -0.016 … +0.019 | -0.059 … +0.012 | -0.043 … +0.058 |
| macro core | 0.25 | Softening of the macro force between coincident patches | -0.011 … +0.010 | -0.018 … +0.017 | -0.044 … +0.039 |
| patch count | 1.5 sqrt(N) | Number of macro patches (between 48 and 384) | -0.020 … +0.003 | -0.009 … +0.007 | -0.050 … +0.012 |
| exaggeration share | 0.28 | Share of the descent spent with exaggerated attraction | -0.035 … +0.009 | -0.014 … +0.004 | -0.023 … +0.012 |
| `early_exag` | 7 | Attraction multiplier in the first phase | -0.010 … +0.010 | -0.017 … +0.006 | -0.031 … +0.025 |
| `alpha_dens` | 1.2 | How strongly input density differences are kept on the map | -0.012 … +0.012 | -0.011 … +0.006 | -0.032 … +0.011 |
| virial gain | 0.12 | Rate at which repulsion follows the virial balance | -0.019 … +0.007 | -0.015 … +0.006 | -0.012 … +0.022 |
| surface weight exponent | 2.5 | How fast high-dimensional behaviour switches on above intrinsic dimension two | -0.004 … +0.010 | -0.017 … +0.018 | -0.022 … +0.023 |
| contrast power | 0.30 | Exponent restoring contrast to concentrated high-dimensional distances (bounded by the disc law) | -0.012 … +0.016 | -0.005 … +0.003 | -0.049 … +0.009 |
| surface resolution gain | 0.41 | Extra map radius for data that is a surface | -0.002 … +0.009 | -0.027 … +0.011 | -0.012 … +0.020 |
| `init_radius` | 1.5 | Radius of the starting map | -0.008 … +0.011 | -0.001 … +0.002 | -0.053 … +0.016 |
| `alpha_seed` | 0.5 | Density tempering of patch seeding | -0.006 … +0.008 | -0.006 … +0.004 | -0.012 … +0.024 |
| heat time | 5 | Diffusion time of the patch-graph smoothing used by the virial balance | -0.003 … +0.002 | -0.004 … +0.002 | -0.008 … +0.008 |

Reading the table:

- **Three numbers are real dials.** `delta_res` trades neighbour recall against cohesion of
  populations; `gamma_macro` trades global distance correlation against separation of
  classes; `n_epochs` is close to the knee (half is visibly worse, double gains little).
  The repulsion ceiling and the second-phase step behave like the first and third.
- **The rest move no metric on any benchmark by more than about 0.05 over a fourfold
  range**, and the heat time by less than 0.01. They are choices, not fits to a dataset.
- **The contrast power no longer matters where the disc-law bound is active**: halving or
  doubling it leaves Hydra, Mammoth and the Swiss roll unchanged to three decimals.

## Not derived, and why

- **Map radius and macro strength.** No invariant of the data fixes how much room a map
  should give to neighbours versus to global distances; both ends of each dial are valid
  maps. `compression` (default 0) is the one such dial exposed for hub-and-spoke data.
- **Length of the descent.** The arrangement of patches keeps moving through the whole
  second phase and settles because the step is annealed, not because a stationary point is
  reached, so there is no plateau to stop on. One in eight random starts on MNIST freezes
  with a population in two pieces; a longer anneal (400 steps) brings that start to the same
  arrangement as the others.
- **Patch count.** A coiled sheet whose layers are closer than one patch width cannot be
  told from a thick slab; a Swiss roll five times its usual height at 15,000 points needs
  about 384 patches (`n_macro=384` unrolls it). Doubling the default count costs Mammoth
  0.02 of global Spearman, so the default stays.
