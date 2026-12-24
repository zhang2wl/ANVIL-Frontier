# F01.001 | Do local rotations earn their cost?

Fixed before the first solve, 2026-12-24 PT. A screening experiment for Challenge 01.
The baseline is deliberately simple. This is a reproduction of a known design principle.
The rigid modes of an unconstrained three-dimensional body include three rotations.
Our cantilever is clamped, so its reduced matrix has no global rigid nullspace.
The question is whether six *local* candidates help beyond the extra dimension alone.

## Prediction and decision

At both 16×7×7 and 24×11×11 elements, for homogeneous material, expect R6 to use
at least 20% fewer iterations than both T3 and matched-width N6. Require all three
to pass the numerical checks to score each comparison. Compare iteration counts as
integers (5 k_R6 <= 4 k_other). A miss defeats this prediction. Record insufficient
evidence separately if a control fails. A second, deliberately harder layer test at
E contrast 1000 measures whether the effect survives. Never pool the two regimes.
Do not claim an efficiency win unless setup, memory, and per-solve costs also justify
it in a later matched experiment. If iterations improve but costs rise, test a reduced
basis against R6 before scaling. If the material contrast defeats all arms, examine
interface-aware modes. Retain all failures. No rescue retuning on these observations.

## Fixed experiment

* Unit brick spacing. Dimensions (8,3,3), (16,7,7), (24,11,11) with 384,
  3,072 and 10,368 free scalar unknowns. These shapes are similar, not identical.
  Linear isotropic fully integrated Hex8, nu = 0.30, x=0 fixed, total -1 in z
  split equally among x=nx nodes. Uniform E=1 or E=1000 for element j<ny//2
  and 1 elsewhere. Index j starts at zero. No geometric or material nonlinearity.
* Fixed disjoint 4×4×4 free-node aggregates in lexicographic spatial blocks.
  T3 = three translations. R6 = T3 plus three rotations about the block centroid.
  N6 = T3 plus three Gaussian directions, NumPy default_rng seeded 20261224
  per fixture, iterating blocks in sorted order. Orthonormalize each local basis.
* For all arms use one identical smoothed aggregation step P=(I-SK)P0,
  S=diag(0.9 / (max row absolute sum of D^-1 K) / D_ii), D=diag(K).
  Pre- and post-apply one weighted Jacobi step around an exact Galerkin coarse
  correction, dense Cholesky on P^T K P. This is a small two-level CPU test.
  Auxiliary Jacobi-only PCG with inverse diagonal is a weak baseline.
* FP64 zero start, SciPy CG rtol=1e-8, atol=0, cap 500. Recompute ||b-Kx||/||b||
  from the assembled free system outside CG, require <=1e-8, finite data,
  successful termination and relative mean tip displacement discrepancy <=1e-5
  against direct sparse solve on that same system. A recursive pass missing the
  recomputed gate is a failure. Report minimum and final true residuals.
* Record timings once for diagnostics only. Explicit true-residual callback overhead
  is included. Report transfer nnz, coarse dimension and dense matrix bytes, not
  peak memory. Do not infer speedups or mesh independence. No ANVIL mainline data.
