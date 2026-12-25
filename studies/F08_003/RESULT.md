# F08.003 — SCREENED (negative joint gate): layer-aware reference reduces required rank, but half-rank certificate fails
2026-12-24. Owner-authorized distinct follow-up. Exclusive claim and frozen [PLAN](PLAN.md) committed **before** fixture measurement at `c2195c4f2d6818529f1dea725fdb3fb8eb16516a`. One execution; no reruns, no thresholds/fixture changes. [Runner](run.py), [raw per-case receipts](records/2026-12-24/), [machine-readable summary](records/2026-12-24/summary.json), [SHA-256 receipt](records/2026-12-24/manifest.json). These are SCREENED results, not independent review, evidence of cost advantage, or discovery of layer-wise Fourier separation/Woodbury.

## Decision and numerical evidence
All 10 fixtures completed. **96/96 primary and 144/144 executed solves** passed the preregistered residual, QoI, energy, balance and mean gates; no missing mandatory primary arm. Every reference inverse and spectrum/parity audit passed; all measured spectra below their trace upper certificates. Peak reference inverse parity error 2.87e-11 vs frozen 1e-10. Max primary true sparse residual 9.99e-11, independent element residual 9.99e-11, compliance relative error 9.18e-12, energy 9.18e-12, normalized force balance 9.54e-17, mean relative 1.63e-16. Exact full Woodbury agrees with independent original sparse direct to <=1.97e-12 relative on primaries. All negative controls passed; no modified PDE.

| n | Layer contrast L | Required rank homogeneous | Required rank layered | Optimal layered rank-37 upper | Candidate actual upper | Candidate trace certificate |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10 | 141 | 56 | 4.587 | 5.417 | 96.926 |
| 4 | 1000 | 141 | 58 | 4.871 | 5.783 | 105.449 |
| 6 | 10 | 321 | 58 | 4.604 | 5.322 | 98.378 |
| 6 | 1000 | 321 | 58 | 4.837 | 5.687 | 107.281 |
| 8 | 10 | 569 | 58 | 4.633 | 5.318 | 98.806 |
| 8 | 1000 | 573 | 58 | 4.846 | 5.683 | 107.952 |

The layer-min reference changes the reference operator itself (same original K); rank-needed means number of eigenvalues d>2 of C G C^T, so that the exact spectral correction would have upper bound <=3. Algebraic layered defect rank 75 in all primary cases; homogeneous algebraic rank 141/321/573. The surviving defect is the fixed positive 2x2x2 patch with factor-ten stiffness increase above its local layer, not zero. **Rank shrink and measured candidate vs both equal-rank homogeneous local/random gates each pass 6/6**. The required rank falls by 58.9–89.9% versus homogeneous; nevertheless still 56–58 of 75 local modes (74.7–77.3%) needed. Even optimal rank-37 upper is >3 on 6/6. The actual local rank-37 candidate misses the bound 3 in every primary, and its trace certificate is much looser still. Therefore **joint gate 0/6 vs required >=5/6**, negative even ignoring trace looseness. Not merely a poor basis: by the fixed rank-class minmax bound the ideal rank-37 choice also fails. Do not retune rank or raise threshold. No cost follow-up qualified.

## Strong matched control and scope
All computations solve original full-integration periodic Hex8, same gauge/precision/QoI. Strong controls: exact homogeneous Green, projected Green-Jacobi, Galerkin geometric MG (PyAMG unavailable), independent sparse LU, separate exact layer-min/mean/harmonic/max inverses with PCG, homogeneous and layer local/random/optimal matched-rank and full Woodbury.

| n,L | Green iters | Green-Jacobi | GMG | Layer-min alone | Layer-local rank 37 | Homogeneous-local rank 37 |
|---|---:|---:|---:|---:|---:|---:|
| 4,10 | 40 | 24 | 24 | 21 | 15 | 28 |
| 4,1000 | 50 | 25 | 25 | 21 | 15 | 35 |
| 6,10 | 49 | 31 | 26 | 23 | 15 | 35 |
| 6,1000 | 62 | 38 | 26 | 22 | 16 | 45 |
| 8,10 | 54 | 37 | 33 | 23 | 15 | 39 |
| 8,1000 | 73 | 50 | 35 | 22 | 15 | 52 |

These are iteration counts, **not speedups**. Candidate adds 37 costly reference inverse probes plus local dense factorization and kernel/certificate; standalone layer min already accepts in 21–23 iterations. Candidate persistent correction visible arrays 124,912–522,736 bytes *in addition* to layer reference matrix/inverse bytes 196,984–1,844,692; kernel and transient arrays recorded separately. Dense per-frequency inverse storage scales O(n^4), not a claim of scalable line factors. Every full oracle charges full r reference probes. Cost timings are single diagnostic measurements including trace checks, not independent paired economic evidence.

Transfer and negative controls: pure-layer exact inverse solves in 1 iteration (known separation, unscored). Isolated block has min layer E=1 everywhere; both references require 75/75 and identical spectral bounds within rounding. The hole/puncture collapses a whole slice to weak reference: residual rank 240; optimal rank-120 bound 9.843; actual local upper 599.367, worse than same layer random 409.357. Layer-min alone takes 222 iterations vs 27 GMG, and candidate 107 vs 28 homogeneous-local despite rank shrink. This is a severe scope failure, not cost comparison. Checkerboard min also homogeneous, support 648 exceeds frozen cap 600; only eight reference/standard arms (all pass), no correction claimed. Soft/indefinite local update rejected for PSD class. Wrong zero modes, incompatible constant RHS, zero/scaled solutions rejected.

## Method boundaries and reproduction
Layer-wise reference separation is prior art; 2025 Manaev/Lisitsa full text eqs. (8)–(11) scalar FD tridiagonal reduction and Ito/Toivanen 2007 eqs. (3.8)–(3.10) layered separable/sparse defect are not novel. Their settings differ from periodic vector FE. 2026 Manaev/Lisitsa expanded article full equations unavailable; abstract/excerpts alone no priority claim. The experiment answers a narrower new hypothesis about rank/certificate on specified static 3D periodic Hex8. Real-arithmetic PSD trace bound uses numerical safety slack, not formal floating point enclosure; exact measured minmax oracle establishes the negative independent of the loose bound.

Actual scratch command `cd /tmp/frontier_f08003 && timeout 310s python -B run.py record_20261224`; repo equivalent as frozen PLAN. Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0, one BLAS thread and 2 GiB child address-space limits, 8.710 s measured runner suite wall, max 226,220 KiB cumulative child peak RSS; no GPU / paid expenditure, runtime model unverified. Raw receipts contain true/recursive/gap histories, counts, full spectra, original acceptance, environment, factor/array ledger, setup/solve/acceptance diagnostics and per-case peak. Dense structured reference blocks extracted from sparse reference assembly and inverted via eigendecomposition; no optimized cyclic-block tridiagonal factorization. Some shared data (profile scan/retained other arms) are not isolated per arm; timings and cumulative peak RSS cannot support a formal end-to-end comparison. Full primary inverse parity checked by pin LU; no universal guarantee for nonperiodic, non-layered, varying Poisson ratio, large scale or nonlinear systems.

**Final status SCREENED negative.** No independent reviewer observed. This sharply narrows where the layer reference is worth considering, but neither F08.002 nor a different economics task may advance; keep original F08.001/F08.002 outcomes unchanged. Any materially different new hypothesis/implementation requires new authorization and study ID; no automatic extension.
