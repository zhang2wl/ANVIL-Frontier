# F06.001 — SCREENED: negative spectral result; full qualified-solve comparison inconclusive

2026-12-24. Frozen [PLAN](PLAN.md) and exclusive claim were committed as `5fd7443155a6aa762df3909aaf359b3a6a36a52d` **before** running any numerical fixture. One clean-room run, no rerun, no gate changes. This is not independent review, innovation, speedup evidence, or a recommendation for production.

## Evidence

[Original runner](run.py), [raw records and machine-readable summary](records/2026-12-24/), [summary](records/2026-12-24/summary.json). All 10 fixtures completed, no timeout; 8 primary + 2 secondary, 13 arms each (130 arms). One CPU thread; child address-space limit 2 GiB; elapsed suite 6.873 s including per-case startup; largest observed per-case high-water RSS 83,480 KiB. These are screening diagnostics, not paired timing evidence. Actual execution in isolated scratch directory: `cd /tmp/frontier_f06001 && python -B run.py record_20261224` (equivalent repository command `python -B studies/F06_001/run.py NEW_RECORD_DIR`). Actual Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0; exact runtime model unverified. Environment and BLAS details in every raw case.

| n | nu | pattern | geometry lambda_min | lambda_max | spread geometry / full mass | spread ratio | matrix actions ratio* | geometry accepted |
|---:|---:|---|---:|---:|---:|---:|---:|---|
| 4 | .49 | inclusion | .0541 | 1.355 | 25.067 / 8.310 | 3.016 | 1.634 | yes |
| 4 | .49 | layer | .0781 | 1.377 | 17.632 / 6.995 | 2.521 | 1.529 | yes |
| 4 | .499 | inclusion | .0484 | 1.373 | 28.395 / 10.993 | 2.583 | 1.631 | yes |
| 4 | .499 | layer | .0658 | 1.392 | 21.162 / 8.728 | 2.425 | 1.514 | no |
| 8 | .49 | inclusion | .0603 | 1.433 | 23.775 / 10.607 | 2.241 | 1.488 | yes |
| 8 | .49 | layer | .0616 | 1.329 | 21.587 / 11.346 | 1.903 | 1.458 | no |
| 8 | .499 | inclusion | .0556 | 1.451 | 26.097 / 14.793 | 1.764 | 1.427 | no |
| 8 | .499 | layer | .0589 | 1.342 | 22.759 / 16.249 | 1.401 | 1.417 | no |

*Raw outer application ratios relative to minimum across the six preregistered practical mixed controls, including failed solves; a failed comparator does not count as an accepted winner. No timing or economic inference.

- **Rank gate** 8/8 (r=6/25 or 20/81). **Joint spectral gate** 0/8 (required >=6/8). All 8 min eigenvalues far below 0.5. Full physical pressure mass was the lowest spectral spread of all six matched practical controls on every primary. Geometry spread 1.40–3.02x full mass, exceeds maximum 1.25x on all 8. The same-rank random median is worse (30.591 vs geometry 23.267); this does not rescue the hypothesis. Local spectral median 20.220, global spectral oracle median 11.797, full mass median 10.800. Congruence eigenvalue parity max relative 9.99e-16.
- Raw geometry outer applications 1.42–1.63x minimum practical control, never <=1.10x. Even case 0 (all numerical arms and oracle accepted) fails all major spectral/outer gates. These spectra compare inverse actions with the same U and represented pressure block, independent of Krylov termination.
- All 10 negative controls passed; B full row rank and congruence checks complete. Sparse LU vs condensed direct displacement parity <=2.96e-10 on primary. However, the LU reference **fails the frozen condensed residual** on 6/8 primaries (e.g. case 7 mixed residual 1.83e-11 but condensed 3.52e-5). This is a key failure, not hidden or repaired. Penalty elimination can amplify small constraint-residual errors through W^-1. Condensed residual and mixed residual must both be checked and cannot be interchanged. The reference's final QoI/error comparisons on failed cases are diagnostic only.
- Geometry accepts 4/8 primaries (both secondaries accepted), every primary mixed true residual <=9.68e-10, but condensed residual up to 1.60e-7. Max observed relative compliance discrepancy to LU reference 7.02e-12, not a substitute for the failed condensed gate. Full mass accepts 3/8; several other arms also fail. Only case 0 meets numerical acceptance for reference and all arms. Primal SA-PCG passes the frozen residual/QoI/energy/equilibrium tests on 8/8 (relative to LU QoI, including unqualified oracle cases). Not evidence of costs; rather another reason not to promote the pressure correction.
- Full qualification/economic comparison is **inconclusive** because missing accepted comparator/reference cases. The spectral candidate specifically has a strong negative screen, even on complete case 0. F06.002 dependencies remain unsatisfied.

## Interpretation and limitations

The geometry-selected difference modes do not capture most of the low-spectrum Schur defects of this fixed U. Ritz correction rescales the selected span but leaves the complementary block and cross-coupling; an identity approximation on that complement is not spectrally adequate here. The experiment does not prove all localized pressure spaces fail. The full weighted mass already supplies off-diagonal structure without this candidate's probes. Do not claim the known Ritz correction is novel. A genuinely different candidate and an oracle/acceptance strategy that addresses penalty amplification would require a new study ID and frozen plan; no retuning this one.

The screen materializes dense matrices and two-level action/factors for tiny regular 2D cases; storage fields are visible arrays, RSS is process cumulative high water, setup includes factor builds/probes, diagnostic full spectra separate, and solve times include callback residual work. Exact full matrix spectra/oracles are diagnostic and not cost-competitive claims. MINRES raw traces are true mixed callback residuals; the internal recurrence residual isn't exported by SciPy. CG raw traces are condensed, with final original mixed checks. Reduction counts are source-derived algorithmic counts, not hardware measurements. No generalization to 3D, irregular grids, nonlinear elasticity, full AMG, GPU, or the scalar-lambda projection paper. No independently confirmed reviewer, hence SCREENED only. No automatic formal cost comparison; next eligible track F07.001.
