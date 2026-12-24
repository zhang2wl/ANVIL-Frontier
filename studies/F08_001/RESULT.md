# F08.001 — SCREENED: half-rank spectral correction falsified, all solve controls qualify

2026-12-24. Exclusive claim and [PLAN](PLAN.md) committed before any numerical fixture at `ece4ebfc261decbefb8f2450ed2250071ee8241c`. One CPU-only run, no retry or changed gates. [Clean-room code](run.py), [all raw cases](records/2026-12-24/), [summary](records/2026-12-24/summary.json). This is a negative numerical screen, not independent review, a cost benchmark, an original invention of Woodbury/FFT, or a production recommendation.

## Main finding: effective defect rank, not merely a poor basis

For fixed periodic full-integration Hex8 and positive localized contrast, compared the original same-operator solves against block Fourier Green PCG, projected Green–Jacobi PCG, full periodic Galerkin geometric multigrid PCG, sparse direct, same-rank random correction, exact full defect Woodbury, and optimal rank-k defect eigenspace oracle. All six primary cases have local defect support 81 DOFs, algebraic rank r=75; budget k=37. The exact oracle whitened D=C G C^T spectrum reveals how many modes must be corrected for upper bound 3.

| n | contrast | geometric local actual max eigenvalue | same-rank random | optimal rank-37 lower bound | certified local upper | min rank needed for <=3 |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 10 | 3.587 | 6.605 | 3.262 | 59.793 | 44/75 |
| 6 | 1000 | 286.859 | 581.517 | 252.088 | 6527.032 | 75/75 |
| 8 | 10 | 3.584 | 6.141 | 3.267 | 60.036 | 44/75 |
| 8 | 1000 | 286.493 | 534.656 | 252.678 | 6554.050 | 75/75 |
| 12 | 10 | 3.583 | 6.032 | 3.269 | 60.163 | 44/75 |
| 12 | 1000 | 286.407 | 570.855 | 252.815 | 6568.117 | 75/75 |

- **Frozen rank/certificate gate 0/6 (required >=5/6).** Local deterministic subspace does beat the random correction's spectral maximum on all six, but is insufficient. Even the exact optimal rank-37 oracle misses 3 on all six. At contrast 10, 44 directions (58.7% algebraic rank) are necessary; at contrast 1000 every one of 75 nonzero defect eigenvalues exceeds 2 (minimum d=70.67–71.27), so **100% of algebraic defect rank is required** for spectrum <=3. This is a strong negative result for the entire specified rank-k PSD factor-subspace inverse correction, not just a particular local mode selection.
- Reason: in the whitened basis I+H vs I+H_k, on the kernel of the rank-k H_k denominator is I. Its intersection with the top k+1 eigenspace of H is nonempty, giving lambda_max >=1+d_(k+1). Exact D spectra and optimal correction agree with this formula; rank-needed count is number of d_i>2. This bound is for the stated reference and correction class/threshold, not a theorem against other references, nonlocal multilevel algorithms, or all low-rank representations.
- All measured spectrum bounds cover the actual maximum (no underestimate); trace upper bound is explanatory/very conservative, not adequate for cheap certificate gate. Certificate uses shared symbol inverse kernel (nine scalar inverse FFTs), local dense trace contraction, plus numerical safety margin; not a directed-rounding interval proof. Negative decision also follows from exact small D oracle, so does not depend on looseness of trace bound.

## Transfer scopes and solve validity

| transfer fixture (contrast 1000) | support DOFs | rank | allocated k | optimal lower bound | required rank for <=3 |
|---|---:|---:|---:|---:|---:|
| n12 central 4x4x4 | 375 | 369 | 184 | 488.027 | 369 |
| n6 two separated blocks | 162 | 150 | 75 | 253.652 | 150 |
| n6 full layer | 216 | 213 | 106 | 514.006 | 213 |
| n6 alternating checkerboard | 648 (whole grid) | not computed | blocked at cap 450 | not measured | not measured |

All nine feasible correction cases meet original numerical gates. Checkerboard is intentionally capped before full support dense factorization and only four standard controls run; no missing positive result implied. All 76 executed solves pass, including 48/48 primary solves, and every primary oracle/mandatory control qualifies. Max primary true residual 9.57e-11, independent element residual 9.57e-11, compliance relative error 2.34e-11; local candidate primary max true residual 8.32e-11, QoI error 1.55e-14, energy error 1.57e-14 and force balance 1.58e-16. All zero/scaled solution negatives rejected, wrong Fourier zero mode and incompatible RHS rejected, soft contrast rejected via negative eigenvalue (-0.422). Max FFT parity residual 2.54e-15, D parity (from full r probes vs Green support kernel) 7.96e-16, full correction max spectral deviation from one 5.23e-13, max solution relative disagreement of exact Woodbury vs independent sparse direct 3.69e-13.

| contrast | Green iterations (n6,8,12) | Green–Jacobi | GMG | local correction | random correction |
|---:|---|---|---|---|---|
| 10 | 21,21,21 | 19,19,19 | 21,25,24 | 13,13,13 | 19,18,18 |
| 1000 | 30,31,31 | 33,34,36 | 31,40,40 | 17,17,17 | 28,27,28 |

Reduced iterations are not speed. Each primary local and random setup uses 37 reference inverse vector probes, full Woodbury/optimal oracle 75 probes. A 13- or 17-step solve alone therefore omits more reference inverse work than uncorrected Green's 21–31 steps, before construction/certificates. Local correction persistent visible arrays grow from 259,888 B (n6) to 1,602,544 B (n12); shared local factor, Green support kernel, matrix/factor storage and setup separately recorded. At n12 central the candidate consumes 184 probes and full control 369; baseline GMG accepts in 22 iterations while candidate uses 35. These are numerical/work diagnostics, not repeated paired cold or amortized time benchmarks.

## Reproducibility, limitations, decision

Actual command `cd /tmp/frontier_f08001 && python -B run.py record_20261224`; equivalent repository command `python -B studies/F08_001/run.py NEW_RECORD_DIR`. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, one CPU thread and 2 GiB per child address-space cap. Ten cases completed, elapsed 10.702 s including startup, max RSS 342,536 KiB. Raw receipts include environment, source-derived work ledger, actual setup/solve/acceptance times, recursive/true/gap trajectories, independent element residual, QoI, energies, mean/force checks, spectra, failure/cap, visible bytes, and cumulative process peak RSS (not isolated per-arm memory). No runtime model assertion, GPU or spend. GMG is a fixed full periodic Galerkin V-cycle with symmetric damped Jacobi, not best available AMG; PyAMG absent. The reference Fourier symbol is verified against an independently assembled periodic stiffness/Pin direct solve; no equivalence to nonperiodic systems, nonlinear mechanics, different quadrature or soft inclusions. Per-arm setup fields separate correction setup from shared FFT/local/certificate work; standalone diagnostic totals charge all specified common setup. GMG hierarchy work includes its PC audit; diagnostic true residual actions counted separately. Numerical trace safety inflation is not a rigorous universal floating-point certificate. No economic claim and no independent reviewer observed.

**Decision:** F08.001 SCREENED negative. F08.002 prerequisites unmet; do not relax rank/certificate threshold or retune after data. Together with negative F06.001 and F07.001, first owner-directed three-track wave has no automatic promotion to reviewed economics. Preserve evidence; genuinely independent review or a newly authorized, materially distinct hypothesis with new ID is necessary before follow-up on this mechanism.
