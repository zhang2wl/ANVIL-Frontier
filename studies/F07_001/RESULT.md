# F07.001 — SCREENED: coherent action improves, strong-control and transfer gate fails

2026-12-24. The exclusive claim and [PLAN](PLAN.md) were committed before the first fixture measurement at `75d33108144b41d1542dff968e5ece00a1490aaf`. One run, no changes to frozen gates, no retest. [Runner](run.py), [raw cases](records/2026-12-24/), [machine-readable summary](records/2026-12-24/summary.json). This is a negative hypothesis screen (full solver-comparator qualification inconclusive), not independent review or a performance/novelty claim.

## Arithmetic results

All ten frozen mesh fixtures completed: 92 ordinary/transfer probes, plus perturbed leakage negative control. 8 primary full-coherent probes; all exact integer translation identities and independently wider arithmetic oracle checks passed. All candidate local/global error certificates cover observed exact dyadic errors. No >2x canonical deterioration on any frozen probe. Numerical outcomes:

| n | material | amplitude | canonical normalized L2 error | centered + fallback | best pairwise/Dot2 normalized error | candidate/best | joint gate |
|---:|---|---|---:|---:|---:|---:|---|
| 4 | homogeneous | 2^-10 | 1.573e-17 | 1.884e-20 | 9.800e-21 | 1.923 | pass |
| 4 | homogeneous | 2^-20 | 1.781e-17 | 2.043e-23 | 1.155e-23 | 1.768 | pass |
| 4 | inclusion | 2^-10 | 2.004e-17 | 2.647e-20 | 9.971e-21 | 2.655 | fail |
| 4 | inclusion | 2^-20 | 2.362e-17 | 3.097e-23 | 1.270e-23 | 2.438 | fail |
| 6 | homogeneous | 2^-10 | 1.559e-17 | 1.416e-20 | 6.565e-21 | 2.157 | fail |
| 6 | homogeneous | 2^-20 | 1.547e-17 | 1.395e-23 | 6.217e-24 | 2.244 | fail |
| 6 | inclusion | 2^-10 | 1.737e-17 | 1.842e-20 | 7.555e-21 | 2.438 | fail |
| 6 | inclusion | 2^-20 | 1.755e-17 | 1.681e-23 | 7.584e-24 | 2.216 | fail |

- 8/8 primaries improve >=10x vs canonical: about 757–1101x at 2^-10 and 0.76–1.11 million x at 2^-20, zero fallback rows for these probes. But **only 2/8 meet joint gate** (required >=6/8): 6 cases miss the 2x best compensated/pairwise bound. Exact dyadic differences distinguish the tiny errors without interpreting longdouble roundoff as ground truth. Strong comparator includes TwoProduct product residuals, not just compensated sum.
- Across 92 probes: zero observed local/global certificate underestimation, max observed local/certificate ratio .250, global .121. Max wider oracle normalized discrepancy 9.93e-21. Negative perturbation: retaining represented leakage exactly matches oracle for uniform translation, omission has relative-to-true action error 1.0 and is rejected. Exact-real identity preserved with leakage, not by forcing element row sums to zero.
- Tapered 2^-10 face-clamped probes only achieve candidate/canonical error 0.267–0.617 (fallback 38.9–58.3%); random signs fallback 99.6–100%, checkerboard 100%. This strongly limits extrapolation to general search vectors. CSR independently assembles from the same element coefficients but rounds entry aggregation; its coherent action discrepancies to the original exact-real represented sum are nonzero, e.g. up to 4.72e-17 normalized for amplitude 2^-10. CSR is a diagnostic comparator, not the exact reference.

## Same-operator solve-compatible diagnostic

Four fixed n=4 manufactured clamped systems, same rounded RHS/diagonal PC for PCG arms. All four independent manufactured reference checks pass (max exact true residual 5.91e-17), all eight zero/scaled solution negatives rejected. 30/32 solves meet full frozen numerical gate; both failures are fixed periodic restart/RR control, not hidden. Candidate qualifies 4/4, canonical 4/4, pairwise 4/4, compensated 4/4, CSR 4/4, direct 4/4, refinement 4/4.

| nu / material | canonical iterations | compensated iterations | candidate iterations | candidate fallback rows | candidate exact residual | candidate compliance error |
|---|---:|---:|---:|---:|---:|---:|
| .30 / homogeneous | 50 | 50 | 50 | 99.15% | 8.05e-11 | 2.52e-12 |
| .30 / inclusion | 64 | 64 | 64 | 95.32% | 6.82e-11 | 1.97e-14 |
| .49 / homogeneous | 152 | 152 | 152 | 98.85% | 6.85e-11 | 1.47e-12 |
| .49 / inclusion | 195 | 191 | 194 | 95.84% | 2.97e-11 | 9.82e-13 |

RR at nu=.49 hits the 600-iteration cap: exact residuals 4.71e-9 and 9.91e-5, first still fails frozen successful-stop requirement, second also violates residual/QoI. This simple periodic restarted RR is not the original adaptive van der Vorst/Ye algorithm, whose full paper was not retrieved. Not evidence of superiority over a strong adaptive RR. No changes or retries. All candidate energy/force/moment checks pass. Actual Krylov search directions require almost universal compensation despite manufactured coherent probes having no fallback. Candidate does not meaningfully reduce iterations versus qualified canonical or compensated control. No end-to-end speed or cost inference; full qualification comparison inconclusive from RR failure.

## Resources, limitations and next decision

Actual scratch command `cd /tmp/frontier_f07001 && python -B run.py record_20261224`; repo equivalent as in PLAN. Python 3.12.16 / NumPy 2.3.5 / SciPy 1.17.0, extended longdouble 63 fraction bits confirmed, one CPU thread and 2 GiB child address-space cap. Suite elapsed 8.009 s including subprocess startup, max RSS 90,004 KiB. Raw per-case versions, setup/solve/acceptance times, true/recursive residual and gap samples, operator/PC/restart counts, fallback counts, probe errors, oracle/certificate maxima, raw failed controls, physical acceptance. Exact runtime model unconfirmed. No GPU or expenditure.

The implemented candidate computes centered terms and bounds for all rows before masked fallback, and its storage/operations ledger reports visible arrays (not Python integer payload) and selected dominant logical operations, not a full instruction/allocator ledger. RSS captures actual process high water. Bounds rely on standard normal-range arithmetic; explicit safe-range assertions cover stored inputs/products/row action in probe execution, and numpy floating-point error checks cover the run, not exhaustive proof of every intermediate on other hardware. Probe receipts preserve per-probe norms/subset norms, measured certificate maxima and controls rather than full per-node vectors; fixture and reference regeneration deterministic. Diagnostic timings include Python/NumPy allocation and checking; not paired cost measurements. No implicit claim of bitwise CSR equivalence, fused-multiply-add, production efficiency, general 3D solver convergence, or priority over prior REA (full paper not available).

**Decision:** fail frozen joint arithmetic gate despite compelling known centering effect on specially coherent vectors. Full solver comparison also inconclusive due failed RR arms. F07.002 remains gated; no threshold relaxation or automatic follow-up tuning. Next ready track F08.001. Independent reviewer still required for any positive claim; no promotion.
