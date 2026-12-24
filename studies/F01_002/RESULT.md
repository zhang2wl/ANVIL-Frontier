# F01.002 | Numerical screening outcome — both fixed reduced ranks rejected

2026-12-24. Frozen plan and exclusive claim: [2ce1e19](https://github.com/zhang2wl/ANVIL-Frontier/commit/2ce1e196822469506c5ccfc7589987d8d1add7c2). Original F01.001 files are unchanged. This is a negative numerical screen, NOT a reviewed cost benchmark, production qualification, or novelty claim.

## Numerical results

All 96 arm/case combinations passed the fixed residual, compliance, force/moment and energy gates (including 12 direct references). Two grouped algebra/negative test methods passed (six SPD actions and three load-specific direct and perturbed-solution checks); receipt consistency verified separately without rerunning solves. Largest final reduced residual 9.9741e-9; largest nonreference compliance relative error 9.3026e-10. Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, single-thread OpenBLAS. Total runner wall time including isolated startup and checks 60.405 s; no paid compute.

### Primary Z load, frozen integer gates

| Free DOF | E contrast | T3 | R4Y | R5YZ | R6 | N4 | N5 | ILU/GMRES* | R4Y / R5YZ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3,072 | 1 | 62 | 48 | 46 | 37 | 91 | 91 | 5 | MISS / MISS |
| 3,072 | 1,000 | 95 | 78 | 71 | 45 | 129 | 124 | 6 | MISS / MISS |
| 10,368 | 1 | 66 | 55 | 54 | 38 | 94 | 94 | 104 | MISS / MISS |
| 10,368 | 1,000 | 101 | 88 | 82 | 56 | 124 | 122 | 96 | MISS / MISS |

*GMRES inner iterations with a different algorithm and different callback semantics; not comparable work units. All direct solves passed, no iterations to count.

- R4Y: 0/4 primary hits, 0/8 transfer retention hits. R4Y needs 29.7–73.3% more iterations than R6 on primary cases, despite beating its dimension-matched random control.
- R5YZ: 0/4 primary hits, 1/8 transfer retention hits. R5YZ needs 24.3–57.8% more iterations than R6 on primary cases. The sole transfer retention hit is 3,072 DOF, homogeneous Y (46 vs 37 steps); it is not a primary hit.
- Both reduced bases meet the dimension and dense coarse storage structural check on all 12 cases, but neither meets its preregistered iteration-retention hypothesis. This cannot be rescued by changing thresholds after measurement.

### Transfer loads (same R6/reduced comparison)

| Free DOF | E contrast | Load | R4Y | R5YZ | R6 | R4Y retention | R5YZ retention |
|---:|---:|---|---:|---:|---:|---|---|
|3072|1|Y|60|46|37|MISS|HIT|
|3072|1|TX|54|46|34|MISS|MISS|
|3072|1000|Y|91|62|45|MISS|MISS|
|3072|1000|TX|77|70|44|MISS|MISS|
|10368|1|Y|65|54|38|MISS|MISS|
|10368|1|TX|66|61|35|MISS|MISS|
|10368|1000|Y|94|68|50|MISS|MISS|
|10368|1000|TX|86|80|54|MISS|MISS|

## Diagnostic cost/memory, not scored performance

At 10,368 DOF with Z load, uniform E:

| Arm | Dense coarse bytes | Visible preconditioner/factor bytes | Whole-process peak RSS (KiB) | Measured assembly+setup+solve+check (s) |
|---|---:|---:|---:|---:|
| R4Y | 373,248 | 1,666,636 | 104,724 | 0.2029 |
| R5YZ | 583,200 | 2,192,632 | 104,748 | 0.2136 |
| R6 | 839,808 | 2,763,592 | 104,820 | 0.1903 |
| DIRECT | 0 | 110,097,800 | 296,060 | 1.0204 |
| ILU/GMRES | 0 | 66,366,164 | 195,292 | 2.3119 |

Dense-C byte reductions are exactly 55.6% (R4Y) and 30.6% (R5YZ); total process RSS is nearly unchanged for these three on this fixture. Timings are single samples, include non-equivalent callback cost, exclude interpreter startup and direct oracle generation for the iterative arms. Visible bytes for SuperLU are exposed L/U+permutations, not library-internal allocations or actual resident memory. Process RSS is a high-water mark including imports/assembly, not an incremental preconditioner measurement. No speedup assertion. The fixed generic ILU has just 5–6 GMRES inner iterations for the smaller Z cases but 96–104 for larger ones; no claim a fixed ILU setting is a globally strongest baseline.

## Decision and next question

Keep R6 intact as the current reference; reject fixed physically guessed rank reductions for this frozen case family. Even the nominal z-bending load requires more local rotational enrichment than the selected single axis or transverse pair under this construction. We do not know whether the missing directions are individually essential everywhere, whether coarse approximation quality lost by deleting them dominates, or whether a locally adaptive spectral/energy-based selection can retain the useful subspace with lower total cost. Do not infer necessity of R6 outside this fixed family. For F02, test interface-aware coarse modes against full R6 with an independently preregistered local spectral discriminator including adversarial interface geometry; do not tune rescues on these measured fixtures. F01.R still requires a genuine separate numerical reviewer before formal cost benchmarking.

## Reproduce / inspect

- Frozen [plan](PLAN.md).
- From repo root, pinned `requirements.txt`: `python -B studies/F01_002/run.py NEW_RECORD_DIR` (new directory; 240 s bound). `python -B studies/F01_002/verify.py NEW_RECORD_DIR` validates receipt decisions. Exact iteration replay on a different BLAS/platform is not guaranteed.
- [Raw manifest](../../records/F01.002/manifest.json), [test receipt](../../records/F01.002/tests.json), 12 complete per-case JSON files in the same directory. PCG history is recomputed true residual per iteration; GMRES records a preconditioned callback norm and independent final true residual. They are deliberately different trace types.
- Own run and receipt consistency verification only, not independent reviewer. The model configuration is not separately attested. No GPU or paid services used.
