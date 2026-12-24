# F04 | Exact R6 transfer representation — structural gate met, capacity and time not validated

2026-12-24 PT. Frozen [PLAN](PLAN.md), claim commit [5ba916472c91d1ad478c89028faeb741b7a0ee7a](https://github.com/zhang2wl/ANVIL-Frontier/commit/5ba916472c91d1ad478c89028faeb741b7a0ee7a). This is a clean-room screen of a classical factorization of SA, not discovery of a new convergence algorithm. All four controls use the same R6 space, full discrete stiffness, smoother and exact coarse solve. Neither F01.002's failed reductions nor F06–F08 screens are reopened.

## Decision

All 24 iterative arms and their independently computed sparse-direct reference solutions qualified; 24/24 parity checks and perturbation rejection passed. Maximum true residual 9.204e-9; QoI relative discrepancy 1.158e-12; energy discrepancy 1.159e-12, normalized force 1.225e-11, moment 6.413e-12. Largest relative parity discrepancy 3.214e-12. The wrong-order restriction negative control at n=8 contrast 1000 had max 0.08526 relative discrepancy and was rejected. Receipt check only, not independent numerical review.

The frozen **resident structural ledger** gate hits 4/4 primary cases (required >=3/4), and all four arms have identical PCG steps in every fixture. No primary ledger ratio >0.75. Small negative/ordinary cases (n=4, one aggregate) cost 1.408x on this ledger. BSR single-storage is the lower-byte explicit baseline in every case.

| Free DOF | E contrast | Coarse DOF | PCG steps, all arms | Explicit BSR P + factor bytes | Repeated Q + factor + scratch bytes | Ratio | Ratio incl. common reduced K, J | Diagnostic total time ratio vs fastest explicit |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|192|1|6|25|10,020|14,112|1.408|1.041|0.888|
|192|1000|6|30|10,020|14,112|1.408|1.039|0.978|
|1536|1|48|35|168,484|64,512|0.383|0.904|1.128|
|1536|1000|48|58|168,484|64,512|0.383|0.905|1.324|
|5184|1|162|36|823,076|343,584|0.417|0.884|1.809|
|5184|1000|162|61|823,076|343,584|0.417|0.885|1.787|

**No economic win.** At 5,184 DOF the repeated template is just 9,216 bytes rather than 613,124 bytes for *single* BSR transfer. But the coarse factor is 209,952 bytes, plus the candidate conservative incremental scratch (124,416). Including common assembled reduced K and J, modeled savings shrink to ~11.5%; process RSS at solve end is essentially unchanged (about 91,500 KiB). Actual candidate setup creates dense work batches, coarse matrix/symmetrization/factor arrays; process RSS includes assembly high-water. The formula is not a peak-RSS promise; it intentionally excludes common work arrays and other Python/library state. Direct-reference acceptance RSS also includes sparse factorization and full uneliminated K. Diagnostic time includes assembly + setup + solve with history + final acceptance check, excludes oracle solve (separately recorded) and separate parity diagnostics; single samples are noisy, not paired repeated economics. In all four primary runs the candidate's diagnostic time is larger than the fastest explicit arm (1.13–1.81x). No speed claim.

## Capacity and work derivation

Let N be free scalar DOF, g=N/192 groups, m=6g=N/32, when all groups are complete and geometrically identical. Exact operator P=(I-JK)Q, Q=I_g tensor T; transposition requires Q^T(I-KJ). This factorization neither changes the represented Galerkin C nor the exact two-grid correction. Storing T costs 192*6*8=9,216 bytes, independent of g; its repeated action still costs O(N) operations. The bound assumes aggregate-major ordering, identical unit spacing and full disjoint blocks; arbitrary numbering, incomplete/distorted aggregates, nonuniform spacing or eliminated components require mapping or new local bases and a new screen.

For a regular Hex8 stencil extending one node in each axis, a node's stencil touches at most 2 distinct aggregate indices per direction (8 aggregates overall). A 3x6 dense FP64 block is 144 bytes plus 4-byte column index. With 4-byte row pointers the single-storage BSR P upper bound is (8*(144+4)+4)*(N/3)+4 = 396N+4 bytes, conditional on these index widths; 64-bit global indexing can raise it. Actual boundary/interior supports may be much smaller. At m=N/32 a full dense FP64 Cholesky array alone uses 8 m^2 = N^2/128 bytes (matrix/factor storage, not peak setup).

| Ideal scalar DOF (rounded for blocks) | m approx. | Single BSR P upper bound | T + 3N FP64 scratch | dense stored C factor alone |
|---:|---:|---:|---:|---:|
|1,000,000|31,250|396 MB|24 MB|7.8125 GB|
|1,000,000,000|31,250,000|396 GB|24 GB|7.8125 PB|

Decimal units, analytic only, no large run. This one-level dense coarse solve fundamentally cannot scale to the intended large problem; exact C factor must itself be represented and solved with a scalable sparse or multilevel algorithm with charged construction. Full C may be sparse before dense factorization, so this is not a lower bound on all possible coarse solvers. Streaming coordinate probes costs 3m fine-operator column applications (batch 8), versus 2m counted sparse multiplication columns for explicit Galerkin. These are *equivalents by column*, not equal actual work units (sparse multiplication exploits support). Both are too expensive if implemented as global probes when m grows.

Each one-pre/one-post PC application uses 2 K actions for smoothers and the explicit transfer pair; implicit transfer adds exactly two further K actions. Including outer CG one K action, 3 becomes 5 excluding trace checks; trace independently adds one K per iteration. A necessary per-PC time break-even under matched coarse solve is t(P)+t(P^T) >= t(Q)+t(Q^T)+2t(K)+t(extra diagonal/vector work). Even if this condition holds, cold setup must be amortized: for fixed accepted iteration count k and r RHS, compare setup delta plus r*k times PC-action delta, including all acceptance/failure costs. No such timing win established; eliminating K storage via a matrix-free fine action could raise or lower its cost, not measured here.

## Reproduction and limitations

- From repo root with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, single-thread BLAS: `(ulimit -v 2097152; OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 180s python -B studies/F04/run.py NEW_RECORD_DIR)`. Per-arm 30s timeout; 24 isolated subprocesses, measured wall 11.132s. `python -B studies/F04/verify.py NEW_RECORD_DIR` recomputes the receipt gate without executing solves.
- [Raw manifest](records/2026-12-24/manifest.json), [summary](records/2026-12-24/summary.json), per-fixture/arm records include true and recursive trajectories, oracle, checks, application counts, timing, visible bytes, RSS and environment. No model identity independently attested, no GPU or paid services.
- PLAN says "unit-cube" and also explicitly unit index spacing/rectangular box; the code uses the latter as specified: physical dimensions (n,n-1,n-1), not rescaled unit cube. The small comparison is a full-R6 explicit two-grid strong matched representation baseline (CSR/BSR plus direct reference), not tuned production SA/GMG. The fine stiffness is **assembled**; only the transfer is implicit. Actual BSR implementation keeps a separate transpose, but scoring deliberately favors single BSR storage. Candidate setup/solve avoids materializing Q and P; separate untimed parity diagnostics build them. Direct reference is computed separately per arm and not an extra independently authored implementation of FEM assembly. The tests establish algebraic/numerical parity for the represented operator, not continuum discretization accuracy or cross-platform replay.
- Next decision: retain this as SCREENED structural feasibility only; no formal economics, claim of innovation, scaling or promotion. The costly full C solve and probe ledger rule out treating transfer savings alone as a scalable solver. A genuinely independent reviewer must check parity and ledger before discussing any further authorized research. Do not change thresholds or open new tracks automatically.
