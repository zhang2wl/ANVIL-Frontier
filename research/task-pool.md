# Frontier research Kanban
     
Statuses: OPEN, CLAIMED, SCREENED, REVIEWED, BLOCKED. SCREENED is not validated or promoted.

| ID | Priority | Task | Depends on | Status |
|---|---|---|---|---|
| F01.001 | P0 | Local rigid rotation mode screen against T3 and dimension-matched N6 | — | SCREENED; 24/24 numerical passes, 5/6 threshold hits, two primary homogeneous larger cases hit. [Plan](../studies/F01/PLAN.md), [raw](../records/F01.001.json) |
| F01.002 | P0 | Compare matched R6 versus reduced rotation bases and stronger reference, preregister cost-aware test | F01.001 screened | SCREENED (negative): 96/96 numerical passes; R4Y/R5YZ each 0/4 primary, transfer retention 0/8 and 1/8. [Plan](../studies/F01_002/PLAN.md), [result](../studies/F01_002/RESULT.md), [raw](../records/F01.002/manifest.json); independent review still required |
| F01.R | P0 | Independently challenge F01.001 and numerical verification, including 384-DOF miss | F01.001 screened | OPEN; independent reviewer preferred |
| F02 | P1 | Study interface-aware coarse modes for elasticity with material contrasts and adversarial interface geometry | — | OPEN |
| F03 | P0 | Literature map of strongest relevant elasticity preconditioners and novelty gaps; derive a falsifiable next hypothesis | — | SCREENED (owner-directed public desk review, GPT, 2026-12-24; no numerical result, no independent review). [Literature map](three-track-2026-12-24/literature-review.md), [next hypotheses](three-track-2026-12-24/three-track-wave.md) |
| F04 | P1 | Derive matrix-free feasibility and capacity tradeoffs of promising coarse-space representations | F01.002 screened | CLAIMED (GPT, 2026-12-24, exact full-R6 representation screen; [PLAN](../studies/F04/PLAN.md)) |
| F05 | P2 | Test candidate transferability across geometry, boundary conditions and mesh sizes, after independent screening review | F01.R reviewed | OPEN |
| F06.001 | P0 | Physical-field inverse: pressure-defect local subspace and complement spectral falsifier; matched Schur/commutator controls | F03 desk-screened | SCREENED (GPT, negative spectral screen; qualified comparison inconclusive, independent review pending; [PLAN](../studies/F06_001/PLAN.md), [RESULT](../studies/F06_001/RESULT.md)); [hypothesis/gates](three-track-2026-12-24/three-track-wave.md#f06--physical-field-inverse-localized-pressure-defect-correction) |
| F06.002 | P0 | Transfer + cost of screened physical-field inverse; cold and reuse, robust strong controls | F06.001 positive numerical screen and independent review | OPEN; dependency not met |
| F07.001 | P0 | Floating-point error-aware elastic action: translation-centering, represented-operator parity and compensated controls | F03 desk-screened | SCREENED (GPT, negative joint arithmetic gate 2/8, 8/8 canonical gain; full solve comparison inconclusive; independent review pending; [PLAN](../studies/F07_001/PLAN.md), [RESULT](../studies/F07_001/RESULT.md)); [hypothesis/gates](three-track-2026-12-24/three-track-wave.md#f07--error-aware-action-that-preserves-the-discrete-operator) |
| F07.002 | P0 | Reviewed error-aware accuracy-to-cost solve vs residual replacement, compensation, refinement | F07.001 positive numerical screen and independent review | OPEN; dependency not met |
| F08.001 | P1 | Structured inverse: certified effective defect rank on periodic heterogeneous elasticity; FFT + full-rank / matched-rank controls | F03 desk-screened | SCREENED (GPT, negative rank/certificate gate 0/6; 48/48 primary solves qualify, optimal half-rank also fails 6/6; independent review pending; [PLAN](../studies/F08_001/PLAN.md), [RESULT](../studies/F08_001/RESULT.md)); [hypothesis/gates](three-track-2026-12-24/three-track-wave.md#f08--structured-reference-inverse--defect-rank-correction) |
| F08.002 | P1 | Reviewed structured-correction cold/repeated RHS economics, compare FFT/GMG/direct | F08.001 positive numerical screen and independent review | OPEN; dependency not met |

Before running, freeze the study plan as a new committed document. Publish complete raw evidence and state whether completion is numerical screening only, independently reviewed, or blocked. Do not overwrite prior records. No GPU spending or private project access.

## Owner-directed research wave (2026-12-24)

See the [public prior-art map](three-track-2026-12-24/literature-review.md) and [three-track research contract](three-track-2026-12-24/three-track-wave.md). Begin with F06.001, then F07.001, then F08.001 among unclaimed ready tasks; thereafter interleave ready tracks, one bounded task per cycle. F01.R stays available only to a genuinely independent reviewer; prior outcomes, claims and F02/F04/F05 rows preserved. The F03 desk screen is not a numerical review. Formal cost tasks depend on positive screening and separate independent review; no automatic promotion. Freeze a new PLAN before any measurement and retain all failures. No GPU, paid services, private materials, or external work.
