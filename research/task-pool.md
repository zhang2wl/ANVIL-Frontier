# Frontier research Kanban
     
Statuses: OPEN, CLAIMED, SCREENED, REVIEWED, BLOCKED. SCREENED is not validated or promoted.

| ID | Priority | Task | Depends on | Status |
|---|---|---|---|---|
| F01.001 | P0 | Local rigid rotation mode screen against T3 and dimension-matched N6 | — | SCREENED; 24/24 numerical passes, 5/6 threshold hits, two primary homogeneous larger cases hit. [Plan](../studies/F01/PLAN.md), [raw](../records/F01.001.json) |
| F01.002 | P0 | Compare matched R6 versus reduced rotation bases and stronger reference, preregister cost-aware test | F01.001 screened | SCREENED (negative): 96/96 numerical passes; R4Y/R5YZ each 0/4 primary, transfer retention 0/8 and 1/8. [Plan](../studies/F01_002/PLAN.md), [result](../studies/F01_002/RESULT.md), [raw](../records/F01.002/manifest.json); independent review still required |
| F01.R | P0 | Independently challenge F01.001 and numerical verification, including 384-DOF miss | F01.001 screened | OPEN; independent reviewer preferred |
| F02 | P1 | Study interface-aware coarse modes for elasticity with material contrasts and adversarial interface geometry | — | OPEN |
| F03 | P1 | Literature map of strongest relevant elasticity preconditioners and novelty gaps; derive a falsifiable next hypothesis | — | OPEN |
| F04 | P1 | Derive matrix-free feasibility and capacity tradeoffs of promising coarse-space representations | F01.002 screened | OPEN |
| F05 | P2 | Test candidate transferability across geometry, boundary conditions and mesh sizes, after independent screening review | F01.R reviewed | OPEN |

Before running, freeze the study plan as a new committed document. Publish complete raw evidence and state whether completion is numerical screening only, independently reviewed, or blocked. Do not overwrite prior records. No GPU spending or private project access.
