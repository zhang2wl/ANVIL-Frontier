# ANVIL Frontier

Independent research on Level 3 numerical algorithms for large-scale finite-element systems. The focus is **algorithmic discoveries**, not implementation optimizations of an existing solver.

This repository contains clean-room synthetic experiments only. Research findings are hypotheses and screening evidence, not production or commercial performance claims.

## Start here

- [Research charter](CHARTER.md)
- [Collaboration and experiment rules](AGENTS.md)
- [Research task pool](research/task-pool.md)
- [F01.001 preregistration](studies/F01/PLAN.md)
- [F01.001 raw records](records/F01.001.json)
- Reproduce with Python 3.12, `python -m pip install -r requirements.txt`, then `python replay.py` (CPU only).

## First experiment

| Free displacement DOF | Young's modulus contrast | Translation-only T3 | Rotation-enriched R6 | Dimension-matched random N6 | Screen |
|---:|---:|---:|---:|---:|:---|
| 384 | 1 | 37 | 31 | 68 | MISS |
| 3,072 | 1 | 62 | 37 | 91 | HIT |
| 10,368 | 1 | 66 | 38 | 94 | HIT |
| 384 | 1,000 | 70 | 54 | 101 | HIT |
| 3,072 | 1,000 | 95 | 45 | 128 | HIT |
| 10,368 | 1,000 | 101 | 56 | 124 | HIT |

All 24 arms met numerical checks; the 384-DOF homogeneous case missed the 20% screening threshold. The two homogeneous preregistered larger cases hit. Iteration reduction is **not** an end-to-end time or cost reduction. This is a reproduction of a known numerical principle, not a novelty claim.

Historical local commits were imported in their original order with identical tracked-file blobs; their local SHAs are retained in the import commit messages. A 2026-12-24 CPU replay reproduced all 24 iteration counts and outcomes with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.
