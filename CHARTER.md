# ANVIL Frontier | Research charter v0.1

## Mission

Discover, derive, falsify and benchmark materially better mathematical algorithms for implicit finite-element linear systems. Aim for lower **cost per independently accepted solution** versus strong matched baselines. Frontier is a separate exploratory project; its work is not a change to any production solver.

## Scope

- Coarse spaces, preconditioners, multilevel methods and novel representations exploiting mechanics and geometry.
- Spectral, block, domain-decomposition and other alternative mathematical formulations; ideas must state their assumptions.
- CPU clean-room experiments first; hardware validation is a later, separately authorized step.
- Distinguish known technique reproduction, new hypothesis, verified numerical evidence, measured efficiency and original mathematical discovery.

## Acceptance

Any candidate must have a preregistered claim and falsification criterion, fixed cases and controls (including strong baselines and dimension-matched controls where relevant), true residual and independent physical QoI checks, failure/negative controls, recorded setup/solve time and memory, and reproducible commands. Never promote on iteration count alone. Preserve unsuccessful results. A candidate may advance to a cost benchmark only after a separate numerical review; GPU experiments, spending, production adoption and public claims of novelty or performance require separate explicit approval.

## Resources and independence

Default budget $0; bounded local CPU only. This public repository is for clean-room synthetic fixtures, original code and public literature. Do not copy, expose, or refer to private projects' files, datasets, internal operational details, credentials or unpublished results. No other repository, paid services, or GPU resources are authorized by this charter. No automatic public release of content outside this repository.

Stop immediately if root HALT exists; pause on ambiguous authority, conflicting claims or missing evidence. The owner controls changes to this charter and project visibility.
