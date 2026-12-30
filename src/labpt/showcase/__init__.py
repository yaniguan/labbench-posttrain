"""Auto-Lab Scientist Loop showcase: shared simulator core and skill environments.

Stage 1 provides the shared, CPU-only core:

- ``common.safety``: benign-chemistry allowlist enforcement.
- ``common.budget``: token budgets and strict JSON extraction.
- ``labware``: vendored pipette and labware specifications.
- ``physchem``: closed-form physical chemistry used by every verifier.
- ``liquid_sim``: deterministic stateful liquid-handling simulator.
"""
