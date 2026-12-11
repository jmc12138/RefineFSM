"""RefineFSM paper-method package (paper_zh.tex 2026-11-11 edition).

Modules map one-to-one to the paper's four stages plus the two
algorithms that the paper text needs but does not spell out:

- ``statevars``   : §5.1 V_state acquisition (source candidates, LLM
                    selection, happy-flow + write-back verification,
                    instrumentation manifest).
- ``messages``    : §5.2 plaintext message/field model and deterministic
                    length-preserving mutation strategies.
- ``alphabuild``  : §5.2 Algorithm 1 (Baseline/Fuzz/Probe/Isolate,
                    probe record set B, representative symbols).
- ``partition``   : Algorithm 2 representative-set solving: infer the
                    behavior-equivalence classes of a field domain from
                    probe samples, with explicit ranges, confidence and
                    AAR-style counterexample refinement.
- ``learn``       : §5.3 paper L* mode (Eq. 1 observation table) and the
                    depth-2 conformance scan.
- ``compliance``  : §5.4 RFC compliance checks over B and the learned FSM,
                    scoped to representative sets.
- ``adapters``    : target adapter protocol and registry.
- ``campaign``    : end-to-end orchestration and artifact schema.

The package is self-contained: it imports only the stdlib and other
``refinefsm`` modules, never ``scripts/``.  Target adapters live under
``scripts/paper_targets/`` and may import the target teachers.
"""

from __future__ import annotations

__all__ = [
    "abstraction",
    "messages",
    "partition",
    "alphabuild",
    "learn",
    "compliance",
    "smv_export",
    "statevars",
    "adapters",
    "campaign",
]
