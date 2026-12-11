"""Unit tests for budgeted pairwise fallback in AlphabetBuilder._isolate."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.paper.adapters import ProbeObservation  # noqa: E402
from refinefsm.paper.alphabuild import AlphabetBuilder  # noqa: E402
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation  # noqa: E402


class _JointGuardAdapter:
    """Synthetic adapter whose state changes ONLY under a joint multi-field guard.

    Modes:
      - "pair_or": sigma flips to "S1" whenever (f0 != 0) OR (f1 != 0).
                   When a multi-field mutant modifies both f0 and f1, reverting
                   f0 alone keeps f1 != 0 (sigma stays S1); reverting f1 alone
                   keeps f0 != 0 (sigma stays S1); reverting BOTH (f0, f1)
                   restores sigma == S0!
      - "triple_or": sigma flips whenever f0 != 0 OR f1 != 0 OR f2 != 0.
                     When all three are mutated, neither single nor pair revert
                     restores sigma_pre -> honestly unisolated.
      - "single": sigma flips whenever f0 != 0.
    """

    name = "joint_guard_toy"
    protocol = "toy"
    role = "server"

    def __init__(self, mode: str = "pair_or", custom_mutations=None):
        self.mode = mode
        self.base = bytes([0, 0, 0, 0])
        self.spec = MessageSpec(
            "msg", self.base,
            (
                FieldSpec("f0", 0, 1, legal=((0, 0),)),
                FieldSpec("f1", 1, 1, legal=((0, 0),)),
                FieldSpec("f2", 2, 1, legal=((0, 0),)),
                FieldSpec("f3", 3, 1, legal=((0, 0),)),
            ),
        )
        self.custom_mutations = custom_mutations
        self.registered = []

    def q0_accesses(self):
        return {"q0": ()}

    def sigma0(self):
        return ["msg"]

    def restore_mode(self):
        return "replay"

    def sigma_pre(self, q):
        return "S0"

    def message_model(self, alpha):
        return self.spec

    def baseline(self, q, alpha):
        return self.base

    def fuzz(self, q, alpha):
        if self.custom_mutations is not None:
            return list(self.custom_mutations)
        if self.mode == "pair_or":
            p = bytes([7, 9, 0, 0])
            return [Mutation(op="multi", changes=(("f0", b"\x07"), ("f1", b"\x09")), plaintext=p)]
        if self.mode == "triple_or":
            p = bytes([7, 9, 5, 0])
            return [Mutation(
                op="multi3",
                changes=(("f0", b"\x07"), ("f1", b"\x09"), ("f2", b"\x05")),
                plaintext=p,
            )]
        p = bytes([7, 0, 0, 0])
        return [Mutation(op="single", changes=(("f0", b"\x07"),), plaintext=p)]

    def probe(self, q, mutation: Mutation) -> ProbeObservation:
        b = mutation.plaintext
        if self.mode == "pair_or":
            changed = (b[0] != 0) or (b[1] != 0)
        elif self.mode == "triple_or":
            changed = (b[0] != 0) or (b[1] != 0) or (b[2] != 0)
        else:
            changed = (b[0] != 0)
        return ProbeObservation(out="ok" if changed else "base",
                                sigma="S1" if changed else "S0")

    def register_representative(self, sym):
        self.registered.append(sym)


class TestPairwiseIsolate(unittest.TestCase):
    def test_single_field_isolation_unchanged(self):
        ad = _JointGuardAdapter(mode="single")
        res = AlphabetBuilder(ad, enable_pairwise=True, pair_budget=16).run()
        self.assertEqual(res.isolation_stats["single_succeeded"], 1)
        self.assertEqual(res.isolation_stats["pairwise_attempted"], 0)
        self.assertGreaterEqual(len(res.symbols), 1)
        self.assertEqual(res.symbols[0].extra_overrides, ())

    def test_pairwise_recovers_when_single_revert_fails(self):
        ad = _JointGuardAdapter(mode="pair_or")
        # With pairwise disabled, multi-field mutant cannot be isolated
        res_off = AlphabetBuilder(ad, enable_pairwise=False).run()
        self.assertEqual(len(res_off.symbols), 0)
        self.assertEqual(res_off.isolation_stats["unisolated"], 1)

        # With pairwise enabled, (f0, f1) pair is isolated and admitted
        ad2 = _JointGuardAdapter(mode="pair_or")
        res_on = AlphabetBuilder(ad2, enable_pairwise=True, pair_budget=16).run()
        self.assertEqual(res_on.isolation_stats["single_succeeded"], 0)
        self.assertEqual(res_on.isolation_stats["pairwise_attempted"], 1)
        self.assertEqual(res_on.isolation_stats["pairwise_succeeded"], 1)
        self.assertEqual(res_on.isolation_stats["pairwise_probes"], 1)
        self.assertEqual(len(res_on.symbols), 1)
        sym = res_on.symbols[0]
        self.assertEqual(sym.all_overrides(), (("f0", 7), ("f1", 9)))

    def test_pairwise_budget_cap_and_triple_guard_honest_miss(self):
        ad = _JointGuardAdapter(mode="triple_or")
        res = AlphabetBuilder(ad, enable_pairwise=True, pair_budget=2).run()
        self.assertEqual(res.isolation_stats["pairwise_attempted"], 1)
        self.assertEqual(res.isolation_stats["pairwise_succeeded"], 0)
        self.assertEqual(res.isolation_stats["pairwise_probes"], 2)  # Capped at budget=2
        self.assertEqual(res.isolation_stats["unisolated"], 1)
        self.assertEqual(len(res.symbols), 0)


if __name__ == "__main__":
    unittest.main()
