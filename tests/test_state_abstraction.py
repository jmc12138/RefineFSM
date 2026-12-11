"""Unit tests for refinefsm.paper.abstraction (bounded state-variable abstraction)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.paper.abstraction import (  # noqa: E402
    OVERFLOW_BUCKET,
    BoundedDomainSpec,
    StateSnapshotAbstractor,
    abstract_state_value,
)


class TestStateAbstraction(unittest.TestCase):
    def test_boolean_identity(self):
        self.assertEqual(abstract_state_value("encOn", False, k_cap=4, kind="bool"), "0")
        self.assertEqual(abstract_state_value("encOn", True, k_cap=4, kind="bool"), "1")
        self.assertEqual(abstract_state_value("encOn", 0, k_cap=4, kind="bool"), "0")
        self.assertEqual(abstract_state_value("encOn", 1, k_cap=4, kind="bool"), "1")

    def test_enum_identity_and_overflow(self):
        vals = (0, 1, 2, 3)
        self.assertEqual(abstract_state_value("hs", 2, k_cap=8, kind="enum", enum_values=vals), "2")
        self.assertEqual(abstract_state_value("hs", 99, k_cap=8, kind="enum", enum_values=vals), OVERFLOW_BUCKET)

    def test_predicate_aligned_interval_partition(self):
        ts = (0, 4, 16)
        self.assertEqual(abstract_state_value("cnt", -1, k_cap=16, kind="interval", thresholds=ts), "(-inf,0)")
        self.assertEqual(abstract_state_value("cnt", 0, k_cap=16, kind="interval", thresholds=ts), "==0")
        self.assertEqual(abstract_state_value("cnt", 2, k_cap=16, kind="interval", thresholds=ts), "(0,4)")
        self.assertEqual(abstract_state_value("cnt", 4, k_cap=16, kind="interval", thresholds=ts), "==4")
        self.assertEqual(abstract_state_value("cnt", 10, k_cap=16, kind="interval", thresholds=ts), "(4,16)")
        self.assertEqual(abstract_state_value("cnt", 16, k_cap=16, kind="interval", thresholds=ts), "==16")
        self.assertEqual(abstract_state_value("cnt", 999, k_cap=16, kind="interval", thresholds=ts), "(16,+inf)")

    def test_unbounded_counter_strictly_capped_at_k_cap(self):
        abs_engine = StateSnapshotAbstractor(
            specs={
                "handShakeDone": BoundedDomainSpec("handShakeDone", kind="bool", k_cap=2),
                "acceptState": BoundedDomainSpec("acceptState", kind="enum", k_cap=16, enum_values=tuple(range(12))),
                "msgsRx": BoundedDomainSpec("msgsRx", kind="interval", k_cap=8, thresholds=(0, 1, 4)),
                "unbounded_seq": BoundedDomainSpec("unbounded_seq", kind="auto", k_cap=8),
            }
        )
        for i in range(1000):
            abs_engine.abstract_snapshot({
                "handShakeDone": (i % 2 == 1),
                "acceptState": i % 15,
                "msgsRx": i,
                "unbounded_seq": i * 3,
            })
        rep = abs_engine.domain_report()
        for var, info in rep.items():
            self.assertTrue(info["within_cap"], f"{var} exceeded k_cap: {info}")
            self.assertLessEqual(info["abstract_cardinality"], info["k_cap"])
        self.assertEqual(rep["unbounded_seq"]["raw_cardinality"], 1000)
        self.assertEqual(rep["unbounded_seq"]["abstract_cardinality"], 8)
        self.assertGreater(rep["unbounded_seq"]["overflow_events"], 0)
        # Predicate-aligned interval compresses 1000 raw values into 6 exact classes (<= 8)
        self.assertEqual(rep["msgsRx"]["raw_cardinality"], 1000)
        self.assertLessEqual(rep["msgsRx"]["abstract_cardinality"], 8)


if __name__ == "__main__":
    unittest.main()
