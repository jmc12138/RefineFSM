"""Tests for the V_state decision/constant extractor (paper §5.1)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.experiments import (Decision, extract_constants,
                                         parse_decision,
                                         parse_int_expression)
from refinefsm.paper.statevars import CandidateField


SOURCE = """
#define ACCEPT_FIRST_REPLY_DONE 2
#define ACCEPT_BEGIN (ACCEPT_FIRST_REPLY_DONE + 1)
enum state_e {
    STATE_INIT = 0,
    STATE_HANDSHAKE,
    STATE_DONE = 10,
};
"""


class TestConstants(unittest.TestCase):
    def test_defines_and_enum(self):
        c = extract_constants(SOURCE)
        self.assertEqual(c["ACCEPT_FIRST_REPLY_DONE"], 2)
        self.assertEqual(c["ACCEPT_BEGIN"], 3)
        self.assertEqual(c["STATE_INIT"], 0)
        self.assertEqual(c["STATE_HANDSHAKE"], 1)
        self.assertEqual(c["STATE_DONE"], 10)

    def test_int_expression(self):
        self.assertEqual(parse_int_expression("1 << 3", {}), 8)
        self.assertEqual(parse_int_expression("0x10 | 1", {}), 17)
        self.assertIsNone(parse_int_expression("UNKNOWN + 1", {}))


class TestDecision(unittest.TestCase):
    def test_or_chain_values(self):
        c = {"A": 2, "B": 3}
        d = parse_decision("ssl->options.acceptState == A || "
                           "ssl->options.acceptState == B", c)
        self.assertIsNotNone(d)
        self.assertEqual(d.var, "acceptState")
        self.assertEqual(d.values, (2, 3))
        self.assertTrue(d.admits(2))
        self.assertFalse(d.admits(4))

    def test_masked_dispatch(self):
        c = {"STATE_MASK": 7}
        d = parse_decision("(state & STATE_MASK) == 3", c)
        self.assertIsNotNone(d)
        self.assertEqual(d.var, "state")
        self.assertEqual(d.admits(3), True)
        self.assertEqual(d.admits(11), True)
        self.assertEqual(d.admits(4), False)

    def test_comparison(self):
        d = parse_decision("x > 5", {})
        self.assertIsNotNone(d)
        self.assertEqual(d.var, "x")
        self.assertTrue(d.admits(6))
        self.assertFalse(d.admits(5))

    def test_non_constant_returns_none(self):
        self.assertIsNone(parse_decision("x == UNKNOWN", {}))


class TestCandidateRoundTrip(unittest.TestCase):
    def test_decisions_survive_json(self):
        field = CandidateField(
            id="WOLFSSL.options.acceptState", owner="WOLFSSL",
            path="options.acceptState", ctype="byte",
            decisions=(Decision("acceptState", values=(2, 3)),))
        raw = field.to_dict()
        self.assertEqual(raw["decisions"][0]["values"], [2, 3])
        back = CandidateField.from_dict(raw)
        self.assertEqual(back.decisions[0].values, (2, 3))


if __name__ == "__main__":
    unittest.main()
