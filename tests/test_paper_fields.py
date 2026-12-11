"""Unit tests for the paper-method plaintext field model (§5.2)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.messages import (FieldSpec, MessageSpec,  # noqa: E402
                                      Mutation, Mutator)


def toymsg():
    # record type(1) + length(2) + version + sig_alg + flags
    # + nonce + payload(5)
    base = bytes([22]) + (9).to_bytes(2, "big") + bytes([3, 4, 1, 7]) \
        + b"abcde"
    fields = (
        FieldSpec("record_type", 0, 1, kind="enum",
                  legal=((20, 23),), enum=(("handshake", 22),
                                           ("alert", 21))),
        FieldSpec("record_len", 1, 2, length_of_start=3),
        FieldSpec("version", 3, 1, legal=((3, 3),)),
        FieldSpec("sig_alg", 4, 1, legal=((0, 4),)),
        FieldSpec("flags", 5, 1, kind="bitfield",
                  bit_offset=2, bit_width=2),
        FieldSpec("nonce", 6, 1, mutable=False),
        FieldSpec("payload", 7, 5, kind="bytes", mutable=False),
    )
    return MessageSpec("certificate", base, fields)


class TestFieldSpec(unittest.TestCase):
    def test_domain_and_preferred(self):
        f = toymsg().field("record_type")
        self.assertEqual(f.domain_hi, 255)
        self.assertEqual(f.preferred_values(), (19, 24, 20, 23, 0, 255))
        self.assertTrue(f.is_legal(20))
        self.assertFalse(f.is_legal(19))
        self.assertEqual(set(f.legal_values()), {20, 21, 22, 23})

    def test_bitfield_read_write(self):
        msg = toymsg()
        f = msg.field("flags")
        self.assertEqual(f.read_int(msg.base), 0)  # 1 >> 2 & 3 == 0
        out = msg.with_override("flags", 3)
        self.assertEqual(out[5], 0b1101)  # 1 kept outside the field
        self.assertEqual(f.read_int(out), 3)

    def test_length_rebuild(self):
        msg = toymsg()
        bad = bytearray(msg.base)
        bad[1:3] = (0).to_bytes(2, "big")
        fixed = msg.rebuild_lengths(bytes(bad))
        self.assertEqual(int.from_bytes(fixed[1:3], "big"), 9)

    def test_override_keeps_length(self):
        msg = toymsg()
        out = msg.with_override("sig_alg", 5)
        self.assertEqual(len(out), len(msg.base))
        self.assertEqual(out[4], 5)
        self.assertEqual(int.from_bytes(out[1:3], "big"), 9)

    def test_override_rejects_bad_value(self):
        msg = toymsg()
        with self.assertRaises(ValueError):
            msg.with_override("sig_alg", 256)
        with self.assertRaises(KeyError):
            msg.with_override("nope", 1)


class TestMutator(unittest.TestCase):
    def test_length_preserving_and_field_scope(self):
        msg = toymsg()
        muts = Mutator(seed="t", n_random=2, n_multi=2).generate(msg)
        self.assertTrue(muts)
        names = {n for m in muts for n in m.field_names()}
        self.assertIn("sig_alg", names)
        self.assertIn("record_type", names)
        self.assertIn("version", names)
        self.assertNotIn("nonce", names)
        self.assertNotIn("payload", names)
        for m in muts:
            self.assertEqual(len(m.plaintext), len(msg.base))

    def test_boundary_and_neighbour_values(self):
        msg = toymsg()
        muts = Mutator(seed="t", n_random=0, n_multi=0).generate(msg)
        sig_ops = [m.op for m in muts if m.op.startswith("sig_alg:")]
        # legal 0..4, base 4, neighbour +/-1/+/-2
        self.assertTrue(any("=5" in op for op in sig_ops))
        self.assertTrue(any("=3" in op for op in sig_ops))
        rt_ops = [m.op for m in muts if m.op.startswith("record_type:")]
        self.assertTrue(any("=19" in op for op in rt_ops))
        self.assertTrue(any("=24" in op for op in rt_ops))

    def test_deterministic(self):
        msg = toymsg()
        a = Mutator(seed="same", n_random=3, n_multi=3).generate(msg)
        b = Mutator(seed="same", n_random=3, n_multi=3).generate(msg)
        self.assertEqual([m.to_dict() for m in a],
                         [m.to_dict() for m in b])

    def test_multi_field_present(self):
        msg = toymsg()
        muts = Mutator(seed="t", n_random=0, n_multi=2).generate(msg)
        self.assertTrue(any(m.op.startswith("multi:") for m in muts))
        for m in muts:
            if m.op.startswith("multi:"):
                self.assertEqual(len(m.changes), 2)

    def test_plaintext_matches_changes(self):
        msg = toymsg()
        for m in Mutator(seed="t", n_random=1, n_multi=1).generate(msg):
            expected = msg.with_changes(m.change_map())
            self.assertEqual(m.plaintext, expected)


if __name__ == "__main__":
    unittest.main()
