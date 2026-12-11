"""Offline tests for scripts/paper_targets/projection.py.

The libssh gate's first 1M-run incomplete was caused by projecting a
harness counter (server_pubkey_queries).  These tests pin the name-based
projection and the counter guard so the same mistake fails loudly.
"""
import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "scripts", "paper_targets"))

import projection as pj  # noqa: E402


class TestLayout(unittest.TestCase):
    def test_raw_layout_line(self):
        line = "LAYOUT a:0:4 b:4:1 c:5:2"
        regs = pj.layout_regions(line)
        self.assertEqual([r["name"] for r in regs], ["a", "b", "c"])
        self.assertEqual(regs[2], {"name": "c", "offset": 5, "length": 2})

    def test_list_form(self):
        regs = pj.layout_regions([{"name": "a", "offset": 0, "length": 4},
                                  ("b", 4, 1)])
        self.assertEqual(regs[1]["name"], "b")
        self.assertEqual(regs[1]["offset"], 4)


class TestProjection(unittest.TestCase):
    LAYOUT = "LAYOUT session_state:0:4 dh_state:4:4 connected:20:4"

    def test_first_byte_only(self):
        offs = pj.projection_offsets(self.LAYOUT, ["dh_state", "connected"])
        self.assertEqual(offs, [4, 20])

    def test_all_bytes(self):
        offs = pj.projection_offsets(
            self.LAYOUT, ["dh_state"], first_byte=False)
        self.assertEqual(offs, [4, 5, 6, 7])

    def test_missing_region_raises(self):
        with self.assertRaises(KeyError):
            pj.projection_offsets(self.LAYOUT, ["no_such_region"])

    def test_counter_guard(self):
        with self.assertRaises(ValueError):
            pj.reject_counters(["session_state", "server_pubkey_queries"],
                               pj.KNOWN_COUNTERS["libssh"])

    def test_libssh_semantic_axes_exclude_counters(self):
        axes = set(pj.SEMANTIC_AXES["libssh"])
        self.assertNotIn("server_pubkey_queries", axes)
        self.assertNotIn("send_seq", axes)
        self.assertNotIn("recv_seq", axes)

    def test_openssh_asyncssh_axes_exclude_counters(self):
        for cell in ("openssh", "asyncssh"):
            axes = set(pj.SEMANTIC_AXES[cell])
            self.assertFalse(axes & pj.KNOWN_COUNTERS[cell], cell)


if __name__ == "__main__":
    unittest.main()
