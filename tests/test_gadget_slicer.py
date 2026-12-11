"""Gadget slicer + RAG context tests (v13 Sections 5.4/5.5).

The slicer must be deterministic, seed-driven (protocol-visible statements),
complete within a function (transitive backward closure), depth-bounded along
BOTH axes - kd = call-chain levels (anchor only at kd=1, same-file callees
attached one level per further kd), kc = control-nesting levels, added level
by level (not all ancestors at once) - and must render honest elision
markers. The RAG retriever must chunk with overlap, fall back to hashed
bag-of-words when no API key is available (disclosed), and share embeddings
through the disk cache.
"""

import os
import tempfile
import textwrap
import unittest

from refinefsm import gadget_slicer, rag_context

SRC = textwrap.dedent('''\
    class TLS:
        """adapter harness"""

        def __init__(self):
            self.epoch = 0
            self.phase = "START"
            self.buf = {}

        def recv(self, ctype, data):
            n = len(data)
            limit = n + 5
            if self.phase == "HS":
                self.epoch = limit
                self.process(limit)
            self.close()

        def process(self, value):
            self.buf["last"] = value

        def nested(self, ctype, data):
            if ctype == 22:
                if data:
                    self.epoch = 1
            self.close()

        def fwd(self, ctype, data):
            if self.phase == "HS":
                self.epoch = 1
            msg = self.epoch
            self.close()
    ''')


def _write_src():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "harness.py")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(SRC)
    return path


class GadgetSliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = _write_src()

    def slice_text(self, fn, **kw):
        g = gadget_slicer.gadget_slice(self.path, f"TLS.{fn}",
                                       emitter_prefixes=("close", "send"),
                                       **kw)
        self.assertIsNotNone(g, f"function TLS.{fn} not found")
        return g

    def test_backward_closure_complete_in_function(self):
        """kd=1 (anchor only), kc=0: seeds plus their TRANSITIVE intra
        provenance - the definer chain n -> limit is fully inside."""
        g = self.slice_text("recv", kd=1, kc=0)
        self.assertIn("self.epoch = limit", g["text"])
        self.assertIn("self.close()", g["text"])
        self.assertIn('self.phase == "HS"', g["text"])
        self.assertIn("limit = n + 5", g["text"])
        self.assertIn("n = len(data)", g["text"])
        self.assertEqual(g["n_gadgets"], 1)

    def test_call_chain_depth(self):
        """kd bounds the call chain: kd=1 keeps the anchor alone; kd=2
        attaches the callee's gadget (the void one-liner call under an
        included head is the discovery edge)."""
        kd1 = self.slice_text("recv", kd=1, kc=1)
        self.assertEqual(kd1["n_gadgets"], 1)
        self.assertNotIn('self.buf["last"]', kd1["text"])
        kd2 = self.slice_text("recv", kd=2, kc=1)
        self.assertEqual(kd2["n_gadgets"], 2)
        self.assertIn("callee gadget: TLS.process (call depth 2, kd=2)",
                      kd2["text"])
        self.assertIn('self.buf["last"] = value', kd2["text"])
        self.assertGreater(kd2["gadget_lines"], kd1["gadget_lines"])

    def test_control_depth_level_by_level(self):
        """kc=1 adds ONLY the immediate enclosing head of each seed; kc=2
        adds grandparents. All-at-once closure would put the outer head in
        the kc=1 gadget - that is the regression this pins down."""
        kc1 = self.slice_text("nested", kd=1, kc=1)
        self.assertIn("self.epoch = 1", kc1["text"])
        self.assertIn("if data:", kc1["text"])
        self.assertNotIn("ctype == 22", kc1["text"])
        kc2 = self.slice_text("nested", kd=1, kc=2)
        self.assertIn("ctype == 22", kc2["text"])

    def test_forward_only_drops_provenance(self):
        """forward_only keeps what seeds FEED (users of their defs) and
        drops what they READ (definers of their uses)."""
        back = self.slice_text("fwd", kd=1, kc=1)
        fwd = self.slice_text("fwd", kd=1, kc=1, forward_only=True)
        self.assertIn("msg = self.epoch", fwd["text"])
        self.assertNotIn("msg = self.epoch", back["text"])

    def test_elision_markers_and_counts(self):
        """elided runs show as comment markers carrying the elided range;
        gadget+elided adds up to the sliced functions' total span."""
        g = self.slice_text("nested", kd=1, kc=1)  # outer head elided
        self.assertIn("# ... elided (L", g["text"])
        # nested() spans 5 source lines (def, two heads, write, close);
        # with kd=1 no callees are attached so the total is that span
        self.assertEqual(g["gadget_lines"] + g["elided_lines"], 5)
        self.assertEqual(g["n_gadgets"], 1)

    def test_unknown_function_returns_none(self):
        self.assertIsNone(gadget_slicer.gadget_slice(self.path, "TLS.nothere"))


class RagContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp()
        cls.path = os.path.join(cls.d, "src.py")
        body = "\n".join(f"# line {i} padding padding" for i in range(1, 81))
        body = "def f():\n    pass\n\n" + body
        with open(cls.path, "w", encoding="utf-8") as fh:
            fh.write(body)

    def test_chunk_overlap_and_bounds(self):
        chunks = rag_context.chunk_file(self.path, 20)
        self.assertEqual(chunks[0]["line_start"], 1)
        self.assertEqual(chunks[0]["line_end"], 20)
        # stride = half the window: second chunk starts at 11, not 21
        self.assertEqual(chunks[1]["line_start"], 11)
        self.assertLessEqual(chunks[-1]["line_end"], 83)

    def test_retriever_fallback_and_topk(self):
        """api_key="" (no key): hashed-BoW fallback, disclosed in stats;
        retrieve returns at most k chunks with spans. Never touches the
        network - the test environment may legitimately carry a live key."""
        cache = os.path.join(self.d, "cache.json")
        r = rag_context.RagRetriever([self.path], chunk_lines=20,
                                     cache_path=cache, api_key="")
        try:
            hits = r.retrieve("line 5 padding", k=3)
        finally:
            r.close()
        self.assertTrue(r.stats["fallback"])
        self.assertEqual(r.stats["k"], 3)
        self.assertLessEqual(len(hits), 3)
        for h in hits:
            self.assertIn("score", h)
            self.assertGreaterEqual(h["line_start"], 1)

    def test_cache_round_trip(self):
        cache = os.path.join(self.d, "cache2.json")
        r1 = rag_context.RagRetriever([self.path], chunk_lines=20,
                                      cache_path=cache, api_key="")
        try:
            r1.retrieve("padding", k=2)
        finally:
            r1.close()
        self.assertTrue(os.path.isfile(cache))
        r2 = rag_context.RagRetriever([self.path], chunk_lines=20,
                                      cache_path=cache, api_key="")
        try:
            r2.retrieve("padding", k=2)
        finally:
            r2.close()
        # every chunk and the query hit the cache on the second pass
        self.assertGreater(r2.stats["cache_hits"], 0)
        self.assertEqual(r2.stats["cache_misses"], 0)

    def test_hash_bow_deterministic_normalized(self):
        v1 = rag_context._hash_bow(["alpha beta alpha"])
        v2 = rag_context._hash_bow(["alpha beta alpha"])
        self.assertEqual(v1, v2)
        norm = sum(x * x for x in v1[0]) ** 0.5
        self.assertAlmostEqual(norm, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
