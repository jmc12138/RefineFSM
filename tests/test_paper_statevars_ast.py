"""Tests for the C source extractor's nested/typedef/comment handling.

The RQ1 funnel needs recursive struct fields (paper §5.1).  These pin the
three parser fixes found on OpenSSL's ssl_local.h:
- comments between fields must not drop the following declaration;
- typedefs (OSSL_STATEM -> ossl_statem_st) must resolve during recursion;
- pointer-reachable session substructures (SSL3_STATE *s3) are followed
  only when requested.
"""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.statevars import CSourceExtractor  # noqa: E402

HEADER = """
typedef struct nested_st {
    int x;
    /* a comment between fields */
    int y;
} NESTED;

struct owner_st {
    int a;
    /* where we are */
    NESTED nested;
    NESTED *ptr;
};

typedef struct owner_st OWNER;
"""


class TestExtractor(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "h.h")
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(HEADER)
        self.ext = CSourceExtractor("test", self.path)
        self.ext.run()

    def tearDown(self):
        self.tmp.cleanup()

    def test_comment_between_fields_kept(self):
        names = [f["name"] for f in self.ext.structs["nested_st"]]
        self.assertEqual(names, ["x", "y"])

    def test_typedef_resolution(self):
        self.assertEqual(self.ext.typedefs.get("NESTED"), "nested_st")
        self.assertEqual(self.ext.typedefs.get("OWNER"), "owner_st")

    def test_recursive_value_and_pointer(self):
        out = self.ext.recursive_candidates("OWNER", follow_pointers=True)
        paths = {c.path for c in out}
        self.assertEqual(paths, {"a", "nested", "nested.x", "nested.y",
                                 "ptr", "ptr.x", "ptr.y"})

    def test_pointer_not_followed_by_default(self):
        out = self.ext.recursive_candidates("OWNER")
        paths = {c.path for c in out}
        self.assertIn("nested.x", paths)
        self.assertNotIn("ptr.x", paths)


if __name__ == "__main__":
    unittest.main()
