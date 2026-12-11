"""Clang AST extractor tests (skipped when clang is unavailable)."""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from refinefsm.paper.ast_fields import ClangAstExtractor  # noqa: E402

HEADER = """
typedef struct nested_st {
    int x;
    int y;
} NESTED;
struct owner_st {
    int a;
    NESTED nested;
    NESTED *ptr;
};
typedef struct owner_st OWNER;
"""


@unittest.skipUnless(shutil.which("clang"), "clang not installed")
class TestClangAst(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "h.h")
        with open(self.path, "w", encoding="utf-8") as fh:
            fh.write(HEADER)
        self.ext = ClangAstExtractor("test", self.path).run()

    def tearDown(self):
        self.tmp.cleanup()

    def test_structs_and_typedefs(self):
        self.assertIn("owner_st", self.ext.structs)
        self.assertEqual(self.ext.typedefs.get("OWNER"), "owner_st")
        self.assertEqual(self.ext.typedefs.get("NESTED"), "nested_st")

    def test_recursive_fields(self):
        paths = {c["path"] for c in
                 self.ext.recursive_candidates("OWNER",
                                               follow_pointers=True)}
        self.assertEqual(paths, {"a", "nested", "nested.x", "nested.y",
                                 "ptr", "ptr.x", "ptr.y"})


if __name__ == "__main__":
    unittest.main()
