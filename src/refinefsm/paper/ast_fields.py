"""Clang AST JSON field extraction for the §5.1 V_raw path.

The regex extractor is a fallback.  When clang is available, this module
parses ``clang -Xclang -ast-dump=json -fsyntax-only`` output and extracts:

- ``RecordDecl`` definitions and their ``FieldDecl`` members (including
  nested/anonymous records);
- ``TypedefDecl`` aliases (``OSSL_STATEM`` -> ``ossl_statem_*``) so the
  recursive expansion can follow typedef-named struct-valued fields.

The AST JSON is produced for a translation unit that includes the target
header; missing includes simply limit what clang can parse, and the caller
falls back to the regex extractor.  This module never invents fields.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Iterable, Optional

__all__ = ["ClangAstError", "ClangAstExtractor"]


class ClangAstError(RuntimeError):
    """The AST could not be produced or parsed."""


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


class ClangAstExtractor:
    """Extract struct fields/typedefs from a clang AST JSON dump.

    ``source`` may be a header/source file or a directory (the first
    ``*.h`` is included).  ``include_dirs``/``defines`` are passed to clang.
    """

    def __init__(self, target: str, source: str,
                 include_dirs: Iterable[str] = (),
                 defines: Iterable[str] = (),
                 clang: str = "clang") -> None:
        self.target = target
        self.source = source
        self.include_dirs = tuple(include_dirs)
        self.defines = tuple(defines)
        self.clang = clang
        self.structs: dict[str, list[dict]] = {}
        self.typedefs: dict[str, str] = {}
        self.sites: dict[tuple[str, str], list[str]] = {}

    # -- clang invocation ----------------------------------------------
    def _tu(self) -> tuple[str, Optional[str]]:
        if os.path.isfile(self.source):
            return self.source, None
        if os.path.isdir(self.source):
            for name in sorted(os.listdir(self.source)):
                if name.endswith((".h", ".hpp")):
                    return os.path.join(self.source, name), None
            raise ClangAstError(f"no header under {self.source}")
        # A header include TU: keep the temp file alive until clang runs.
        fd, path = tempfile.mkstemp(suffix=".c")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(f'#include "{os.path.abspath(self.source)}"\n')
        return path, path

    def run(self) -> "ClangAstExtractor":
        if shutil.which(self.clang) is None:
            raise ClangAstError(f"clang not found: {self.clang}")
        tu, cleanup = self._tu()
        cmd = [self.clang, "-x", "c", "-fsyntax-only",
               "-Xclang", "-ast-dump=json", tu]
        for d in self.include_dirs:
            cmd.extend(["-I", d])
        for d in self.defines:
            cmd.append("-D" + d)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ClangAstError(str(exc)) from exc
        finally:
            if cleanup:
                try:
                    os.unlink(cleanup)
                except OSError:
                    pass
        if not proc.stdout.strip():
            raise ClangAstError(
                f"empty AST dump (rc={proc.returncode})")
        try:
            root = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ClangAstError(f"invalid AST JSON: {exc}") from exc
        self._walk(root, owner=None)
        return self

    # -- AST walk -------------------------------------------------------
    def _loc(self, node) -> str:
        loc = node.get("loc") or {}
        file = loc.get("file") or loc.get("includedFrom") or ""
        line = loc.get("line")
        return f"{os.path.basename(str(file))}:{line}" if line else ""

    def _walk(self, node, owner: Optional[str]) -> None:
        kind = node.get("kind")
        if kind == "TypedefDecl":
            name = node.get("name")
            qt = (node.get("type") or {}).get("qualType", "")
            m = re.match(r"struct\s+(\w+)", qt)
            if name and m:
                self.typedefs[name] = m.group(1)
        if (kind == "RecordDecl" and node.get("completeDefinition")
                and node.get("name")):
            owner = str(node["name"])
            fields = []
            for child in node.get("inner", ()):
                if child.get("kind") != "FieldDecl":
                    continue
                name = child.get("name")
                if not name:
                    continue
                qt = (child.get("type") or {}).get(
                    "qualType", "")
                is_bit = bool(child.get("isBitfield"))
                fields.append({
                    "name": name, "ctype": qt,
                    "kind": "bitfield" if is_bit else "field",
                    "site": self._loc(child), "owner": owner,
                })
                self.sites.setdefault((owner, name), []).append(
                    self._loc(child))
            if fields:
                self.structs[owner] = fields
        for child in node.get("inner", ()):
            self._walk(child, owner)

    # -- recursive expansion -------------------------------------------
    def recursive_candidates(self, owner: str, max_depth: int = 4,
                             follow_pointers: bool = True) -> tuple:
        root = self.typedefs.get(owner, owner)
        out = []
        seen = {root}

        def tag_of(ctype: str) -> str:
            c = ctype.replace("struct ", "").replace("*", "").strip()
            return self.typedefs.get(c, c)

        def walk(struct: str, base: str, depth: int) -> None:
            for f in self.structs.get(struct, ()):
                path = f"{base}.{f['name']}" if base else f["name"]
                out.append({"id": f"{root}.{path}", "owner": root,
                            "path": path, "ctype": f.get("ctype", ""),
                            "kind": f.get("kind", "field"),
                            "site": f.get("site", "")})
                ctype = str(f.get("ctype", ""))
                tag = tag_of(ctype)
                if (depth < max_depth
                        and (follow_pointers or "*" not in ctype)
                        and tag in self.structs and tag not in seen):
                    seen.add(tag)
                    walk(tag, path, depth + 1)
                    seen.discard(tag)

        walk(root, "", 1)
        return tuple(out)
