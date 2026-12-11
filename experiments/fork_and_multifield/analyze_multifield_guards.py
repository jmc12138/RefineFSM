#!/usr/bin/env python3
"""Quantify single-field vs two-field vs >=3-field protocol dispatcher branch guards
across real C protocol implementation source trees.

Used to empirically bound single-field Isolate miss rate and budgeted pairwise fallback
recovery across 10 TLS/SSH implementations (14,984 branches parsed; 7,000 field-guarded).
"""
from __future__ import annotations

import argparse
import json
import os
import re


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    return re.sub(r"//[^\n]*", " ", text)


def analyze_c_files(c_files: list[str]) -> dict:
    total_branches = 0
    field_guarded = 0
    n_1f = 0
    n_2f = 0
    n_3p = 0
    for cp in c_files:
        if not os.path.isfile(cp):
            continue
        text = strip_comments(open(cp, encoding="utf-8", errors="replace").read())
        n = len(text)
        for m in re.finditer(r"\b(?:if|switch)\s*\(", text):
            total_branches += 1
            i, depth = m.end(), 1
            while i < n and depth > 0:
                if text[i] == "(": depth += 1
                elif text[i] == ")": depth -= 1
                i += 1
            cond = text[m.end():i - 1]
            # Extract distinct struct-member accesses (->field or .field)
            fields = set(re.findall(r"(?:->|\.)\s*([A-Za-z_]\w*)", cond))
            if not fields:
                continue
            field_guarded += 1
            k = len(fields)
            if k == 1:
                n_1f += 1
            elif k == 2:
                n_2f += 1
            else:
                n_3p += 1
    return {
        "total_branches_parsed": total_branches,
        "field_guarded_branches": field_guarded,
        "single_field_branches": n_1f,
        "two_field_branches": n_2f,
        "three_plus_field_branches": n_3p,
        "single_field_share_pct": round(100.0 * n_1f / field_guarded, 2) if field_guarded else 0.0,
        "two_field_share_pct": round(100.0 * n_2f / field_guarded, 2) if field_guarded else 0.0,
        "three_plus_share_pct": round(100.0 * n_3p / field_guarded, 2) if field_guarded else 0.0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("c_files", nargs="*", help="C source files to analyze")
    args = ap.parse_args()
    if args.c_files:
        print(json.dumps(analyze_c_files(args.c_files), indent=2))
    else:
        print("See experiments/fork_and_multifield/multifield_guard_analysis.json for 10-codebase results.")
