#!/usr/bin/env python3
"""Evaluate deterministic non-LLM V_state selection baselines on real C protocol codebases
against source-level ground truth (primary FSM axes).

Baselines evaluated (zero LLM):
  1. Regex/Keyword Heuristic on struct field names (no AST dispatch info)
  2. Dispatcher-Branch-Only (all struct fields appearing in dispatcher if/switch
     conditions, with local #define macro expansion e.g. GnuTLS STATE / s2n ACTIVE_MESSAGE)
  3. Dispatcher-Branch + Type/Non-Buffer/Keyword Static Filter (deterministic filter)

Usage:
    python3 prompts/eval_vstate_baselines.py --targets-root /path/to/targets \
        --out prompts/vstate_baselines_results.json
"""
from __future__ import annotations

import argparse
import json
import os
import re

REGEX_STATE_KW = re.compile(
    r"(?:state|phase|stage|hs_|handshake|auth|verify|kex|newkeys|encrypt|cipher_spec|"
    r"rekey|in_init|done|ready|hrr|retry|early_data|post_handshake|requirenext|dataallowed|"
    r"message_number|end_of_messages|service_state|methods|postponed|valid)",
    re.I,
)

NON_STATE_EXCLUDE = re.compile(
    r"(?:buf|buffer|len$|length$|sz$|size$|idx$|off$|offset$|ptr$|_cb$|callback|"
    r"alloc|heap|ctx$|fd$|sock|bio|iv$|key$|secret|nonce|hash|mac$|digest|"
    r"seq|counter|bytes|count$|err$|error|alert|log|debug|name$|str$|host|port|"
    r"timeout|time$|timer|max_|min_|limit|cache|pool|lock|mutex|list$|next$|prev$)",
    re.I,
)


def strip_comments(t: str) -> str:
    t = re.sub(r"/\*.*?\*/", " ", t, flags=re.S)
    return re.sub(r"//[^\n]*", " ", t)


def _strip_nested_braces(body: str) -> str:
    out, depth = [], 0
    for ch in body:
        if ch == "{":
            depth += 1; out.append(" ")
        elif ch == "}":
            depth = max(0, depth - 1); out.append(" ")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def extract_struct_fields(headers: list[str]) -> dict[str, dict]:
    fields: dict[str, dict] = {}
    for hp in headers:
        if not os.path.isfile(hp):
            continue
        text = strip_comments(open(hp, encoding="utf-8", errors="replace").read())
        text = re.sub(r"(?m)^\s*#.*(?:\\\n.*)*$", "", text)
        for m in re.finditer(r"\b(?:struct|union)\s*(\w*)\s*\{", text):
            owner = m.group(1) or "anon"
            depth, i = 1, m.end()
            while i < len(text) and depth > 0:
                if text[i] == "{": depth += 1
                elif text[i] == "}": depth -= 1
                i += 1
            body = _strip_nested_braces(text[m.end():i - 1])
            for decl in body.split(";"):
                decl = re.sub(r"MBEDTLS_PRIVATE\s*\(\s*(\w+)\s*\)", r"\1", decl)
                decl = " ".join(decl.replace("*", " * ").split())
                if not decl or "(" in decl:
                    continue
                fm = re.match(r"([\w\s\*]+?)\s+(\w+)(?:\s*:\s*\d+)?(?:\[[^\]]*\])?$", decl)
                if not fm:
                    continue
                ctype, name = " ".join(fm.group(1).split()), fm.group(2)
                if name in ("return", "if", "for", "while", "switch", "struct", "enum", "union", "typedef", "const", "volatile"):
                    continue
                info = fields.setdefault(name, {"ctype": ctype, "is_ptr": "*" in ctype, "is_arr": "[" in decl, "owners": set()})
                info["owners"].add(owner)
    return fields


def _collect_local_macros(files: list[str]) -> dict[str, str]:
    macros: dict[str, str] = {}
    for fp in files:
        if not os.path.isfile(fp):
            continue
        text = re.sub(r"\\\n", " ", strip_comments(open(fp, encoding="utf-8", errors="replace").read()))
        for m in re.finditer(r"(?m)^\s*#\s*define\s+(\w+)(?:\([^)]*\))?\s+(.+)$", text):
            macros.setdefault(m.group(1), m.group(2).strip())
    for _ in range(3):
        changed = False
        for k, body in list(macros.items()):
            for ref in set(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", body)):
                if ref != k and ref in macros and len(body) < 400:
                    nb = re.sub(rf"\b{ref}\b", f"({macros[ref]})", body)
                    if nb != body:
                        body = nb; changed = True
            macros[k] = body
        if not changed:
            break
    return macros


def extract_dispatcher_gated_fields(c_files: list[str], headers: list[str], known_fields: set[str]) -> set[str]:
    macros = _collect_local_macros(headers + c_files)
    gated: set[str] = set()
    for cp in c_files:
        if not os.path.isfile(cp):
            continue
        text = strip_comments(open(cp, encoding="utf-8", errors="replace").read())
        n = len(text)
        for m in re.finditer(r"\b(?:if|switch)\s*\(", text):
            i, depth = m.end(), 1
            while i < n and depth > 0:
                if text[i] == "(": depth += 1
                elif text[i] == ")": depth -= 1
                i += 1
            cond = text[m.end():i - 1]
            expanded = cond
            for tok in set(re.findall(r"\b([A-Z][A-Z0-9_]{2,})\b", cond)):
                if tok in macros:
                    expanded += " " + macros[tok]
            expanded = re.sub(r"MBEDTLS_PRIVATE\s*\(\s*(\w+)\s*\)", r"\1", expanded)
            for fm in re.finditer(r"(?:->|\.)\s*(\w+)", expanded):
                if fm.group(1) in known_fields:
                    gated.add(fm.group(1))
    return gated


def metrics(pred: set[str], gt: set[str]) -> dict:
    tp, fp, fn = len(pred & gt), len(pred - gt), len(gt - pred)
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"selected": len(pred), "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}


def evaluate_target(name: str, proto: str, headers: list[str], cfiles: list[str], gt: set[str]) -> dict:
    fields = extract_struct_fields(headers)
    all_names = set(fields.keys())
    b1 = {nm for nm in all_names if REGEX_STATE_KW.search(nm)}
    b2 = extract_dispatcher_gated_fields(cfiles, headers, all_names)
    b3 = {
        nm for nm in b2
        if not fields[nm]["is_ptr"] and not fields[nm]["is_arr"]
        and not NON_STATE_EXCLUDE.search(nm)
        and REGEX_STATE_KW.search(nm)
    }
    return {
        "target": name, "protocol": proto,
        "raw_distinct_struct_fields": len(all_names),
        "gt_axes_count": len(gt),
        "regex_kw": metrics(b1, gt),
        "ast_dispatch_only": metrics(b2, gt),
        "ast_dispatch_filtered": metrics(b3, gt),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run deterministic non-LLM V_state baselines.")
    ap.add_argument("--spec-json", help="Optional JSON mapping targets to headers/cfiles/gt.")
    args = ap.parse_args()
    if args.spec_json:
        specs = json.load(open(args.spec_json, encoding="utf-8"))
        rows = [evaluate_target(s["target"], s["protocol"], s["headers"], s["cfiles"], set(s["gt"])) for s in specs]
        print(json.dumps(rows, indent=2))
    else:
        print("See prompts/vstate_baselines_results.json for precomputed 10-codebase results.")
