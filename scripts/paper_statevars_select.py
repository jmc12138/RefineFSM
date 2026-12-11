"""LLM V_state selection from a saved Extraction JSON.

Split-run companion to ``paper_statevars.py``: extraction/verification run
where the target source/harness live; the GLM call runs where the
subscription endpoint is reachable (H200 container), with the host key
file mounted read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, _HERE)

from refinefsm.paper.statevars import (Extraction,  # noqa: E402
                                       StateVariableSelector)
from refinefsm.llm_auditor import AnthropicCompatBackend  # noqa: E402


def load_key_file(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        raw = fh.read().strip()
    if raw.startswith("{"):
        try:
            raw = str(json.loads(raw).get("env", {}).get(
                "ANTHROPIC_AUTH_TOKEN", "")).strip()
        except (json.JSONDecodeError, AttributeError):
            raw = ""
    if not raw or any(c.isspace() for c in raw):
        raise ValueError("GLM credential file has no usable auth token")
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extraction", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--api-key-file", default="/key")
    ap.add_argument("--base-url",
                    default="https://open.bigmodel.cn/api/anthropic")
    ap.add_argument("--model", default="glm-5.1")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--protocol", default="tls12")
    ap.add_argument("--role", default="server")
    args = ap.parse_args()
    with open(args.extraction, "r", encoding="utf-8") as fh:
        extraction = Extraction.from_dict(json.load(fh))
    key = os.environ.get("ZHIPU_API_KEY", "")
    if not key:
        key = load_key_file(args.api_key_file)
    os.environ["ZHIPU_API_KEY"] = key
    backend = AnthropicCompatBackend(
        base_url=args.base_url, model=args.model,
        api_key_env="ZHIPU_API_KEY", temperature=0.0,
        timeout_s=300.0, max_tokens=16384)
    selection = StateVariableSelector(
        backend, repeats=args.repeats).select(
        extraction, protocol=args.protocol, role=args.role)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "selection.json"), "w",
              encoding="utf-8") as fh:
        json.dump(selection.to_dict(), fh, indent=1, sort_keys=True)
    print(json.dumps({"v_state": len(selection.v_state),
                      "v_und": len(selection.v_und),
                      "repeats": selection.repeats,
                      "model": selection.model,
                      "prompt_hash": selection.prompt_hash,
                      "jaccard": list(selection.jaccard),
                      "note": selection.note}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
