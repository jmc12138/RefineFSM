"""Replay driver for the demo target.

Reads ``{"records": ["<hex>", ...]}`` from --input, feeds them to
ToyTLSServer.handle_record in order and writes one JSON line per response to
--output. Also exposes ``encode_event``: the target-specific mapping from
abstract model events to wire bytes (registered in target.yaml as
driver.input_encoder).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from toytls import ToyTLSServer  # noqa: E402


def _invalid(fields):
    reason = (fields or {}).get("reason", "short")
    if reason == "bad_type":
        return bytes([0x99, 0x00, 0x00, 0x00])
    if reason == "over_max":
        length = int((fields or {}).get("length", 20000))
        return bytes([0x08]) + length.to_bytes(2, "big") + b"x" * min(length, 4096)
    return bytes([0x08, 0x00])  # below the minimum header size


ENCODERS = {
    "ClientHello": lambda f: bytes([0x01, 0x00, 0x01, 0x00]),
    "Finished": lambda f: bytes([0x02, 0x00, 0x01, 0x00]),
    "ApplicationData": lambda f: bytes([0x08])
        + int((f or {}).get("length", 3)).to_bytes(2, "big") + b"abc",
    "KeyUpdate": lambda f: bytes([0x10, 0x00, 0x01, 0x00]),
    "CloseNotify": lambda f: bytes([0x20, 0x00, 0x01, 0x00]),
    "InvalidRecord": _invalid,
}


def encode_event(event, fields=None):
    """Abstract event -> wire bytes; None when the event cannot be generated
    (the Validator records this as input-generation-failed)."""
    fn = ENCODERS.get(event)
    if fn is None:
        return None
    return fn(fields)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.input, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    server = ToyTLSServer()
    with open(args.output, "w", encoding="utf-8") as out:
        for hexrec in data["records"]:
            resp = server.handle_record(bytes.fromhex(hexrec))
            out.write(json.dumps(resp) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
