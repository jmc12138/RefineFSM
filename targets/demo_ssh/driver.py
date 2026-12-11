"""Replay driver for the demo SSH target.

Reads ``{"records": ["<hex>", ...]}`` from --input, feeds them to
ToySSHServer.handle_packet in order and writes one JSON line per response to
--output. ``encode_event`` maps abstract model events to wire bytes
(registered in target-ssh.yaml as driver.input_encoder).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sshsim import ToySSHServer  # noqa: E402


def _invalid(fields):
    reason = (fields or {}).get("reason", "short")
    if reason == "bad_type":
        return bytes([0x99, 0x00, 0x00, 0x00])
    if reason == "over_max":
        length = int((fields or {}).get("length", 40000))
        return bytes([0x5E]) + length.to_bytes(2, "big") + b"x" * min(length, 4096)
    return bytes([0x5E, 0x00])  # below the minimum packet length


ENCODERS = {
    "Disconnect": lambda f: bytes([0x01, 0x00, 0x01, 0x00]),
    "KexInit": lambda f: bytes([0x14, 0x00, 0x01, 0x00]),
    "NewKeys": lambda f: bytes([0x15, 0x00, 0x01, 0x00]),
    "UserAuth": lambda f: bytes([0x32, 0x00, 0x01, 0x00]),
    "ChannelOpen": lambda f: bytes([0x5A, 0x00, 0x01, 0x00]),
    "ChannelData": lambda f: bytes([0x5E])
        + int((f or {}).get("length", 3)).to_bytes(2, "big") + b"abc",
    "InvalidPacket": _invalid,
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
    server = ToySSHServer()
    with open(args.output, "w", encoding="utf-8") as out:
        for hexrec in data["records"]:
            resp = server.handle_packet(bytes.fromhex(hexrec))
            out.write(json.dumps(resp) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
