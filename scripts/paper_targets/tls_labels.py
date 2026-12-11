"""TLS alert label decoding for compliance observations.

The C SULs report the server's sent bytes as a hex string in the outcome
label (folded for randomness).  A compliance rule asking for
``unexpected_message`` must see the alert **description**, not just
``sent_1503030002020a``.  This helper appends ``+alert:<name>`` for every
TLS alert record in the sent stream.
"""

from __future__ import annotations

ALERT_NAMES = {
    0: "close_notify",
    10: "unexpected_message",
    20: "bad_record_mac",
    21: "decryption_failed",
    22: "record_overflow",
    30: "decompression_failure",
    40: "handshake_failure",
    42: "bad_certificate",
    43: "unsupported_certificate",
    44: "certificate_revoked",
    45: "certificate_expired",
    46: "certificate_unknown",
    47: "illegal_parameter",
    48: "unknown_ca",
    49: "access_denied",
    50: "decode_error",
    51: "decrypt_error",
    70: "protocol_version",
    71: "insufficient_security",
    80: "internal_error",
    86: "inappropriate_fallback",
    90: "user_canceled",
    100: "no_renegotiation",
    109: "missing_extension",
    110: "unsupported_extension",
    112: "unrecognized_name",
    113: "bad_certificate_status_response",
    115: "unknown_psk_identity",
    116: "certificate_required",
    120: "no_application_protocol",
}


def alerts_in_hex(sent_hex: str | None) -> list[str]:
    if not sent_hex or sent_hex == "-":
        return []
    try:
        data = bytes.fromhex(sent_hex)
    except ValueError:
        return []
    out: list[str] = []
    i = 0
    while i + 5 <= len(data):
        rtype = data[i]
        if rtype not in (20, 21, 22, 23, 24):
            break
        ln = int.from_bytes(data[i + 3:i + 5], "big")
        body_start = i + 5
        body_end = body_start + ln
        if body_end > len(data):
            break
        if rtype == 21 and ln == 2:
            desc = data[body_start + 1]
            out.append(ALERT_NAMES.get(desc, f"alert_{desc}"))
        elif rtype == 21 and ln > 2:
            # Encrypted alert record (length > 2 bytes): ciphertext varies with IV
            out.append("encrypted_alert")
        i = body_end
    return out


def annotate_alert(label: str, sent_hex: str | None) -> str:
    names = alerts_in_hex(sent_hex)
    if not names:
        return label
    return label + "".join(f"+alert:{n}" for n in names)
