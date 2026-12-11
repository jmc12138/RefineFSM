"""V_state projection by LAYOUT region name.

The v3 harnesses print ``LAYOUT name:offset:length ...`` once at startup;
``VAR`` is the concatenation of those regions.  The paper learner must see
only semantic state axes (Eq. 1 projects V_state).  Hard-coded byte offsets
are how the libssh gate first exploded: the projection accidentally included
``server_pubkey_queries``, a harness counter that increments on every
public-key query, so every repeated ``UserAuthPublicKeyQuery`` prefix became
a fresh sigma and the paper L* table grew without bound.

Selecting by region NAME, with an explicit allow-list, keeps counters and
per-call scratch out of the projection and fails loudly on a renamed or
missing region instead of silently producing a shorter sigma.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence


def layout_regions(layout) -> list[dict]:
    """Normalize a parsed LAYOUT into ``[{name, offset, length}, ...]``.

    Accepts the list form used by the SSH SULs (``learn_libssh2`` /
    ``libssh_profile``) and a raw ``LAYOUT`` line string.  The raw form is
    ``LAYOUT name:off:len ...``.
    """
    if isinstance(layout, str):
        if not layout.startswith("LAYOUT"):
            raise ValueError(f"not a LAYOUT line: {layout[:40]!r}")
        out = []
        for token in layout.split()[1:]:
            name, off, length = token.rsplit(":", 2)
            out.append({"name": name, "offset": int(off),
                        "length": int(length)})
        return out
    out = []
    for item in layout or ():
        if isinstance(item, Mapping):
            out.append({"name": str(item["name"]),
                        "offset": int(item["offset"]),
                        "length": int(item["length"])})
        else:  # (name, offset, length)
            name, off, length = item
            out.append({"name": str(name), "offset": int(off),
                        "length": int(length)})
    return out


def projection_offsets(layout, names: Sequence[str], *,
                       first_byte: bool = True) -> list[int]:
    """Byte offsets to project, in ``names`` order.

    ``first_byte=True`` takes one byte per region (the conventional
    scalar/enum projection); ``False`` takes every byte of the region.
    Unknown names raise ``KeyError`` — a silent skip would make a truncated
    sigma look like a converged state.
    """
    regions = {r["name"]: r for r in layout_regions(layout)}
    missing = [n for n in names if n not in regions]
    if missing:
        raise KeyError(f"LAYOUT has no region(s) {missing}; "
                       f"known: {sorted(regions)[:20]}")
    offsets: list[int] = []
    for name in names:
        region = regions[name]
        width = 1 if first_byte else region["length"]
        offsets.extend(range(region["offset"], region["offset"] + width))
    return offsets


def reject_counters(names: Iterable[str],
                    counters: Iterable[str]) -> list[str]:
    """Guard used by target configs: semantic names must not include a
    known counter/scratch region."""
    bad = sorted(set(names) & set(counters))
    if bad:
        raise ValueError(f"counter/scratch region(s) in projection: {bad}")
    return list(names)


# Documented counter/scratch regions per cell.  These may be useful for
# audit/telemetry but must never enter the Eq.-1 sigma projection.
KNOWN_COUNTERS = {
    "libssh": {
        "send_seq", "recv_seq", "alive", "extensions",
        "pending_call_state", "global_req_state", "auth_current_method",
        "server_pubkey_queries", "server_denied_auths",
        "opts_rekey_data", "opts_rekey_time",
    },
    "libssh2": {
        "send_seq", "recv_seq", "last_errno", "err_code",
        "session.local_seqno", "session.remote_seqno",
        "session.err_code", "session.next_channel",
        "session.kexinit_data_len",
    },
    "openssh": {
        "ssh.dispatch_skip_packets", "auth.attempt", "auth.failures",
        "auth.nprev_keys",
    },
    "asyncssh": {
        "conn.send_seq", "conn.recv_seq", "conn.rekey_bytes_sent",
        "channels.next_recv_chan", "channel0.recv_chan", "channel0.send_chan",
        "channel0.recv_window", "channel0.send_window",
        "channel0.recv_pktsize", "channel0.send_pktsize",
    },
}

# Semantic V_state axes per cell (ground truth in
# docs/state-variable-ground-truth-2026-11-09.md, mapped to the harness's
# LAYOUT names).  Adapters should pass these through
# ``projection_offsets(layout, SEMANTIC_AXES[cell])``.
SEMANTIC_AXES = {
    "libssh": [
        "session_state", "dh_state", "session_flags", "connected",
        "auth_state", "auth_service_state", "auth_supported_methods",
        "server_authenticated", "server_signed_auth_success",
    ],
    "libssh2": [
        "session.flags", "session.burn_optimistic_kexinit",
        "session.kex_strict", "session.kexinit_state",
        "session.fullpacket_state", "session.fullpacket_packet_type",
        "kex.state", "kex.exchange_state", "kex.exchange_burn_state",
    ],
    "openssh": [
        "kex.done", "kex.flags",
        "auth.success", "auth.authenticated", "auth.postponed", "auth.valid",
        "newkeys0.enc.enabled", "newkeys0.mac.enabled",
        "newkeys1.enc.enabled", "newkeys1.mac.enabled",
        "channel0.istate", "channel0.ostate", "channel0.have_remote_id",
    ],
    "asyncssh": [
        "conn.kexinit_sent", "conn.kex_complete", "conn.strict_kex",
        "conn.ignore_first_kex", "conn.next_service_id",
        "conn.send_encryption_present", "conn.recv_encryption_present",
        "auth.in_progress", "auth.complete", "auth.final", "auth.was_trivial",
        "channel0.recv_state_id", "channel0.send_state_id",
    ],
}
