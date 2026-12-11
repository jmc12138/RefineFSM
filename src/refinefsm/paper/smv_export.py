"""Mealy-to-Kripke NuSMV (.smv) exporter and unbounded BDD verification runner.

Translates any RefineFSM learned Mealy machine M = (Q, q0, Sigma, O, delta, lambda)
augmented with state-variable snapshots sigma(V_state) into a standard NuSMV 2.x
Kripke model with:

  - Explicit composite Kripke state: (fsm_state, in_sym, out_sym, sigma_snap, v_1..v_m)
  - Explicit atomic proposition DEFINEs: in_<sym>, out_<out>, val_<v>_<c>
  - History monitor booleans for single-step / multi-step protocol events
  - Table 1 LTL properties (phi_1..phi_4) encoded in BOTH:
      (1) Past-time LTL form using NuSMV's once operator `O`
      (2) Pure-future LTL form eliminating `O` via weak-until:
            G(p -> O q)  <==>  (G !p) | ((!p) U q)
      (3) Pure-future monitor-boolean form:
            G(p -> hist_q)
    so real NuSMV unbounded BDD verification (`check_ltlspec`) directly verifies
    semantic equivalence across all formulations.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "LTLProperty",
    "DecodedEdge",
    "SmvExportResult",
    "NuSmvResult",
    "parse_mealy_output",
    "sanitize_smv_id",
    "export_mealy_to_smv",
    "run_nusmv",
]

_SMV_KEYWORDS = frozenset({
    "MODULE", "DEFINE", "MDEFINE", "CONSTANTS", "VAR", "IVAR", "FROZENVAR",
    "INIT", "TRANS", "INVAR", "SPEC", "CTLSPEC", "LTLSPEC", "PSLSPEC",
    "COMPUTE", "NAME", "INVARSPEC", "FAIRNESS", "JUSTICE", "COMPASSION",
    "ISA", "ASSIGN", "CONSTRAINT", "SIMPWFF", "CTLWFF", "LTLWFF", "PSLWFF",
    "COMPWFF", "IN", "MIN", "MAX", "MIRROR", "PRED", "PREDICATES", "process",
    "array", "of", "boolean", "integer", "real", "word", "word1", "bool",
    "signed", "unsigned", "extend", "resize", "sizeof", "uwconst", "swconst",
    "EX", "AX", "EF", "AF", "EG", "AG", "E", "F", "O", "G", "H", "X", "Y",
    "Z", "A", "U", "S", "V", "T", "BU", "EBF", "ABF", "EBG", "ABG", "case",
    "esac", "init", "next", "in", "union", "mod", "xor", "xnor", "self",
    "TRUE", "FALSE", "count", "abs", "max", "min", "toint", "typeof",
    "state", "step",
})


def sanitize_smv_id(raw: str, prefix: str = "ID_") -> str:
    """Return a valid, keyword-free NuSMV identifier."""
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", str(raw))
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned:
        cleaned = "empty"
    cand = f"{prefix}{cleaned}" if prefix else cleaned
    if not re.match(r"^[A-Za-z_]", cand) or cand in _SMV_KEYWORDS:
        cand = f"S_{cand}"
    return cand


def parse_mealy_output(raw_output: Any) -> Tuple[str, str, Dict[str, Any]]:
    """Decode a RefineFSM edge output field into (out_label, var_hex, var_dict)."""
    if isinstance(raw_output, dict):
        out_label = str(raw_output.get("out", "none"))
        var_val = raw_output.get("var", "")
        var_dict = {k: v for k, v in raw_output.items() if k not in ("out", "var", "err")}
        return out_label, str(var_val), var_dict
    text = str(raw_output or "")
    if text.startswith("[[") or text.startswith("[(") or text.startswith("{"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list) and parsed:
                step = parsed[-1]
                if isinstance(step, (list, tuple)):
                    d = {str(k): v for k, v in step}
                elif isinstance(step, dict):
                    d = {str(k): v for k, v in step.items()}
                else:
                    return text, "", {}
                out_label = str(d.get("out", "none"))
                var_hex = str(d.get("var", ""))
                var_dict = {k: v for k, v in d.items() if k not in ("out", "var", "err")}
                return out_label, var_hex, var_dict
            if isinstance(parsed, dict):
                out_label = str(parsed.get("out", "none"))
                var_hex = str(parsed.get("var", ""))
                var_dict = {k: v for k, v in parsed.items() if k not in ("out", "var", "err")}
                return out_label, var_hex, var_dict
        except (ValueError, SyntaxError, TypeError):
            pass
    return text or "none", "", {}


def decode_var_hex(var_hex: str, var_specs: Sequence[Tuple[str, int]]) -> Dict[str, int]:
    """Slice a packed hex snapshot according to [(name, byte_width), ...]."""
    out: Dict[str, int] = {}
    if not var_hex or not var_specs:
        return out
    off = 0
    for name, width in var_specs:
        nchars = 2 * width
        if off + nchars <= len(var_hex):
            chunk = var_hex[off:off + nchars]
            try:
                out[name] = int(chunk, 16)
            except ValueError:
                out[name] = 0
        else:
            out[name] = 0
        off += nchars
    return out


@dataclass(frozen=True)
class LTLProperty:
    """One temporal property with both past-time and pure-future encodings."""

    prop_id: str
    description: str
    rfc_clause: str
    past_formula: Optional[str] = None
    future_formula: Optional[str] = None
    monitor_formula: Optional[str] = None


@dataclass(frozen=True)
class DecodedEdge:
    src: str
    symbol: str
    dst: str
    out_label: str
    var_hex: str
    var_values: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SmvExportResult:
    name: str
    protocol: str
    smv_text: str
    n_mealy_states: int
    n_mealy_edges: int
    n_alphabet: int
    n_outputs: int
    n_sigma_values: int
    var_domains: Dict[str, List[Any]]
    properties: List[LTLProperty]


def _default_var_specs(protocol: str, target_hint: str, sample_hex: str) -> List[Tuple[str, int]]:
    """Infer byte-slice variable layouts for known RefineFSM targets."""
    hint = f"{protocol}:{target_hint}".lower()
    if "wolfssl" in hint and "tls13" in hint and len(sample_hex) == 10:
        # wolfssl13.py: acceptState(1), handShakeState(1), serverState(1),
        # handShakeDone(1), encryptionOn(1)
        return [
            ("acceptState", 1),
            ("handShakeState", 1),
            ("serverState", 1),
            ("handShakeDone", 1),
            ("encryptionOn", 1),
        ]
    if "wolfssl" in hint and "tls12" in hint and len(sample_hex) in (14, 26):
        # wolfssl.py: first 7 bytes are the 6 progress axes:
        # acceptState(1), handShakeState(1), serverState(1),
        # handShakeDone(1), msgsReceived(2), encryptionOn(1)
        return [
            ("acceptState", 1),
            ("handShakeState", 1),
            ("serverState", 1),
            ("handShakeDone", 1),
            ("msgsReceived", 2),
            ("encryptionOn", 1),
        ]
    if "openssl" in hint and len(sample_hex) == 40:
        # run_openssl_gate.py: 5 x 4-byte LE ints
        return [
            ("statem_state", 4),
            ("statem_hand_state", 4),
            ("statem_in_init", 4),
            ("s3_change_cipher_spec", 4),
            ("s3_tmp_cert_req", 4),
        ]
    if "openssl" in hint and len(sample_hex) == 28:
        return [
            ("statem_state", 4),
            ("statem_hand_state", 4),
            ("statem_in_init", 4),
            ("s3_ccs", 1),
            ("s3_cert_req", 1),
        ]
    if "gnutls" in hint and len(sample_hex) == 18:
        # gnutls_target.py: handshake_state(4), handshake_final_state(4), initial_negotiation_completed(1)
        return [
            ("handshake_state", 4),
            ("handshake_final_state", 4),
            ("initial_negotiation_completed", 1),
        ]
    if "s2n" in hint and len(sample_hex) == 32:
        # s2n_target.py: handshake_type(4), message_number(4), state_machine(4), end_of_messages(4)
        return [
            ("handshake_type", 4),
            ("message_number", 4),
            ("state_machine", 4),
            ("end_of_messages", 4),
        ]
    if "libssh" in hint and "libssh2" not in hint and len(sample_hex) == 18:
        # libssh_target.py: 9 projected 1-byte fields
        return [
            ("session_state", 1),
            ("dh_state", 1),
            ("session_flags", 1),
            ("connected", 1),
            ("auth_state", 1),
            ("auth_service_state", 1),
            ("auth_supported_methods", 1),
            ("server_authenticated", 1),
            ("server_signed_auth_success", 1),
        ]
    return []


def _classify_output_flags(out_label: str) -> Dict[str, bool]:
    low = out_label.lower()
    is_alert = any(k in low for k in (
        "alert:", "sent_150303", "unexpected_message", "bad_record",
        "decode_error", "illegal_parameter", "decrypt_error",
        "handshake_failure", "protocol_version", "record_overflow",
        "bad_certificate", "certificate_unknown", "disconnect",
    ))
    is_error = is_alert or any(k in low for k in (
        "error", "err-", "err_", "out_of_order", "side_error",
        "unknown_record_type", "duplicate_msg", "closed", "reject",
        "failed", "failure", "eof", "timeout", "verify_e", "sig_verify",
        "zero_return", "invalid_session", "unexpected_packet",
        "unexpected_handshake", "decryption_failed", "not_available",
        "bad_message", "decrypt", "safety", "parse_error",
        "verify_mac", "sanity_cipher", "buffer_error",
        "noresponse", "no_response", "session_ended", "unimplemented",
        "teacher_error",
    ))
    has_cert_req = "certreq" in low or "certificate_request" in low
    has_auth_success = "userauthsuccess" in low or "userauth_success" in low
    # In SSH (RFC 4253), client NewKeys after Server KexEcdhReply+NewKeys is
    # silently accepted with NoResponse(ret=0,err=0) or NO_RESPONSE (no disconnect).
    is_silent_accept = (
        ("noresponse(ret=0" in low)
        or (low.strip() == "no_response")
        or ("no_response|libssh2_error_eagain" in low)
    )
    is_ok_reply = not is_error
    return {
        "alert": is_alert,
        "error": is_error,
        "cert_req": has_cert_req,
        "auth_success": has_auth_success,
        "silent_accept": is_silent_accept,
        "ok": is_ok_reply,
    }


def _classify_input_flags(sym: str) -> Dict[str, bool]:
    low = sym.lower()
    return {
        "ch": "clienthello" in low or low in ("ch", "client_hello"),
        "cke": "cke" in low or "kexecdh" in low or "kexdh" in low or "keyexchange" in low,
        "ccs": low == "ccs" or low.startswith("ccs_") or "changecipherspec" in low,
        "fin": "finished" in low or low in ("fin", "finished_enc", "finished_13"),
        "cert": "cert" in low and "verify" not in low and "req" not in low,
        "cert_verify": "certverify" in low or "certificateverify" in low or "cv" == low,
        "cert_req": "certreq" in low or "certificate_request" in low,
        "pha_cert": "pha_cert" in low and "verify" not in low,
        "pha_cv": "pha_certverify" in low or "pha_cv" in low,
        "pha_fin": "pha_finished" in low or "pha_fin" in low,
        "appdata": "appdata" in low or "channeldata" in low,
        "kexinit": "kexinit" in low,
        "newkeys": "newkeys" in low,
        "userauth": "userauth" in low,
    }


def export_mealy_to_smv(
    machine: Mapping[str, Any],
    *,
    name: str = "protocol",
    protocol: str = "tls",
    var_specs: Optional[Sequence[Tuple[str, int]]] = None,
    initial_vars: Optional[Mapping[str, Any]] = None,
    custom_properties: Sequence[LTLProperty] = (),
    include_standard_properties: bool = True,
) -> SmvExportResult:
    """Translate a learned Mealy machine dict into a complete NuSMV 2.x Kripke model.

    Supports both:
      - RefineFSM `learn/machine.json` (`states`, `edges` with `from`/`class`/`to`/`output`)
      - Explicit Mealy dicts with `initial_state`, `state_snapshots`, `var_values`
    """
    raw_states = list(machine.get("states") or [])
    raw_edges = list(machine.get("edges") or [])
    if not raw_states and raw_edges:
        st_set = set()
        for e in raw_edges:
            st_set.add(str(e["from"]))
            st_set.add(str(e["to"]))
        raw_states = sorted(st_set)
    if not raw_states:
        raise ValueError("Cannot export empty Mealy machine (no states)")

    init_state_raw = str(machine.get("initial_state") or ("q0" if "q0" in raw_states else raw_states[0]))
    if init_state_raw not in raw_states:
        raw_states.insert(0, init_state_raw)

    # First pass: decode outputs & discover var_hex sample
    sample_hex = ""
    prelim = []
    for e in raw_edges:
        src = str(e["from"])
        sym = str(e.get("class") or e.get("input") or e.get("symbol") or "")
        dst = str(e["to"])
        out_label, var_hex, var_dict = parse_mealy_output(e.get("output"))
        if not var_hex and isinstance(e.get("var"), str):
            var_hex = e["var"]
        if isinstance(e.get("vars"), dict):
            var_dict = {**var_dict, **e["vars"]}
        if var_hex and not sample_hex:
            sample_hex = var_hex
        prelim.append((src, sym, dst, out_label, var_hex, var_dict))

    inferred_specs = list(var_specs) if var_specs is not None else _default_var_specs(
        protocol, name, sample_hex)

    decoded_edges: List[DecodedEdge] = []
    symbols_set = set()
    outputs_set = set()
    sigma_set = set()
    var_domains_raw: Dict[str, set] = {}

    for src, sym, dst, out_label, var_hex, var_dict in prelim:
        vvals: Dict[str, Any] = {}
        if inferred_specs and var_hex:
            vvals.update(decode_var_hex(var_hex, inferred_specs))
        vvals.update(var_dict)
        decoded_edges.append(DecodedEdge(
            src=src, symbol=sym, dst=dst,
            out_label=out_label, var_hex=var_hex, var_values=vvals))
        symbols_set.add(sym)
        outputs_set.add(out_label)
        if var_hex:
            sigma_set.add(var_hex)
        for vk, vv in vvals.items():
            var_domains_raw.setdefault(vk, set()).add(vv)

    # Include explicit initial variable valuations if provided
    init_var_vals: Dict[str, Any] = dict(initial_vars or {})
    for vk in var_domains_raw:
        if vk not in init_var_vals:
            # Default 0 for int/bool, else first sorted value
            sample_v = next(iter(var_domains_raw[vk]))
            init_var_vals[vk] = 0 if isinstance(sample_v, (int, bool)) else sample_v
        var_domains_raw[vk].add(init_var_vals[vk])

    symbols_sorted = sorted(symbols_set)
    outputs_sorted = sorted(outputs_set)
    sigma_sorted = sorted(sigma_set) if sigma_set else ["init"]

    # Ensure every VAR domain has >= 2 distinct values (NuSMV 2.6 promotes
    # single-value VARs to constants and rejects init()/next() on them).
    if len(raw_states) == 1:
        raw_states.append("__sink__")
    if len(symbols_sorted) == 1:
        symbols_sorted.append("__noop__")
    if len(sigma_sorted) == 1:
        sigma_sorted.append("__sigma_unused__")

    # Deterministic SMV identifier maps
    state_id = {s: sanitize_smv_id(s, "Q_") for s in raw_states}
    sym_id = {s: sanitize_smv_id(s, "IN_") for s in symbols_sorted}
    out_id = {o: f"OUT_{i}" for i, o in enumerate(outputs_sorted)}
    sig_id = {sg: sanitize_smv_id(sg, "SIG_") for sg in sigma_sorted}

    # Build lookup (src, sym) -> DecodedEdge (deterministic first if duplicates)
    trans_map: Dict[Tuple[str, str], DecodedEdge] = {}
    for de in decoded_edges:
        trans_map.setdefault((de.src, de.symbol), de)

    # Determine initial sigma
    init_sigma_raw = str(machine.get("initial_sigma") or "")
    if not init_sigma_raw:
        # Look for all-zero sigma of matching length if present
        zeros = "0" * len(sample_hex) if sample_hex else "init"
        init_sigma_raw = zeros if zeros in sig_id else sigma_sorted[0]
    if init_sigma_raw not in sig_id:
        sigma_sorted.insert(0, init_sigma_raw)
        sig_id[init_sigma_raw] = sanitize_smv_id(init_sigma_raw, "SIG_")

    # Check which semantic variables exist
    var_names_sorted = sorted(var_domains_raw.keys())
    var_smv_name = {v: sanitize_smv_id(v, "v_") for v in var_names_sorted}
    var_is_int: Dict[str, bool] = {}
    var_enum_map: Dict[str, Dict[Any, str]] = {}
    var_domains_out: Dict[str, List[Any]] = {}
    for v in var_names_sorted:
        vals = var_domains_raw[v]
        if all(isinstance(x, int) and not isinstance(x, bool) for x in vals):
            svals = sorted(vals)
            if len(svals) == 1:
                svals.append(svals[0] + 1)
            var_is_int[v] = True
            var_domains_out[v] = svals
        elif all(isinstance(x, bool) for x in vals):
            svals = [0, 1]
            var_is_int[v] = True
            var_domains_out[v] = svals
        else:
            svals = sorted(str(x) for x in vals)
            if len(svals) == 1:
                svals.append("__unused__")
            var_is_int[v] = False
            var_domains_out[v] = svals
            var_enum_map[v] = {x: sanitize_smv_id(f"{v}_{x}", "VAL_") for x in svals}

    # Pre-classify inputs & outputs for monitor booleans and APs
    in_flags = {s: _classify_input_flags(s) for s in symbols_sorted}
    out_flags = {o: _classify_output_flags(o) for o in outputs_sorted}

    def _or_expr(items: List[str]) -> str:
        return " | ".join(items) if items else "FALSE"

    lines: List[str] = []
    lines.append(f"-- RefineFSM Mealy-to-Kripke NuSMV Model: {name}")
    lines.append(f"-- Protocol: {protocol} | States: {len(raw_states)} | "
                 f"Alphabet: {len(symbols_sorted)} | Transitions: {len(trans_map)}")
    lines.append("-- Composite Kripke state: (fsm_state, in_sym, out_sym, sigma_snap, V_state)")
    lines.append("-- Output label legend:")
    for o in outputs_sorted:
        lines.append(f"--   {out_id[o]} = {o}")
    lines.append("")
    lines.append("MODULE main")
    lines.append("VAR")
    lines.append(f"  fsm_state : {{{', '.join(state_id[s] for s in raw_states)}}};")
    lines.append(f"  act : {{{', '.join(sym_id[s] for s in symbols_sorted)}}};")
    lines.append(f"  in_sym : {{IN_INIT, {', '.join(sym_id[s] for s in symbols_sorted)}}};")
    lines.append(f"  out_sym : {{OUT_NONE, {', '.join(out_id[o] for o in outputs_sorted)}}};")
    lines.append(f"  sigma_snap : {{{', '.join(sig_id[sg] for sg in sigma_sorted)}}};")
    for v in var_names_sorted:
        smv_v = var_smv_name[v]
        if var_is_int[v]:
            dom = ", ".join(str(x) for x in var_domains_out[v])
            lines.append(f"  {smv_v} : {{{dom}}};")
        else:
            dom = ", ".join(var_enum_map[v][x] for x in var_domains_out[v])
            lines.append(f"  {smv_v} : {{{dom}}};")

    # History monitor boolean variables (for comparing past-time `O` vs pure-future monitor)
    lines.append("  -- History monitor booleans (pure-future equivalents of past-time O predicates)")
    lines.append("  hist_cert_req : boolean;")
    lines.append("  hist_kex_ok : boolean;")
    lines.append("  hist_fin_ok : boolean;")
    lines.append("  hist_pha_cert_ok : boolean;")
    lines.append("  hist_pha_cv_ok : boolean;")
    lines.append("  hist_newkeys_ok : boolean;")
    lines.append("  hist_valid_cv : boolean;")
    lines.append("")

    # ASSIGN section
    lines.append("ASSIGN")
    lines.append(f"  init(fsm_state) := {state_id[init_state_raw]};")
    lines.append("  init(in_sym) := IN_INIT;")
    lines.append("  init(out_sym) := OUT_NONE;")
    lines.append(f"  init(sigma_snap) := {sig_id[init_sigma_raw]};")
    for v in var_names_sorted:
        smv_v = var_smv_name[v]
        iv = init_var_vals[v]
        if var_is_int[v]:
            iv_lit = str(int(iv))
        else:
            iv_lit = var_enum_map[v][str(iv)]
        lines.append(f"  init({smv_v}) := {iv_lit};")

    lines.append("  init(hist_cert_req) := FALSE;")
    lines.append("  init(hist_kex_ok) := FALSE;")
    lines.append("  init(hist_fin_ok) := FALSE;")
    lines.append("  init(hist_pha_cert_ok) := FALSE;")
    lines.append("  init(hist_pha_cv_ok) := FALSE;")
    lines.append("  init(hist_newkeys_ok) := FALSE;")
    lines.append("  init(hist_valid_cv) := FALSE;")
    lines.append("")

    # Transition relation for fsm_state
    lines.append("  next(fsm_state) := case")
    for (src, sym), de in sorted(trans_map.items()):
        lines.append(f"    fsm_state = {state_id[src]} & act = {sym_id[sym]} : {state_id[de.dst]};")
    lines.append("    TRUE : fsm_state;")
    lines.append("  esac;")
    lines.append("")

    # in_sym records the symbol fired to reach the current composite Kripke state
    lines.append("  next(in_sym) := act;")
    lines.append("")

    # out_sym
    lines.append("  next(out_sym) := case")
    for (src, sym), de in sorted(trans_map.items()):
        lines.append(f"    fsm_state = {state_id[src]} & act = {sym_id[sym]} : {out_id[de.out_label]};")
    lines.append("    TRUE : OUT_NONE;")
    lines.append("  esac;")
    lines.append("")

    # sigma_snap
    lines.append("  next(sigma_snap) := case")
    for (src, sym), de in sorted(trans_map.items()):
        sg = de.var_hex if de.var_hex in sig_id else init_sigma_raw
        lines.append(f"    fsm_state = {state_id[src]} & act = {sym_id[sym]} : {sig_id[sg]};")
    lines.append("    TRUE : sigma_snap;")
    lines.append("  esac;")
    lines.append("")

    # Individual state variables V_state
    for v in var_names_sorted:
        smv_v = var_smv_name[v]
        lines.append(f"  next({smv_v}) := case")
        for (src, sym), de in sorted(trans_map.items()):
            if v in de.var_values:
                val = de.var_values[v]
                lit = str(int(val)) if var_is_int[v] else var_enum_map[v][str(val)]
                lines.append(f"    fsm_state = {state_id[src]} & act = {sym_id[sym]} : {lit};")
        lines.append(f"    TRUE : {smv_v};")
        lines.append("  esac;")
        lines.append("")

    # Monitor boolean updates (synchronized with composite Kripke state transition!)
    # Note: In our composite Kripke state, in_sym & out_sym take their new values
    # in the NEXT state; using `next(out_CertReq)` / `next(...)` keeps hist_q == O(q)
    # exact at EVERY step t >= 0!
    lines.append("  next(hist_cert_req) := hist_cert_req | next(out_CertReq);")
    lines.append("  next(hist_kex_ok) := hist_kex_ok | next(step_kex_ok);")
    lines.append("  next(hist_fin_ok) := hist_fin_ok | next(step_fin_ok);")
    lines.append("  next(hist_pha_cert_ok) := hist_pha_cert_ok | next(step_pha_cert_ok);")
    lines.append("  next(hist_pha_cv_ok) := hist_pha_cv_ok | next(step_pha_cv_ok);")
    lines.append("  next(hist_newkeys_ok) := hist_newkeys_ok | next(step_newkeys_ok);")
    lines.append("  next(hist_valid_cv) := hist_valid_cv | next(step_valid_cv);")
    lines.append("")

    # DEFINE atomic propositions AP
    lines.append("DEFINE")
    for s in symbols_sorted:
        lines.append(f"  ap_in_{sanitize_smv_id(s, '')} := (in_sym = {sym_id[s]});")
    for o in outputs_sorted:
        lines.append(f"  ap_out_{out_id[o]} := (out_sym = {out_id[o]});")

    # Semantic AP groups
    alert_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if out_flags[o]["alert"]]
    err_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if out_flags[o]["error"]]
    certreq_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if out_flags[o]["cert_req"]]
    authsucc_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if out_flags[o]["auth_success"]]
    silent_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if out_flags[o]["silent_accept"]]
    ok_outs = [f"out_sym = {out_id[o]}" for o in outputs_sorted if not out_flags[o]["error"]]

    lines.append(f"  out_alert := {_or_expr(alert_outs)};")
    lines.append(f"  out_error := {_or_expr(err_outs)};")
    lines.append(f"  out_ok := (out_sym != OUT_NONE) & ({_or_expr(ok_outs)});")
    lines.append(f"  out_silent_accept := {_or_expr(silent_outs)};")
    lines.append(f"  out_CertReq := {_or_expr(certreq_outs)};")
    lines.append(f"  out_UserAuthSuccess := {_or_expr(authsucc_outs)};")

    kex_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted
               if in_flags[s]["ch"] or in_flags[s]["cke"] or in_flags[s]["ccs"]]
    fin_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted
               if in_flags[s]["fin"] and not in_flags[s]["pha_fin"]]
    cert_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted
                if in_flags[s]["cert"] and not in_flags[s]["pha_cert"]]
    pha_cert_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["pha_cert"]]
    pha_cv_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["pha_cv"]]
    pha_fin_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["pha_fin"]]
    kexinit_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["kexinit"]]
    newkeys_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["newkeys"]]
    userauth_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted if in_flags[s]["userauth"]]
    valid_cv_ins = [f"in_sym = {sym_id[s]}" for s in symbols_sorted
                    if in_flags[s]["cert_verify"] and "valid" in s.lower() and "bad" not in s.lower()
                    and "bypass" not in s.lower() and "mismatch" not in s.lower()]

    lines.append(f"  in_KexStep := {_or_expr(kex_ins)};")
    lines.append(f"  in_Fin := {_or_expr(fin_ins)};")
    lines.append(f"  in_Cert := {_or_expr(cert_ins)};")
    lines.append(f"  in_PhaCert := {_or_expr(pha_cert_ins)};")
    lines.append(f"  in_PhaCV := {_or_expr(pha_cv_ins)};")
    lines.append(f"  in_PhaFin := {_or_expr(pha_fin_ins)};")
    lines.append(f"  in_KexInit := {_or_expr(kexinit_ins)};")
    lines.append(f"  in_NewKeys := {_or_expr(newkeys_ins)};")
    lines.append(f"  in_UserAuth := {_or_expr(userauth_ins)};")
    lines.append(f"  in_ValidCV := {_or_expr(valid_cv_ins)};")

    lines.append("  step_kex_ok := in_KexStep & out_ok;")
    lines.append("  step_fin_ok := in_Fin & out_ok;")
    lines.append("  step_pha_cert_ok := in_PhaCert & out_ok;")
    lines.append("  step_pha_cv_ok := in_PhaCV & out_ok;")
    lines.append("  step_pha_fin_ok := in_PhaFin & out_ok;")
    lines.append("  step_newkeys_ok := in_NewKeys & (out_ok | out_silent_accept);")
    lines.append("  step_valid_cv := in_ValidCV & out_ok;")

    # State-variable valuation APs: val_<var>_<c>
    for v in var_names_sorted:
        smv_v = var_smv_name[v]
        for val in var_domains_out[v]:
            lit = str(val) if var_is_int[v] else var_enum_map[v][str(val)]
            ap_name = sanitize_smv_id(f"val_{v}_{val}", "")
            lines.append(f"  {ap_name} := ({smv_v} = {lit});")

    # Derived high-level protocol predicates for Table 1 properties
    if "handShakeDone" in var_smv_name:
        lines.append(f"  val_hsDone_1 := ({var_smv_name['handShakeDone']} = 1);")
    elif "initial_negotiation_completed" in var_smv_name:
        lines.append(f"  val_hsDone_1 := ({var_smv_name['initial_negotiation_completed']} = 1);")
    elif "message_number" in var_smv_name and 10 in var_domains_out.get("message_number", []):
        lines.append(f"  val_hsDone_1 := ({var_smv_name['message_number']} = 10);")
    elif "statem_state" in var_smv_name and "statem_in_init" in var_smv_name and 4 in var_domains_out.get("statem_state", []):
        lines.append(f"  val_hsDone_1 := ({var_smv_name['statem_in_init']} = 0 & {var_smv_name['statem_state']} = 4);")
    elif "statem_hand_state" in var_smv_name and "statem_in_init" in var_smv_name:
        lines.append(f"  val_hsDone_1 := ({var_smv_name['statem_in_init']} = 0 & {var_smv_name['statem_hand_state']} != 0);")
    else:
        lines.append("  val_hsDone_1 := (in_Fin & out_ok);")

    if "peerAuthGood" in var_smv_name:
        lines.append(f"  val_peerAuth_1 := ({var_smv_name['peerAuthGood']} = 1);")
    elif "havePeerVerify" in var_smv_name:
        lines.append(f"  val_peerAuth_1 := ({var_smv_name['havePeerVerify']} = 1);")
    elif cert_ins:
        # Proxy for unsolicited client Certificate acceptance when peerAuth flag is not in V_state projection
        lines.append("  val_peerAuth_1 := (in_Cert & out_ok);")
    else:
        lines.append("  val_peerAuth_1 := FALSE;")

    if "server_authenticated" in var_smv_name:
        lines.append(f"  val_auth_1 := ({var_smv_name['server_authenticated']} = 1);")
    elif "authenticated" in var_smv_name:
        lines.append(f"  val_auth_1 := ({var_smv_name['authenticated']} = 1);")
    elif authsucc_outs:
        lines.append("  val_auth_1 := out_UserAuthSuccess;")
    else:
        # Bounded SSH KEX models with no UserAuthSuccess output have not reached authentication
        lines.append("  val_auth_1 := FALSE;")

    lines.append("")

    # Build LTL properties (Table 1 + custom)
    props: List[LTLProperty] = list(custom_properties)
    if include_standard_properties:
        low_proto = protocol.lower()
        if "tls" in low_proto:
            # phi_1: Peer authentication requires prior CertificateRequest
            # Past:   G (val_peerAuth_1 -> O out_CertReq)
            # Future: (G (!val_peerAuth_1)) | ((!val_peerAuth_1) U out_CertReq)
            # Mon:    G (val_peerAuth_1 -> hist_cert_req)
            props.append(LTLProperty(
                prop_id="phi_1",
                description="Peer authentication requires prior CertificateRequest",
                rfc_clause="RFC 8446 Sec 4.4.2",
                past_formula="G (val_peerAuth_1 -> O out_CertReq)",
                future_formula="(G (!val_peerAuth_1)) | ((!val_peerAuth_1) U out_CertReq)",
                monitor_formula="G (val_peerAuth_1 -> hist_cert_req)",
            ))
            # phi_2: Handshake completion requires established keys and verified peer Finished
            # Past:   G (val_hsDone_1 -> (O step_kex_ok & O step_fin_ok))
            # Future: ((G !val_hsDone_1) | ((!val_hsDone_1) U step_kex_ok)) & ((G !val_hsDone_1) | ((!val_hsDone_1) U step_fin_ok))
            # Mon:    G (val_hsDone_1 -> (hist_kex_ok & hist_fin_ok))
            props.append(LTLProperty(
                prop_id="phi_2",
                description="Handshake completion requires prior key establishment and verified peer Finished",
                rfc_clause="RFC 8446 Sec 4.4",
                past_formula="G (val_hsDone_1 -> ((O step_kex_ok) & (O step_fin_ok)))",
                future_formula="((G (!val_hsDone_1)) | ((!val_hsDone_1) U step_kex_ok)) & ((G (!val_hsDone_1)) | ((!val_hsDone_1) U step_fin_ok))",
                monitor_formula="G (val_hsDone_1 -> (hist_kex_ok & hist_fin_ok))",
            ))
            # phi_3: Post-handshake authentication Finished requires prior PHA Certificate
            if pha_fin_ins:
                props.append(LTLProperty(
                    prop_id="phi_3",
                    description="Post-handshake authentication Finished requires prior PHA Certificate",
                    rfc_clause="RFC 8446 Sec 4.6.2",
                    past_formula="G (step_pha_fin_ok -> O step_pha_cert_ok)",
                    future_formula="(G (!step_pha_fin_ok)) | ((!step_pha_fin_ok) U step_pha_cert_ok)",
                    monitor_formula="G (step_pha_fin_ok -> hist_pha_cert_ok)",
                ))
        elif "ssh" in low_proto:
            # phi_4: Key exchange initiation blocks authentication until NewKeys takes effect
            # Uses pure-future obligation (weak until so infinite traces without NewKeys are also constrained!)
            props.append(LTLProperty(
                prop_id="phi_4",
                description="KexInit blocks authentication until NewKeys takes effect",
                rfc_clause="RFC 4253 Sec 7.3",
                past_formula="G (val_auth_1 -> O step_newkeys_ok)",
                future_formula="(G (!val_auth_1)) | ((!val_auth_1) U step_newkeys_ok)",
                monitor_formula="G (val_auth_1 -> hist_newkeys_ok)",
            ))
            props.append(LTLProperty(
                prop_id="phi_4_obl",
                description="After unauthenticated KexInit, auth does not succeed until NewKeys or error/disconnect",
                rfc_clause="RFC 4253 Sec 7.3",
                past_formula=None,
                future_formula="G ((in_KexInit & !val_auth_1) -> ((G (!val_auth_1)) | ((!val_auth_1) U (in_NewKeys | out_error))))",
                monitor_formula=None,
            ))

    lines.append("-- LTL Specifications (Past-time O form, Pure-future Weak-Until form, and History-Monitor form)")
    for p in props:
        lines.append(f"-- [{p.prop_id}] ({p.rfc_clause}): {p.description}")
        if p.past_formula:
            lines.append(f"LTLSPEC NAME {sanitize_smv_id(p.prop_id + '_past', '')} := {p.past_formula};")
        if p.future_formula:
            lines.append(f"LTLSPEC NAME {sanitize_smv_id(p.prop_id + '_future', '')} := {p.future_formula};")
        if p.monitor_formula:
            lines.append(f"LTLSPEC NAME {sanitize_smv_id(p.prop_id + '_monitor', '')} := {p.monitor_formula};")

    smv_text = "\n".join(lines) + "\n"
    return SmvExportResult(
        name=name,
        protocol=protocol,
        smv_text=smv_text,
        n_mealy_states=len(raw_states),
        n_mealy_edges=len(trans_map),
        n_alphabet=len(symbols_sorted),
        n_outputs=len(outputs_sorted),
        n_sigma_values=len(sigma_sorted),
        var_domains=var_domains_out,
        properties=props,
    )


@dataclass
class NuSmvResult:
    smv_path: str
    nusmv_version: str
    returncode: int
    wall_seconds: float
    reachable_states: Optional[str]
    total_states: Optional[str]
    diameter: Optional[int]
    specs: List[Dict[str, Any]]
    past_future_equivalent: bool
    raw_stdout: str
    raw_stderr: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "smv_path": self.smv_path,
            "nusmv_version": self.nusmv_version,
            "returncode": self.returncode,
            "wall_seconds": round(self.wall_seconds, 4),
            "reachable_states": self.reachable_states,
            "total_states": self.total_states,
            "diameter": self.diameter,
            "specs": self.specs,
            "past_future_equivalent": self.past_future_equivalent,
        }


def run_nusmv(
    smv_path: str,
    nusmv_bin: str = "NuSMV",
    *,
    timeout_s: float = 120.0,
) -> NuSmvResult:
    """Run real NuSMV unbounded BDD verification (`check_ltlspec`, NOT BMC)."""
    spec_names: List[str] = []
    with open(smv_path, "r", encoding="utf-8") as fh:
        for line in fh:
            mn = re.match(r"^\s*LTLSPEC\s+NAME\s+(\w+)\s*:=", line)
            if mn:
                spec_names.append(mn.group(1))

    cmd_lines = [
        "set on_failure_script_quits 1",
        "go",
        "print_reachable_states",
    ]
    if spec_names:
        for nm in spec_names:
            cmd_lines.append(f'echo "===SPEC:{nm}==="')
            cmd_lines.append(f"check_ltlspec -P {nm}")
    else:
        cmd_lines.append("check_ltlspec")
    cmd_lines.append("quit")
    cmd_script = "\n".join(cmd_lines) + "\n"

    fd, script_path = tempfile.mkstemp(suffix=".cmd")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(cmd_script)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [nusmv_bin, "-source", script_path, smv_path],
            capture_output=True, text=True, timeout=timeout_s,
        )
        elapsed = time.perf_counter() - t0
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    version = ""
    for line in stdout.splitlines():
        if "This is NuSMV" in line:
            version = line.strip("* ").strip()
            break

    reachable = None
    total = None
    diameter = None
    m_reach = re.search(r"reachable states:\s*([^\s(]+)\s*\(2\^", stdout)
    if m_reach:
        reachable = m_reach.group(1)
    m_tot = re.search(r"out of\s*([^\s(]+)\s*\(2\^", stdout)
    if m_tot:
        total = m_tot.group(1)
    m_diam = re.search(r"system diameter:\s*(\d+)", stdout)
    if m_diam:
        diameter = int(m_diam.group(1))

    # Parse every `-- specification ... is true/false` block + counterexample trace
    specs: List[Dict[str, Any]] = []
    spec_pattern = re.compile(r"^-- specification\s+(.*?)\s+is\s+(true|false)\s*$")
    marker_pattern = re.compile(r"^===SPEC:(\w+)===$")
    lines_out = stdout.splitlines()
    current_name = ""
    i = 0
    while i < len(lines_out):
        mm = marker_pattern.match(lines_out[i].strip())
        if mm:
            current_name = mm.group(1)
            i += 1
            continue
        m = spec_pattern.match(lines_out[i])
        if m:
            formula = m.group(1).strip()
            verdict = (m.group(2) == "true")
            cex_lines: List[str] = []
            cex_inputs: List[str] = []
            i += 1
            while i < len(lines_out) and not spec_pattern.match(lines_out[i]) and not marker_pattern.match(lines_out[i].strip()):
                ln = lines_out[i]
                if not verdict:
                    cex_lines.append(ln)
                    mi = re.search(r"\bin_sym\s*=\s*(IN_\w+)", ln)
                    if mi and mi.group(1) != "IN_INIT":
                        cex_inputs.append(mi.group(1))
                i += 1
            specs.append({
                "name": current_name,
                "formula": formula,
                "verdict": verdict,
                "counterexample_inputs": cex_inputs,
                "counterexample_excerpt": "\n".join(cex_lines[:40]),
            })
        else:
            i += 1

    # Verify past == future == monitor for every base property id
    groups: Dict[str, Dict[str, bool]] = {}
    for sp in specs:
        nm = sp.get("name", "")
        for suffix in ("_past", "_future", "_monitor"):
            if nm.endswith(suffix):
                base = nm[:-len(suffix)]
                groups.setdefault(base, {})[suffix[1:]] = sp["verdict"]
    equiv = all(len(set(v.values())) <= 1 for v in groups.values())

    return NuSmvResult(
        smv_path=smv_path,
        nusmv_version=version,
        returncode=proc.returncode,
        wall_seconds=elapsed,
        reachable_states=reachable,
        total_states=total,
        diameter=diameter,
        specs=specs,
        past_future_equivalent=equiv,
        raw_stdout=stdout,
        raw_stderr=stderr,
    )
