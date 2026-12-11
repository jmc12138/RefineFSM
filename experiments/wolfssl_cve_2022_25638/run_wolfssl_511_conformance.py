#!/usr/bin/env python3
"""End-to-end RefineFSM TLS 1.3 conformance study on wolfSSL 5.1.1 (CVE-2022-25638)
vs official PR #4813 patched build.

Pipeline:
  1. Plaintext probing over CertificateVerify.sig_algo after an RSA client Certificate
     (monitoring V_state = {acceptState, handShakeState, serverState, handShakeDone,
      encryptionOn, havePeerVerify}).
  2. Algorithm 1-2 (AlphabetBuilder + Isolate) isolates sig_algo mismatches that
     advance havePeerVerify 0 -> 1 without valid TLS 1.3 RSA-PSS transcript verification.
  3. Grey-box PaperLStar infers the complete Mealy state machine.
  4. export_mealy_to_smv translates the learned Mealy machine to Kripke NuSMV `.smv`
     encoding phi_cve_2022_25638 in both past-time O and pure-future weak-until forms.
  5. Real NuSMV unbounded BDD model checking verifies FALSE (with counterexample trace)
     on unmodified wolfSSL 5.1.1 and TRUE on the PR #4813 patched build, followed by
     concrete wire replay.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "src"))

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from refinefsm.paper.adapters import IsolateResult, ProbeObservation
from refinefsm.paper.alphabuild import AlphabetBuilder
from refinefsm.paper.learn import PaperLStar
from refinefsm.paper.messages import FieldSpec, MessageSpec, Mutation
from refinefsm.paper.smv_export import LTLProperty, export_mealy_to_smv, run_nusmv


# --- Minimal real TLS 1.3 (RFC 8446, TLS_AES_128_GCM_SHA256 / X25519) key schedule ---

def hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    if not salt:
        salt = b"\x00" * 32
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def hkdf_expand_label(secret: bytes, label: bytes, context: bytes, length: int) -> bytes:
    full_label = b"tls13 " + label
    hkdf_label = struct.pack("!HB", length, len(full_label)) + full_label + struct.pack("!B", len(context)) + context
    out, t, ctr = b"", b"", 1
    while len(out) < length:
        t = hmac.new(secret, t + hkdf_label + bytes([ctr]), hashlib.sha256).digest()
        out += t
        ctr += 1
    return out[:length]


def hs_msg(msg_type: int, body: bytes) -> bytes:
    return bytes([msg_type]) + len(body).to_bytes(3, "big") + body


def tls_record(rec_type: int, payload: bytes) -> bytes:
    return struct.pack("!BHH", rec_type, 0x0303, len(payload)) + payload


def encrypt_tls13(key: bytes, iv: bytes, seq: int, inner_type: int, plaintext: bytes) -> bytes:
    inner = plaintext + bytes([inner_type])
    nonce = bytes(a ^ b for a, b in zip(iv, seq.to_bytes(12, "big")))
    aad = struct.pack("!BHH", 23, 0x0303, len(inner) + 16)
    ct = AESGCM(key).encrypt(nonce, inner, aad)
    return aad + ct


def decrypt_tls13(key: bytes, iv: bytes, seq: int, rec_payload: bytes) -> tuple[int, bytes]:
    nonce = bytes(a ^ b for a, b in zip(iv, seq.to_bytes(12, "big")))
    aad = struct.pack("!BHH", 23, 0x0303, len(rec_payload))
    pt = AESGCM(key).decrypt(nonce, rec_payload, aad)
    i = len(pt) - 1
    while i >= 0 and pt[i] == 0:
        i -= 1
    return pt[i], pt[:i]


def parse_tls_records(raw: bytes) -> list[tuple[int, bytes]]:
    out, i = [], 0
    while i + 5 <= len(raw):
        rt = raw[i]
        ln = int.from_bytes(raw[i + 3:i + 5], "big")
        if i + 5 + ln > len(raw):
            break
        out.append((rt, raw[i + 5:i + 5 + ln]))
        i += 5 + ln
    return out


class Wolf511Harness:
    def __init__(self, binary: str, srv_cert: str, srv_key: str, ca_cert: str):
        self.proc = subprocess.Popen(
            [binary, "persistent", srv_cert, srv_key, ca_cert],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        layout = self.proc.stdout.readline().strip()
        if not layout.startswith("LAYOUT "):
            raise RuntimeError(f"Unexpected startup: {layout!r} stderr={self.proc.stderr.read()!r}")
        self.layout = layout

    def new_session(self) -> str:
        self.proc.stdin.write("NEW\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        return ln.split()[-1]

    def run_wire(self, wire: bytes) -> dict:
        self.proc.stdin.write(f"RUN {wire.hex()}\n")
        self.proc.stdin.flush()
        ln = self.proc.stdout.readline().strip()
        parts = dict(tok.split("=", 1) for tok in ln.split()[1:] if "=" in tok)
        return {
            "out": parts.get("out", ""),
            "ret": int(parts.get("ret", "0")),
            "err": int(parts.get("err", "0")),
            "var": parts.get("var", ""),
            "sent": "" if parts.get("sent", "-") == "-" else parts.get("sent", ""),
        }

    def close(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            self.proc.kill()


class Tls13MtlsSession:
    def __init__(self, client_cert_pem: str, client_key_pem: str):
        cert = x509.load_pem_x509_certificate(open(client_cert_pem, "rb").read())
        self.client_cert_der = cert.public_bytes(serialization.Encoding.DER)
        self.client_key = serialization.load_pem_private_key(open(client_key_pem, "rb").read(), password=None)
        self.reset()

    def reset(self):
        self.priv = x25519.X25519PrivateKey.generate()
        self.pub_bytes = self.priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.transcript = bytearray()
        self.c_hs_key = self.c_hs_iv = self.s_hs_key = self.s_hs_iv = None
        self.c_hs_traffic = None
        self.c_seq = 0
        self.s_seq = 0
        self.ch_sent = False

    def build_client_hello(self) -> bytes:
        # X25519 key_share + supported_versions(0x0304) + sig_algs(RSA-PSS/ECDSA/RSA-PKCS1)
        ks_entry = struct.pack("!HH", 0x001D, len(self.pub_bytes)) + self.pub_bytes
        ks_ext = struct.pack("!H", len(ks_entry)) + ks_entry
        exts = b"".join([
            struct.pack("!HH", 0x002B, 3) + b"\x02\x03\x04",
            struct.pack("!HH", 0x000A, 4) + b"\x00\x02\x00\x1d",
            struct.pack("!HH", 0x000D, 10) + b"\x00\x08\x08\x04\x04\x03\x04\x01\x05\x01",
            struct.pack("!HH", 0x0033, len(ks_ext)) + ks_ext,
        ])
        body = (
            b"\x03\x03" + os.urandom(32) + b"\x00"
            + b"\x00\x02\x13\x01" + b"\x01\x00"
            + struct.pack("!H", len(exts)) + exts
        )
        msg = hs_msg(1, body)
        self.transcript.extend(msg)
        self.ch_sent = True
        return struct.pack("!BHH", 22, 0x0301, len(msg)) + msg

    def process_server_flight(self, sent_hex: str) -> None:
        if not sent_hex:
            return
        recs = parse_tls_records(bytes.fromhex(sent_hex))
        for rt, payload in recs:
            if rt == 22 and payload and payload[0] == 2:
                self.transcript.extend(payload)
                # Extract ServerHello X25519 key_share
                off = 4 + 2 + 32
                sid_len = payload[off]; off += 1 + sid_len
                off += 2 + 1
                ext_len = int.from_bytes(payload[off:off + 2], "big"); off += 2
                end = off + ext_len
                srv_pub = None
                while off + 4 <= end:
                    et = int.from_bytes(payload[off:off + 2], "big")
                    el = int.from_bytes(payload[off + 2:off + 4], "big")
                    ed = payload[off + 4:off + 4 + el]
                    off += 4 + el
                    if et == 0x0033 and len(ed) >= 4:
                        kl = int.from_bytes(ed[2:4], "big")
                        srv_pub = ed[4:4 + kl]
                if srv_pub:
                    shared = self.priv.exchange(x25519.X25519PublicKey.from_public_bytes(srv_pub))
                    early = hkdf_extract(b"", b"\x00" * 32)
                    derived = hkdf_expand_label(early, b"derived", hashlib.sha256(b"").digest(), 32)
                    hs_sec = hkdf_extract(derived, shared)
                    th = hashlib.sha256(self.transcript).digest()
                    self.c_hs_traffic = hkdf_expand_label(hs_sec, b"c hs traffic", th, 32)
                    s_hs_traffic = hkdf_expand_label(hs_sec, b"s hs traffic", th, 32)
                    self.c_hs_key = hkdf_expand_label(self.c_hs_traffic, b"key", b"", 16)
                    self.c_hs_iv = hkdf_expand_label(self.c_hs_traffic, b"iv", b"", 12)
                    self.s_hs_key = hkdf_expand_label(s_hs_traffic, b"key", b"", 16)
                    self.s_hs_iv = hkdf_expand_label(s_hs_traffic, b"iv", b"", 12)
            elif rt == 23 and self.s_hs_key is not None:
                try:
                    itype, pt = decrypt_tls13(self.s_hs_key, self.s_hs_iv, self.s_seq, payload)
                    self.s_seq += 1
                    if itype == 22:
                        self.transcript.extend(pt)
                except Exception:
                    pass

    def encrypt_hs(self, hs_plaintext: bytes, update_transcript: bool = True) -> bytes:
        if update_transcript:
            self.transcript.extend(hs_plaintext)
        if self.c_hs_key is None:
            return tls_record(22, hs_plaintext)
        rec = encrypt_tls13(self.c_hs_key, self.c_hs_iv, self.c_seq, 22, hs_plaintext)
        self.c_seq += 1
        return rec

    def build_client_cert_plaintext(self) -> bytes:
        entry = len(self.client_cert_der).to_bytes(3, "big") + self.client_cert_der + b"\x00\x00"
        body = b"\x00" + len(entry).to_bytes(3, "big") + entry
        return hs_msg(11, body)

    def build_cv_valid_rsapss_plaintext(self) -> bytes:
        th = hashlib.sha256(self.transcript).digest()
        to_sign = b" " * 64 + b"TLS 1.3, client CertificateVerify\x00" + th
        sig = self.client_key.sign(
            to_sign,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )
        return hs_msg(15, struct.pack("!HH", 0x0804, len(sig)) + sig)

    def build_cv_unmatched_rsapss_plaintext(self, sig_algo: int = 0x0804) -> bytes:
        # PKCS#1 v1.5 signature over a fixed non-transcript digest (valid RSA key block,
        # NOT a valid TLS 1.3 transcript PSS signature — must be rejected by RFC 8446 Sec 4.4.3).
        sig = self.client_key.sign(b"non-transcript-conformance-probe", padding.PKCS1v15(), hashes.SHA256())
        return hs_msg(15, struct.pack("!HH", sig_algo, len(sig)) + sig)

    def build_finished_plaintext(self) -> bytes:
        if self.c_hs_traffic is None:
            return hs_msg(20, b"\x00" * 32)
        fin_key = hkdf_expand_label(self.c_hs_traffic, b"finished", b"", 32)
        th = hashlib.sha256(self.transcript).digest()
        vdata = hmac.new(fin_key, th, hashlib.sha256).digest()
        return hs_msg(20, vdata)


class Wolf511Target:
    protocol = "tls13"
    role = "server"

    def __init__(self, binary: str, cert_dir: str):
        self.harness = Wolf511Harness(
            binary,
            os.path.join(cert_dir, "server-cert.pem"),
            os.path.join(cert_dir, "server-key.pem"),
            os.path.join(cert_dir, "ca-cert.pem"),
        )
        self.sess = Tls13MtlsSession(
            os.path.join(cert_dir, "client-cert.pem"),
            os.path.join(cert_dir, "client-key.pem"),
        )
        self._sigma0 = ["clienthello_13", "client_cert_rsa", "cv_valid_rsapss", "cv_unmatched_rsapss", "finished_13"]
        self._q0 = {"q_cert": ("clienthello_13", "client_cert_rsa")}
        self.reps = {}
        self.runs = 0

    def restore_mode(self): return "replay"
    def q0_accesses(self): return {k: list(v) for k, v in self._q0.items()}
    def sigma0(self): return list(self._sigma0)
    def state_variables(self):
        return ["acceptState", "handShakeState", "serverState", "handShakeDone", "encryptionOn", "havePeerVerify"]

    def _step(self, sym_name: str, raw_plaintext_override: bytes | None = None) -> dict:
        self.runs += 1
        if sym_name == "clienthello_13":
            wire = self.sess.build_client_hello()
            obs = self.harness.run_wire(wire)
            self.sess.process_server_flight(obs["sent"])
            return obs
        if raw_plaintext_override is not None:
            wire = self.sess.encrypt_hs(raw_plaintext_override)
            return self.harness.run_wire(wire)
        if sym_name in self.reps:
            rep = self.reps[sym_name]
            pt = self.sess.build_cv_unmatched_rsapss_plaintext(sig_algo=rep.representative)
            return self.harness.run_wire(self.sess.encrypt_hs(pt))
        if sym_name == "client_cert_rsa":
            return self.harness.run_wire(self.sess.encrypt_hs(self.sess.build_client_cert_plaintext()))
        if sym_name == "cv_valid_rsapss":
            return self.harness.run_wire(self.sess.encrypt_hs(self.sess.build_cv_valid_rsapss_plaintext()))
        if sym_name == "cv_unmatched_rsapss":
            return self.harness.run_wire(self.sess.encrypt_hs(self.sess.build_cv_unmatched_rsapss_plaintext(0x0804)))
        if sym_name == "finished_13":
            return self.harness.run_wire(self.sess.encrypt_hs(self.sess.build_finished_plaintext()))
        raise KeyError(sym_name)

    def _replay(self, q: str) -> dict:
        self.sess.reset()
        init_var = self.harness.new_session()
        obs = {"out": "init", "err": 0, "var": init_var, "sent": ""}
        for sym in self._q0[q]:
            obs = self._step(sym)
        return obs

    def sigma_pre(self, q: str) -> str:
        return self._replay(q)["var"]

    def message_model(self, alpha: str) -> MessageSpec:
        if alpha == "cv_unmatched_rsapss":
            base = self.sess.build_cv_unmatched_rsapss_plaintext(0x0804)
            fields = (
                FieldSpec("sig_algo", 4, 2, kind="enum", legal=((0x0804, 0x0806),),
                          enum=(("rsa_pss_rsae_sha256", 0x0804), ("ecdsa_secp256r1_sha256", 0x0403),
                                ("dsa_sha256", 0x0402), ("anon_sha256", 0x0400), ("unassigned_03ff", 0x03ff))),
            )
            return MessageSpec(alpha, base, fields)
        return MessageSpec(alpha, b"\x00", ())

    def baseline(self, q: str, alpha: str) -> bytes:
        return self.message_model(alpha).base

    def probe(self, q: str, mutation: Mutation) -> ProbeObservation:
        self._replay(q)
        obs = self._step(mutation.op.split(":")[0] if ":" in mutation.op else "cv_unmatched_rsapss",
                         raw_plaintext_override=mutation.plaintext)
        return ProbeObservation(
            out=f"{obs['out']}" if obs["err"] in (0, 2) else f"err_{obs['err']}",
            err=obs["err"], sigma=obs["var"], raw_var=obs["var"],
            sent=obs["sent"], restore_mode="replay", run_id=self.runs,
        )

    def register_representative(self, symbol) -> None:
        self.reps[symbol.name] = symbol

    def learning_sul(self, names):
        parent = self
        class _Sul:
            def __init__(self):
                self.runs = 0
                self.initial_sigma = lambda: "000000000000"
            def run_sequence(self, seq):
                parent.sess.reset()
                parent.harness.new_session()
                out = []
                for s in seq:
                    self.runs += 1
                    o = parent._step(s)
                    lbl = o["out"] if o["err"] in (0, 2) else f"err_{o['err']}"
                    out.append({"out": lbl, "var": o["var"]})
                return out
        return _Sul()


def run_variant(tag: str, binary: str, cert_dir: str, out_dir: str, nusmv_bin: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    target = Wolf511Target(binary, cert_dir)
    try:
        t0 = time.perf_counter()
        builder = AlphabetBuilder(
            target, max_symbols=8, partition_max_probes=32, seed="cve202225638",
            n_random=2, n_multi=1, solve_all_fields=False,
            compliance_fields=(("cv_unmatched_rsapss", "sig_algo"),),
            enable_pairwise=True, pair_budget=8,
        )
        ares = builder.run()
        t_alpha = time.perf_counter() - t0
        names = list(ares.sigma0) + [s.name for s in ares.symbols]

        t1 = time.perf_counter()
        sul = target.learning_sul(names)
        pipe = PaperLStar(sul, names, max_runs=50000, max_rounds=16, conformance_depth=2, conformance_max_words=200)
        learned = pipe.learn()
        t_learn = time.perf_counter() - t1

        hyp = learned.get("hypothesis") or {}
        with open(os.path.join(out_dir, "alphabet.json"), "w", encoding="utf-8") as fh:
            json.dump(ares.to_dict(), fh, indent=2)
        with open(os.path.join(out_dir, "machine.json"), "w", encoding="utf-8") as fh:
            json.dump(hyp, fh, indent=2)

        # Export Mealy -> Kripke NuSMV model with CVE-2022-25638 property
        prop = LTLProperty(
            prop_id="phi_cve_2022_25638",
            description="havePeerVerify=1 requires prior valid RSA-PSS CertificateVerify (RFC 8446 Sec 4.4.3)",
            rfc_clause="RFC 8446 Sec 4.4.3",
            past_formula="G (val_havePeerVerify_1 -> O (ap_in_cv_valid_rsapss & out_ok))",
            future_formula="(G (!val_havePeerVerify_1)) | ((!val_havePeerVerify_1) U (ap_in_cv_valid_rsapss & out_ok))",
            monitor_formula=None,
        )
        var_specs = [
            ("acceptState", 1), ("handShakeState", 1), ("serverState", 1),
            ("handShakeDone", 1), ("encryptionOn", 1), ("havePeerVerify", 1),
        ]
        smv_res = export_mealy_to_smv(
            hyp, name=f"wolfssl_511_{tag}", protocol="tls13",
            var_specs=var_specs, custom_properties=[prop], include_standard_properties=False,
        )
        smv_path = os.path.join(out_dir, f"wolfssl_511_{tag}.smv")
        with open(smv_path, "w", encoding="utf-8") as fh:
            fh.write(smv_res.smv_text)

        nusmv_out = None
        if nusmv_bin and os.path.isfile(nusmv_bin):
            nr = run_nusmv(smv_path, nusmv_bin=nusmv_bin)
            with open(smv_path + ".nusmv.log", "w", encoding="utf-8") as fh:
                fh.write(nr.raw_stdout + ("\n--- STDERR ---\n" + nr.raw_stderr if nr.raw_stderr else ""))
            nusmv_out = nr.to_dict()

        # Concrete replay of mismatched sig_algo=0x0402 (DSA) / discovered symbol -> Finished
        replay_sym = ares.symbols[0].name if ares.symbols else "cv_unmatched_rsapss"
        replay_seq = ("clienthello_13", "client_cert_rsa", replay_sym, "finished_13")
        replay_obs = sul.run_sequence(replay_seq)

        summary = {
            "variant": tag,
            "alphabet_probes": ares.probes,
            "alphabet_seconds": round(t_alpha, 3),
            "isolation_stats": ares.isolation_stats,
            "discovered_symbols": [s.to_dict() for s in ares.symbols],
            "learn_status": learned.get("status"),
            "learn_seconds": round(t_learn, 3),
            "states": len(hyp.get("states", [])),
            "transitions": len(hyp.get("edges", [])),
            "membership_queries": hyp.get("cells"),
            "sul_runs": sul.runs,
            "nusmv": nusmv_out,
            "concrete_replay": [{"symbol": s, **o} for s, o in zip(replay_seq, replay_obs)],
        }
        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return summary
    finally:
        target.harness.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="/tmp/wolfssl_511_repro")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--nusmv-bin", default="")
    args = ap.parse_args()
    cert_dir = os.path.join(args.work, "fresh_certs")
    for tag in ("vuln_511", "patched_511"):
        bin_p = os.path.join(args.work, f"harness_wolfssl_{tag}")
        res = run_variant(tag, bin_p, cert_dir, os.path.join(args.out, tag), args.nusmv_bin)
        print(f"=== {tag} ===")
        print(f"  probes={res['alphabet_probes']} ({res['alphabet_seconds']}s), discovered={len(res['discovered_symbols'])}")
        print(f"  learn={res['learn_status']} S={res['states']} E={res['transitions']} MQ={res['membership_queries']} ({res['learn_seconds']}s)")
        if res["nusmv"]:
            print("  NuSMV:", {s["name"]: s["verdict"] for s in res["nusmv"]["specs"]},
                  "reach=", res["nusmv"]["reachable_states"], "eq=", res["nusmv"]["past_future_equivalent"])
        print("  Replay:", res["concrete_replay"][-2:])
