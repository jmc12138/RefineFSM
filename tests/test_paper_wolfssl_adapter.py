"""Offline tests for the wolfSSL paper adapters (no harness launch)."""

import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))
sys.path.insert(0, os.path.join(_ROOT, "scripts", "paper_targets"))

try:
    import wolfssl
    import wolfssl13
    HAVE_ADAPTERS = True
except Exception as exc:  # pragma: no cover - target deps missing
    HAVE_ADAPTERS = False
    IMPORT_ERROR = exc


@unittest.skipUnless(HAVE_ADAPTERS, "wolfSSL adapter imports unavailable")
class TestTls12Model(unittest.TestCase):
    def test_project_var(self):
        # 13-byte VAR: accept=0b, hs=08, server=00, done=00, msgs=0002,
        # enc=00, aes=00, cipher=00, error=0000, pend=00,00.
        raw = bytes([0x0B, 0x08, 0x00, 0x00, 0x00, 0x02, 0x00,
                     0x00, 0x00, 0x00, 0x00, 0x00, 0x00]).hex()
        self.assertEqual(wolfssl.project_var(raw), "0b080000000200")
        self.assertEqual(wolfssl.project_var(None), "")

    def test_record_fields(self):
        from learn_wolfssl_hs_full import SYMBOLS
        from refinefsm.paper.messages import MessageSpec
        wire = SYMBOLS["clienthello"]
        fields = wolfssl._tls_fields(wire)
        names = [f.name for f in fields]
        for n in ("record_type", "record_version", "record_len",
                  "handshake_type", "handshake_len", "client_version"):
            self.assertIn(n, names)
        model = MessageSpec("clienthello", wire, tuple(fields))
        out = model.with_override("record_type", 0xFF)
        self.assertEqual(len(out), len(wire))
        self.assertEqual(out[0], 0xFF)
        # record length is rebuilt from the record header start.
        self.assertEqual(int.from_bytes(out[3:5], "big"), len(out) - 5)

    def test_encrypted_header_only(self):
        wire = bytes([23, 3, 3, 0, 16]) + bytes(16)
        names = [f.name for f in wolfssl._tls_fields(wire)]
        self.assertEqual(names,
                         ["record_type", "record_version", "record_len"])

    def test_target_message_model(self):
        target = wolfssl.WolfsslTls12Target()
        model = target.message_model("clienthello")
        self.assertEqual(model.alpha, "clienthello")
        self.assertTrue(model.fields)
        self.assertEqual(target.state_variables()[0], "acceptState")


@unittest.skipUnless(HAVE_ADAPTERS, "wolfSSL adapter imports unavailable")
class TestTls13Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wolfssl13.a13.install()
        from learn_wolfssl_hs_full import SYMBOLS
        cls.symbols = SYMBOLS

    def test_clienthello_fields(self):
        wire = self.symbols["clienthello_13"]
        names = [f.name for f in wolfssl13._tls13_fields(wire)]
        self.assertIn("record_type", names)
        self.assertIn("handshake_type", names)
        self.assertIn("handshake_len", names)

    def test_certificate_verify_sig_scheme(self):
        wire = self.symbols["certificate_verify_13"]
        names = [f.name for f in wolfssl13._tls13_fields(wire)]
        self.assertIn("sig_scheme", names)
        self.assertIn("sig_len", names)

    def test_layout_projection(self):
        class FakeSul:
            layout = {"regions": {
                "acceptState": (0, 1), "handShakeState": (1, 1),
                "serverState": (2, 1), "handShakeDone": (3, 1),
                "msgsReceived": (4, 4), "encryptionOn": (8, 1),
            }}
        var = bytes([0x0D, 0x00, 0x0A, 0x00, 0, 0, 0, 2, 1, 0]).hex()
        self.assertEqual(wolfssl13.project_layout_var(FakeSul(), var),
                         "0d000a0001")

    def test_target_message_model(self):
        target = wolfssl13.WolfsslTls13Target()
        model = target.message_model("clienthello_13")
        self.assertEqual(model.alpha, "clienthello_13")
        self.assertTrue(model.fields)


if __name__ == "__main__":
    unittest.main()
