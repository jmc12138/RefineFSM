"""Unit tests for refinefsm.paper.smv_export (Mealy-to-Kripke NuSMV export)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from refinefsm.paper.smv_export import (  # noqa: E402
    LTLProperty,
    decode_var_hex,
    export_mealy_to_smv,
    parse_mealy_output,
    sanitize_smv_id,
)


def _toy_tls13_bypass_machine():
    """Minimal Mealy machine with an unsolicited peerAuth=1 bypass."""
    return {
        "initial_state": "q0",
        "initial_sigma": "0000",
        "states": ["q0", "q1", "q2", "q_err"],
        "edges": [
            {
                "from": "q0", "class": "clienthello_13", "to": "q1",
                "output": "[[('out', 'ssl_want_read+sent_160303'), ('var', '0100')]]",
            },
            {
                "from": "q0", "class": "certificate_13", "to": "q_err",
                "output": "[[('out', 'out_of_order+alert:unexpected_message'), ('var', '0000')]]",
            },
            {
                "from": "q1", "class": "certificate_13", "to": "q2",
                "output": "[[('out', 'ok'), ('var', '0101')]]",
            },
            {
                "from": "q1", "class": "clienthello_13", "to": "q_err",
                "output": "[[('out', 'alert:unexpected_message'), ('var', '0100')]]",
            },
            {
                "from": "q2", "class": "clienthello_13", "to": "q2",
                "output": "[[('out', 'ok'), ('var', '0101')]]",
            },
            {
                "from": "q2", "class": "certificate_13", "to": "q2",
                "output": "[[('out', 'ok'), ('var', '0101')]]",
            },
            {
                "from": "q_err", "class": "clienthello_13", "to": "q_err",
                "output": "[[('out', 'closed'), ('var', '0000')]]",
            },
            {
                "from": "q_err", "class": "certificate_13", "to": "q_err",
                "output": "[[('out', 'closed'), ('var', '0000')]]",
            },
        ],
    }


class TestPaperSmvExport(unittest.TestCase):
    def test_sanitize_avoids_keywords_and_digits(self):
        self.assertNotEqual(sanitize_smv_id("next", ""), "next")
        self.assertNotEqual(sanitize_smv_id("O", ""), "O")
        self.assertTrue(sanitize_smv_id("123-abc", "Q_").startswith("Q_"))

    def test_parse_mealy_output_formats(self):
        out, vh, vd = parse_mealy_output(
            "[[('out', 'ssl_want_read'), ('var', '0d000a0001')]]")
        self.assertEqual(out, "ssl_want_read")
        self.assertEqual(vh, "0d000a0001")
        self.assertEqual(vd, {})

        decoded = decode_var_hex(vh, [("a", 1), ("b", 1), ("c", 1), ("d", 1), ("e", 1)])
        self.assertEqual(decoded, {"a": 13, "b": 0, "c": 10, "d": 0, "e": 1})

    def test_export_contains_kripke_state_aps_and_dual_ltl(self):
        res = export_mealy_to_smv(
            _toy_tls13_bypass_machine(),
            name="toy_tls13_bypass",
            protocol="tls13",
            var_specs=[("handShakeState", 1), ("peerAuthGood", 1)],
        )
        self.assertEqual(res.n_mealy_states, 4)
        self.assertEqual(res.n_mealy_edges, 8)
        self.assertEqual(res.n_alphabet, 2)
        text = res.smv_text
        self.assertIn("MODULE main", text)
        self.assertIn("fsm_state :", text)
        self.assertIn("in_sym :", text)
        self.assertIn("out_sym :", text)
        self.assertIn("v_peerAuthGood : {0, 1};", text)
        self.assertIn("val_peerAuthGood_1 := (v_peerAuthGood = 1);", text)
        # Dual past-time + pure-future + monitor encodings for phi_1
        self.assertIn("LTLSPEC NAME phi_1_past := G (val_peerAuth_1 -> O out_CertReq);", text)
        self.assertIn("LTLSPEC NAME phi_1_future := (G (!val_peerAuth_1)) | ((!val_peerAuth_1) U out_CertReq);", text)
        self.assertIn("LTLSPEC NAME phi_1_monitor := G (val_peerAuth_1 -> hist_cert_req);", text)

    def test_export_ssh_phi4_properties(self):
        machine = {
            "states": ["q0", "q1"],
            "edges": [
                {"from": "q0", "class": "KexInit", "to": "q1", "output": "ok"},
                {"from": "q1", "class": "NewKeys", "to": "q1", "output": "ok"},
            ],
        }
        res = export_mealy_to_smv(machine, name="toy_ssh", protocol="ssh")
        self.assertIn("LTLSPEC NAME phi_4_past", res.smv_text)
        self.assertIn("LTLSPEC NAME phi_4_future", res.smv_text)
        self.assertIn("LTLSPEC NAME phi_4_obl_future", res.smv_text)


if __name__ == "__main__":
    unittest.main()
