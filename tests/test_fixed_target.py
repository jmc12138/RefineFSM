"""Symmetry test: the same pipeline run against a FIXED implementation must
find no defects, apply no refinements (model stays v0) and audit the probes
as compliant. This shows the machinery punishes bugs, not code shape."""

import os
import shutil
import sys
import tempfile
import unittest

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))

from refinefsm.pipeline import Pipeline  # noqa: E402

FIXED_TOYTLS = '''"""Fixed variant of the demo target (see targets/demo_toytls/toytls.py)."""

CT_CLIENT_HELLO = 1
CT_FINISHED = 2
CT_APPDATA = 8
CT_KEYUPDATE = 16
CT_CLOSE = 32

ERR_TOO_SHORT = 1
ERR_TOO_LONG = 2
ERR_BAD_TYPE = 3
ERR_BAD_STATE = 4

MIN_HEADER = 4
MAX_RECORD_LEN = 16640        # fixed: RFC 8446 section 5.2 limit

PHASE_START = "START"
PHASE_HANDSHAKE = "HANDSHAKE"
PHASE_CONNECTED = "CONNECTED"
PHASE_CLOSED = "CLOSED"


def parse_record_header(buf):
    if len(buf) < MIN_HEADER:
        return ERR_TOO_SHORT
    ctype = buf[0]
    length = int.from_bytes(buf[1:3], "big")
    if ctype not in (CT_CLIENT_HELLO, CT_FINISHED, CT_APPDATA, CT_KEYUPDATE, CT_CLOSE):
        return ERR_BAD_TYPE
    if length > MAX_RECORD_LEN:
        return ERR_TOO_LONG
    return None


class ToyTLSServer:
    def __init__(self):
        self.phase = PHASE_START
        self.authenticated = False
        self.closed = False
        self.epoch = 0

    def handle_record(self, buf):
        err = parse_record_header(buf)
        if err is not None:
            return self.reject(err)
        ctype = buf[0]
        length = int.from_bytes(buf[1:3], "big")
        if self.closed:
            if ctype in (CT_APPDATA, CT_CLIENT_HELLO, CT_FINISHED, CT_KEYUPDATE):
                return self.ignore("post_close_data")
            if ctype == CT_CLOSE:
                return self.ignore("duplicate_close")
            return self.reject(ERR_BAD_TYPE)
        if ctype == CT_CLOSE:
            self.closed = True
            self.phase = PHASE_CLOSED
            return self.send_close_notify()
        if ctype == CT_CLIENT_HELLO:
            self.phase = PHASE_HANDSHAKE
            return self.send_hello()
        if ctype == CT_FINISHED:
            if self.phase == PHASE_HANDSHAKE:
                self.authenticated = True
                self.phase = PHASE_CONNECTED
                return self.send_handshake_done()
            return self.reject(ERR_BAD_STATE)
        if ctype == CT_APPDATA:
            if not self.authenticated:
                return self.reject(ERR_BAD_STATE)
            return self.handle_app_data(length)
        if ctype == CT_KEYUPDATE:
            return self.handle_key_update()
        return self.reject(ERR_BAD_TYPE)

    def handle_app_data(self, length):
        return self.process_app_data(length)

    def handle_key_update(self):
        self.epoch += 1
        return self.ack_key_update()

    def reject(self, code):
        return {"out": "rejected", "error_code": code}

    def ignore(self, why):
        return {"out": "ignored", "reason": why}

    def send_close_notify(self):
        return {"out": "close_notify_sent"}

    def send_hello(self):
        return {"out": "handshake_response_sent"}

    def send_handshake_done(self):
        return {"out": "handshake_complete"}

    def process_app_data(self, length):
        return {"out": "data_processed", "length": length}

    def ack_key_update(self):
        return {"out": "key_updated", "epoch": self.epoch}
'''


class TestFixedImplementation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="refinefsm-fixed-")
        # keep the module name `toytls` - the replay driver imports it
        tgt = os.path.join(cls.tmp, "toytls.py")
        with open(tgt, "w", encoding="utf-8") as fh:
            fh.write(FIXED_TOYTLS)
        shutil.copy(os.path.join(PROJECT, "targets", "demo_toytls", "driver.py"),
                    os.path.join(cls.tmp, "driver.py"))
        shutil.copy(os.path.join(PROJECT, "configs", "rfc_excerpts.yaml"),
                    os.path.join(cls.tmp, "rfc_excerpts.yaml"))
        target_yaml = os.path.join(cls.tmp, "target.yaml")
        with open(os.path.join(PROJECT, "configs", "target.yaml"), encoding="utf-8") as fh:
            raw = fh.read()
        raw = raw.replace("../targets/demo_toytls/toytls.py", "toytls.py")
        raw = raw.replace("../targets/demo_toytls/driver.py", "driver.py")
        raw = raw.replace('commit: "seed-issues-01"', 'commit: "fixed-01"')
        with open(target_yaml, "w", encoding="utf-8") as fh:
            fh.write(raw)
        cls.result = Pipeline(
            target_yaml,
            os.path.join(PROJECT, "configs", "properties.yaml"),
            cls.tmp, run_id="fixed_run",
        ).run()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_no_defects(self):
        self.assertEqual(self.result.defects, [],
                         f"fixed implementation must show no defects: {self.result.defects}")

    def test_no_refinement_needed(self):
        self.assertEqual(self.result.final_model.version, 0,
                         "no refinement may be applied to a correct implementation")

    def test_probes_audited_compliant(self):
        self.assertGreaterEqual(len(self.result.audit_findings), 3)
        for f in self.result.audit_findings:
            self.assertEqual(f.compliance_judgment, "compliant",
                             f"fixed impl probe must be compliant: {f.to_dict()}")

    def test_triage_still_local_return(self):
        triage = self.result.stats["triage"]
        self.assertGreaterEqual(triage.get("local-return", 0), 3)
        self.assertEqual(triage.get("persistent-data", 0), 0)


if __name__ == "__main__":
    unittest.main()
