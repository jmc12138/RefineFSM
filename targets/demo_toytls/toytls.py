"""ToyTLS - a miniature TLS-1.3-flavored message handler used as the demo
analysis target for RefineFSM.

Wire format (miniature): 1 byte content type, 2 bytes big-endian length,
then payload. Payload bytes are not interpreted; only the state machine and
the observable responses matter.

Seeded issues (ground truth for the demo / tests):

- P1  ApplicationData is processed before the handshake completes
      (RFC 8446 section 4.1: this must not happen) - missing persistent
      predicate check -> must surface as a persistent-data difference and a
      model refinement (guard on `authenticated`).
- P2  KeyUpdate is processed after the session is closed
      (RFC 8446 section 6.1: data after closure MUST be ignored) -> also a
      persistent-data difference (guard on `closed`).
- P3  The record length limit does not match the RFC (65535 instead of
      2^14 + 255 = 16640) -> over-limit records up to 65535 are accepted and
      processed; this lives in one local processing region whose caller
      treats every error identically, so short/bad-type cases are local
      return-value differences (audit), while the over-limit acceptance has
      a future observable effect and escalates.
"""

# content types
CT_CLIENT_HELLO = 1
CT_FINISHED = 2
CT_APPDATA = 8
CT_KEYUPDATE = 16
CT_CLOSE = 32

# error codes returned by the header parser (local processing region)
ERR_TOO_SHORT = 1
ERR_TOO_LONG = 2
ERR_BAD_TYPE = 3
ERR_BAD_STATE = 4

MIN_HEADER = 4               # type + 2-byte length + at least 1 payload byte
MAX_RECORD_LEN = 65535       # P3: RFC 8446 section 5.2 allows 2^14 + 255 = 16640

# protocol phases (value of the persistent `phase` variable)
PHASE_START = "START"
PHASE_HANDSHAKE = "HANDSHAKE"
PHASE_CONNECTED = "CONNECTED"
PHASE_CLOSED = "CLOSED"


def parse_record_header(buf):
    """Local processing region: every failure is a bare error code and the
    caller treats all codes identically (doc 6.5 local difference)."""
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
    """Minimal single-connection server."""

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
            if ctype == CT_KEYUPDATE:
                return self.handle_key_update()          # P2: must be ignored
            if ctype in (CT_APPDATA, CT_CLIENT_HELLO, CT_FINISHED):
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
            return self.handle_app_data(length)          # P1: no auth check
        if ctype == CT_KEYUPDATE:
            return self.handle_key_update()
        return self.reject(ERR_BAD_TYPE)

    def handle_app_data(self, length):
        return self.process_app_data(length)

    def handle_key_update(self):
        self.epoch += 1
        return self.ack_key_update()

    # -- response emitters (protocol-boundary observable events) --------------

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
