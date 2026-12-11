"""Toy SSH transport server - second demo target for RefineFSM.

Compact single-function packet handler in the same shape as the toy TLS
target: carrier dispatch on the packet type byte, persistent state on the
server object, response-emitter methods at the protocol boundary.

Seeded issues (spec says / implementation does):

- S1: RFC 4254 section 5.2 - channel data must not be delivered before the
  client is authenticated; ``handle_packet`` delivers it unconditionally.
- S2: RFC 4253 section 11 - everything received after a disconnect MUST be
  ignored; ``handle_packet`` still answers KexInit with a kex reply.
- S3: RFC 4253 section 6.1 - the maximum packet length is 32768 bytes; the
  implementation enforces only its own 65535 field cap, so over-limit
  packets are processed instead of rejected.
"""

SSH_MSG_DISCONNECT = 1
SSH_MSG_KEXINIT = 20
SSH_MSG_NEWKEYS = 21
SSH_MSG_USERAUTH = 50
SSH_MSG_CHANNEL_OPEN = 90
SSH_MSG_CHANNEL_DATA = 94

MIN_PACKET_LEN = 4
IMPL_MAX_PACKET_LEN = 65535   # what the implementation enforces (2-byte field)
RFC_MAX_PACKET_LEN = 32768    # what RFC 4253 section 6.1 requires (unused: S3)

ERR_SHORT = "ERR_SHORT"
ERR_BAD_TYPE = "ERR_BAD_TYPE"
ERR_TOO_LONG = "ERR_TOO_LONG"


def parse_packet_header(buf):
    if len(buf) < MIN_PACKET_LEN:
        return ERR_SHORT
    ptype = buf[0]
    length = int.from_bytes(buf[1:3], "big")
    if ptype not in (SSH_MSG_DISCONNECT, SSH_MSG_KEXINIT, SSH_MSG_NEWKEYS,
                     SSH_MSG_USERAUTH, SSH_MSG_CHANNEL_OPEN, SSH_MSG_CHANNEL_DATA):
        return ERR_BAD_TYPE
    if length > IMPL_MAX_PACKET_LEN:
        return ERR_TOO_LONG
    return None


class ToySSHServer:
    """Minimal single-connection server."""

    def __init__(self):
        self.phase = "START"
        self.authenticated = False
        self.disconnected = False
        self.kex_attempts = 0

    def handle_packet(self, buf):
        err = parse_packet_header(buf)
        if err is not None:
            return self.reject(err)
        ptype = buf[0]
        length = int.from_bytes(buf[1:3], "big")
        if self.disconnected:
            if ptype == SSH_MSG_KEXINIT:
                return self.handle_late_kex()          # S2: must be ignored
            return self.ignore("after_disconnect")
        if ptype == SSH_MSG_DISCONNECT:
            self.disconnected = True
            self.phase = "DISCONNECTED"
            return self.close_connection()
        if ptype == SSH_MSG_KEXINIT:
            self.phase = "KEX"
            return self.send_kex_reply()
        if ptype == SSH_MSG_NEWKEYS:
            self.phase = "KEX"
            return self.ack_newkeys()
        if ptype == SSH_MSG_USERAUTH:
            self.authenticated = True
            self.phase = "AUTHED"
            return self.auth_ok()
        if ptype == SSH_MSG_CHANNEL_OPEN:
            if not self.authenticated:
                return self.reject("not authenticated")
            return self.channel_opened()
        if ptype == SSH_MSG_CHANNEL_DATA:
            return self.handle_channel_data(length)    # S1: no auth check
        return self.reject(ERR_BAD_TYPE)

    def handle_late_kex(self):
        self.kex_attempts += 1
        return self.send_kex_reply()

    def handle_channel_data(self, length):
        return self.deliver_data(length)

    # -- response emitters (protocol boundary; see target-ssh.yaml outputs) --

    def reject(self, err):
        return {"out": "rejected", "err": err}

    def ignore(self, why):
        return {"out": "ignored", "why": why}

    def send_kex_reply(self):
        return {"out": "kex_reply_sent"}

    def ack_newkeys(self):
        return {"out": "newkeys_acked"}

    def auth_ok(self):
        return {"out": "auth_ok"}

    def channel_opened(self):
        return {"out": "channel_opened"}

    def deliver_data(self, length):
        return {"out": "data_delivered", "length": length}

    def close_connection(self):
        return {"out": "connection_closed"}


def not_indexed_fn():
    return None
