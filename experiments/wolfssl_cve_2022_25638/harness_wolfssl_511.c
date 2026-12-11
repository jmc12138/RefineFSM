/* Persistent in-memory TLS 1.3 mTLS harness for wolfSSL 5.1.1 (CVE-2022-25638 study).
 *
 * Exposes internal wolfSSL state variables (acceptState, handShakeState, serverState,
 * handShakeDone, encryptionOn, havePeerVerify) over a line-oriented stdin/stdout protocol:
 *   NEW            -> fresh wolfSSL server session with mTLS (VERIFY_PEER | FAIL_IF_NO_PEER_CERT)
 *   RUN <hex>      -> feed raw TLS record(s), step wolfSSL_accept, report OUT/ERR/VAR/SENT
 *   QUIT           -> exit cleanly
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include <wolfssl/options.h>
#include <wolfssl/ssl.h>
#include <wolfssl/wolfcrypt/settings.h>
#include <wolfssl/internal.h>

#define MAX_BUF 65536

typedef struct {
    unsigned char in_buf[MAX_BUF];
    int in_len;
    int in_pos;
    unsigned char out_buf[MAX_BUF];
    int out_len;
} MemBio;

static int cb_recv(WOLFSSL *ssl, char *buf, int sz, void *ctx) {
    (void)ssl;
    MemBio *bio = (MemBio *)ctx;
    int avail = bio->in_len - bio->in_pos;
    if (avail <= 0) return WOLFSSL_CBIO_ERR_WANT_READ;
    int n = (sz < avail) ? sz : avail;
    memcpy(buf, bio->in_buf + bio->in_pos, (size_t)n);
    bio->in_pos += n;
    return n;
}

static int cb_send(WOLFSSL *ssl, char *buf, int sz, void *ctx) {
    (void)ssl;
    MemBio *bio = (MemBio *)ctx;
    int space = MAX_BUF - bio->out_len;
    int n = (sz < space) ? sz : space;
    if (n > 0) {
        memcpy(bio->out_buf + bio->out_len, buf, (size_t)n);
        bio->out_len += n;
    }
    return sz;
}

static int hex_decode(const char *hex, unsigned char *out, int max_out) {
    int n = 0;
    while (hex[0] && hex[1] && n < max_out) {
        unsigned int v = 0;
        if (sscanf(hex, "%2x", &v) != 1) break;
        out[n++] = (unsigned char)v;
        hex += 2;
    }
    return n;
}

static void print_hex(const unsigned char *buf, int len) {
    if (len <= 0) { putchar('-'); return; }
    for (int i = 0; i < len; i++) printf("%02x", buf[i]);
}

static void emit_var(WOLFSSL *ssl) {
    unsigned char v[6];
    v[0] = (unsigned char)ssl->options.acceptState;
    v[1] = (unsigned char)ssl->options.handShakeState;
    v[2] = (unsigned char)ssl->options.serverState;
    v[3] = (unsigned char)ssl->options.handShakeDone;
    v[4] = (unsigned char)ssl->options.tls1_1;
    v[4] = (unsigned char)ssl->options.processReply;
    /* Match RefineFSM V_state projection:
     * acceptState(1), handShakeState(1), serverState(1),
     * handShakeDone(1), encryptionOn(1), havePeerVerify(1) */
    v[4] = (unsigned char)ssl->keys.encryptionOn;
    v[5] = (unsigned char)ssl->options.havePeerVerify;
    print_hex(v, 6);
}

int main(int argc, char **argv) {
    if (argc < 5 || strcmp(argv[1], "persistent") != 0) {
        fprintf(stderr, "usage: %s persistent SERVER_CERT SERVER_KEY CA_CERT\n", argv[0]);
        return 2;
    }
    const char *srv_cert = argv[2];
    const char *srv_key  = argv[3];
    const char *ca_cert  = argv[4];

    wolfSSL_Init();
    WOLFSSL_CTX *ctx = wolfSSL_CTX_new(wolfTLSv1_3_server_method());
    if (!ctx) { fprintf(stderr, "CTX_new failed\n"); return 1; }
    if (wolfSSL_CTX_use_certificate_file(ctx, srv_cert, WOLFSSL_FILETYPE_PEM) != WOLFSSL_SUCCESS) {
        fprintf(stderr, "use_certificate_file failed\n"); return 1;
    }
    if (wolfSSL_CTX_use_PrivateKey_file(ctx, srv_key, WOLFSSL_FILETYPE_PEM) != WOLFSSL_SUCCESS) {
        fprintf(stderr, "use_PrivateKey_file failed\n"); return 1;
    }
    if (wolfSSL_CTX_load_verify_locations(ctx, ca_cert, NULL) != WOLFSSL_SUCCESS) {
        fprintf(stderr, "load_verify_locations failed\n"); return 1;
    }
    wolfSSL_CTX_set_verify(ctx, WOLFSSL_VERIFY_PEER | WOLFSSL_VERIFY_FAIL_IF_NO_PEER_CERT, NULL);
    wolfSSL_SetIORecv(ctx, cb_recv);
    wolfSSL_SetIOSend(ctx, cb_send);

    printf("LAYOUT acceptState:0:1 handShakeState:1:1 serverState:2:1 handShakeDone:3:1 encryptionOn:4:1 havePeerVerify:5:1\n");
    fflush(stdout);

    WOLFSSL *ssl = NULL;
    MemBio bio;
    memset(&bio, 0, sizeof(bio));

    static char line[MAX_BUF * 2 + 64];
    while (fgets(line, sizeof(line), stdin)) {
        size_t l = strlen(line);
        while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
        if (strcmp(line, "QUIT") == 0) break;
        if (strcmp(line, "NEW") == 0) {
            if (ssl) wolfSSL_free(ssl);
            ssl = wolfSSL_new(ctx);
            memset(&bio, 0, sizeof(bio));
            wolfSSL_SetIOReadCtx(ssl, &bio);
            wolfSSL_SetIOWriteCtx(ssl, &bio);
            printf("OK VAR ");
            emit_var(ssl);
            printf("\n");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "RUN ", 4) == 0 && ssl) {
            bio.in_pos = 0;
            bio.in_len = hex_decode(line + 4, bio.in_buf, MAX_BUF);
            bio.out_len = 0;
            int ret = wolfSSL_accept(ssl);
            int err = (ret == WOLFSSL_SUCCESS) ? 0 : wolfSSL_get_error(ssl, ret);
            const char *out_name = (ret == WOLFSSL_SUCCESS) ? "ok"
                                 : (err == WOLFSSL_ERROR_WANT_READ) ? "want_read"
                                 : "error";
            printf("RES out=%s ret=%d err=%d var=", out_name, ret, err);
            emit_var(ssl);
            printf(" sent=");
            print_hex(bio.out_buf, bio.out_len);
            printf("\n");
            fflush(stdout);
            continue;
        }
        printf("ERR unknown_cmd\n");
        fflush(stdout);
    }
    if (ssl) wolfSSL_free(ssl);
    wolfSSL_CTX_free(ctx);
    wolfSSL_Cleanup();
    return 0;
}
