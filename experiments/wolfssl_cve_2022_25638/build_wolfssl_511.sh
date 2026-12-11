#!/usr/bin/env bash
# Build unmodified wolfSSL 5.1.1 (CVE-2022-25638) and PR #4813 patched control build,
# plus generate ephemeral X.509 v3 RSA-2048 CA/server/client test certificates at runtime.
set -euo pipefail

WORK="${1:-/tmp/wolfssl_511_repro}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARBALL="${2:-}"
mkdir -p "$WORK"

if [ -z "$TARBALL" ] || [ ! -f "$TARBALL" ]; then
    TARBALL="$WORK/wolfssl-5.1.1-stable.tar.gz"
    if [ ! -f "$TARBALL" ]; then
        curl -fL -o "$TARBALL" https://github.com/wolfSSL/wolfssl/archive/refs/tags/v5.1.1-stable.tar.gz
    fi
fi

# Generate fresh X.509 v3 RSA-2048 certificates (never committed to git)
CDIR="$WORK/fresh_certs"
mkdir -p "$CDIR"
if [ ! -f "$CDIR/client-cert.pem" ]; then
    cat > "$CDIR/v3_ca.ext" <<'EOF'
basicConstraints=critical,CA:TRUE
keyUsage=critical,keyCertSign,cRLSign
EOF
    cat > "$CDIR/v3_leaf.ext" <<'EOF'
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature,keyEncipherment
EOF
    openssl req -x509 -newkey rsa:2048 -nodes -days 3650 -subj "/CN=RefineFSM-Test-CA" \
        -keyout "$CDIR/ca-key.pem" -out "$CDIR/ca-cert.pem" -addext "basicConstraints=critical,CA:TRUE" 2>/dev/null
    openssl req -newkey rsa:2048 -nodes -subj "/CN=localhost" \
        -keyout "$CDIR/server-key.pem" -out "$CDIR/server.csr" 2>/dev/null
    openssl x509 -req -in "$CDIR/server.csr" -CA "$CDIR/ca-cert.pem" -CAkey "$CDIR/ca-key.pem" \
        -CAcreateserial -days 3650 -extfile "$CDIR/v3_leaf.ext" -out "$CDIR/server-cert.pem" 2>/dev/null
    openssl req -newkey rsa:2048 -nodes -subj "/CN=client" \
        -keyout "$CDIR/client-key.pem" -out "$CDIR/client.csr" 2>/dev/null
    openssl x509 -req -in "$CDIR/client.csr" -CA "$CDIR/ca-cert.pem" -CAkey "$CDIR/ca-key.pem" \
        -CAcreateserial -days 3650 -extfile "$CDIR/v3_leaf.ext" -out "$CDIR/client-cert.pem" 2>/dev/null
fi

build_variant() {
    local tag="$1"
    local apply_patch="$2"
    local src="$WORK/src_$tag"
    local inst="$WORK/inst_$tag"
    rm -rf "$src" "$inst"
    mkdir -p "$src" "$inst"
    tar -xzf "$TARBALL" --strip-components=1 -C "$src"
    if [ "$apply_patch" = "yes" ]; then
        (cd "$src" && patch -p1 < "$HERE/pr4813.patch")
    fi
    local cc
    cc="$(command -v gcc || command -v clang)"
    (cd "$src" && ./autogen.sh >/dev/null 2>&1 && \
     CC="$cc" ./configure --prefix="$inst" --enable-tls13 --disable-shared --enable-static \
        CFLAGS="-O2" >/dev/null && \
     make -j"$(nproc)" >/dev/null && make install >/dev/null)
    "$cc" -O2 -I"$inst/include" -I"$src" "$HERE/harness_wolfssl_511.c" \
        "$inst/lib/libwolfssl.a" -lm -lpthread -o "$WORK/harness_wolfssl_$tag"
    echo "Built $WORK/harness_wolfssl_$tag"
}

build_variant "vuln_511" "no"
build_variant "patched_511" "yes"
