#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

: "${ANDROID_NDK_HOME:=${ANDROID_NDK_ROOT:-}}"
if [[ -z "$ANDROID_NDK_HOME" ]]; then
  echo "ANDROID_NDK_HOME or ANDROID_NDK_ROOT must point to the Android NDK." >&2
  exit 1
fi

HOST_TAG="linux-x86_64"
TOOLCHAIN="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/$HOST_TAG"
CC="$TOOLCHAIN/bin/aarch64-linux-android24-clang"
READELF="$TOOLCHAIN/bin/llvm-readelf"

if [[ ! -x "$CC" ]]; then
  echo "Android API 24 AArch64 compiler not found: $CC" >&2
  exit 1
fi

EXPECTED_NET_SHA256="d0414f4c25d7a3d84f7032c25bd9ce659f08d5c670c662f8fd198f14d61ab45c"
EXPECTED_NET_SIZE=1579072
if [[ ! -f net.bin ]]; then
  echo "Required NNUE file is missing: $ROOT/net.bin" >&2
  exit 1
fi
ACTUAL_NET_SIZE="$(wc -c < net.bin | tr -d ' ')"
if [[ "$ACTUAL_NET_SIZE" != "$EXPECTED_NET_SIZE" ]]; then
  echo "Unexpected net.bin size: $ACTUAL_NET_SIZE (expected $EXPECTED_NET_SIZE)" >&2
  exit 1
fi
printf '%s  %s\n' "$EXPECTED_NET_SHA256" net.bin | sha256sum --check --status || {
  echo "net.bin SHA-256 does not match the Pristine source network." >&2
  exit 1
}

OUT="pristine-android-arm64-neon"
"$CC" \
  -std=c17 \
  -Wall -Wextra -Wshadow -Wformat=2 \
  -pthread \
  -DNET_FILE='"net.bin"' \
  -O3 \
  -march=armv8-a+simd \
  -mtune=generic \
  -fPIE \
  -fno-strict-aliasing \
  -fvisibility=hidden \
  pristine.c \
  -o "$OUT" \
  -pie \
  -Wl,-z,relro,-z,now,-z,max-page-size=16384 \
  -pthread -lm

if [[ -x "$READELF" ]]; then
  "$READELF" -h "$OUT" | grep -q 'AArch64' || {
    echo "Built file is not an AArch64 ELF executable." >&2
    exit 1
  }
fi

mkdir -p dist
cp "$OUT" "dist/$OUT"
file "dist/$OUT"
sha256sum "dist/$OUT"
echo "Android ARM64 NEON build completed. NNUE is embedded in the executable."
