#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NDK_VERSION="${ANDROID_NDK_VERSION:-27.2.12479018}"
SDK_ROOT="${ANDROID_SDK_ROOT:-${ANDROID_HOME:-}}"
NDK_ROOT="${ANDROID_NDK_HOME:-}"
if [[ -z "$NDK_ROOT" ]]; then
    if [[ -z "$SDK_ROOT" ]]; then
        echo "ERROR: Set ANDROID_NDK_HOME or ANDROID_HOME/ANDROID_SDK_ROOT." >&2
        exit 1
    fi
    NDK_ROOT="$SDK_ROOT/ndk/$NDK_VERSION"
fi
HOST_TAG="${ANDROID_NDK_HOST_TAG:-linux-x86_64}"
TOOLCHAIN="$NDK_ROOT/toolchains/llvm/prebuilt/$HOST_TAG"
BIN="$TOOLCHAIN/bin"
CC="$BIN/clang"
CXX="$BIN/clang++"
ANDROID_TARGET_FLAGS="--target=aarch64-linux-android24"
OBJDUMP="$BIN/llvm-objdump"
READELF="$BIN/llvm-readelf"
export PATH="$BIN:$PATH"
if [[ ! -x "$BIN/clang" || ! -x "$BIN/clang++" ]]; then
    echo "ERROR: Android NDK toolchain not found at: $TOOLCHAIN" >&2
    exit 1
fi
if [[ ! -x "$OBJDUMP" || ! -x "$READELF" ]]; then
    echo "ERROR: NDK llvm-objdump/llvm-readelf tools are missing." >&2
    exit 1
fi
if [[ ! -f "$ROOT/default.bin" ]]; then
    echo "ERROR: NNUE network missing: $ROOT/default.bin" >&2
    echo "Place the supplied network directly inside the clever/ folder, beside Makefile and src/." >&2
    exit 1
fi
if ! command -v xxd >/dev/null 2>&1; then
    echo "ERROR: xxd is required to embed default.bin. Install the xxd package." >&2
    exit 1
fi

# This network format has a fixed layout in Clever Girl 2.1. Catch a wrong
# or truncated upload before compiling a very large generated header.
python3 - "$ROOT/default.bin" <<'PYNET'
import pathlib
import struct
import sys
network = pathlib.Path(sys.argv[1]).read_bytes()
expected_size = 25_309_732
expected_marker = 0x44454538
if len(network) != expected_size:
    raise SystemExit(
        f"ERROR: default.bin has {len(network)} bytes; Clever Girl 2.1 expects {expected_size}."
    )
marker, = struct.unpack_from("<I", network)
if marker != expected_marker:
    raise SystemExit(
        f"ERROR: default.bin marker is 0x{marker:08x}; expected 0x{expected_marker:08x}."
    )
print(f"Validated NNUE network: {len(network)} bytes, marker 0x{marker:08x}.")
PYNET

mkdir -p dist
rm -f dist/clever-girl2-arm64-neon dist/clever-girl2-arm64-dotprod

build_variant() {
    local name="$1"
    local arch="$2"
    local require_dotprod="$3"

    echo "==> Building $name ($arch)"
    echo "    C compiler:   $CC $ANDROID_TARGET_FLAGS"
    echo "    C++ compiler: $CXX $ANDROID_TARGET_FLAGS"

    # Verify the C++ compiler really targets Android AArch64 and exposes the
    # requested SIMD features before invoking Make.
    local macros
    macros="$(printf '\n' | "$CXX" $ANDROID_TARGET_FLAGS -dM -E -x c++ -march="$arch" -)"
    if ! grep -q '^#define __aarch64__ 1$' <<<"$macros"; then
        echo "ERROR: C++ compiler is not targeting AArch64." >&2
        exit 1
    fi
    if ! grep -q '^#define __ARM_NEON' <<<"$macros"; then
        echo "ERROR: ARM NEON is not enabled for $arch." >&2
        exit 1
    fi
    if [[ "$require_dotprod" == "yes" ]] && ! grep -q '^#define __ARM_FEATURE_DOTPROD 1$' <<<"$macros"; then
        echo "ERROR: DotProd compiler feature macro is missing for $arch." >&2
        exit 1
    fi

    make clean
    make -j"${BUILD_JOBS:-2}" all \
        ARCH="$arch" \
        CC="$CC" \
        CXX="$CXX" \
        ANDROID_TARGET_FLAGS="$ANDROID_TARGET_FLAGS" \
        LDFLAGS="-static-libstdc++"

    # Validate the build-directory executable BEFORE copying it into dist.
    # This catches host-architecture output at the source of the packaging step.
    local built="build/clever-girl2"
    if [[ ! -s "$built" ]]; then
        echo "ERROR: Make did not produce $built." >&2
        exit 1
    fi
    local elf_header
    elf_header="$("$READELF" -h "$built")"
    if ! grep -Eq 'Machine:[[:space:]]+AArch64' <<<"$elf_header"; then
        echo "ERROR: $built is not an AArch64 ELF; refusing to package it." >&2
        "$READELF" -h "$built" >&2 || true
        exit 1
    fi

    local output="dist/$name"
    cp "$built" "$output"
    chmod 755 "$output"

    if "$READELF" -d "$output" 2>/dev/null | grep -q 'libc++_shared.so'; then
        echo "ERROR: $output unexpectedly depends on libc++_shared.so." >&2
        exit 1
    fi
    local disassembly
    disassembly="$(mktemp)"
    "$OBJDUMP" -d "$output" > "$disassembly"
    if [[ "$require_dotprod" == "yes" ]]; then
        if ! grep -Eiq '(^|[[:space:]])sdot([[:space:]]|$)' "$disassembly"; then
            rm -f "$disassembly"
            echo "ERROR: DotProd build contains no SDOT instruction." >&2
            exit 1
        fi
    else
        if grep -Eiq '(^|[[:space:]])sdot([[:space:]]|$)' "$disassembly"; then
            rm -f "$disassembly"
            echo "ERROR: Baseline NEON build unexpectedly contains SDOT." >&2
            exit 1
        fi
        if ! grep -Eiq '(^|[[:space:]])(sqxtun|umull|smull|smlal|uzp1|addv)([[:space:]]|$)' "$disassembly"; then
            rm -f "$disassembly"
            echo "ERROR: No recognizable NEON instructions found in baseline build." >&2
            exit 1
        fi
    fi
    rm -f "$disassembly"
    echo "Verified: $output"
}

build_variant "clever-girl2-arm64-neon" "armv8-a+simd" "no"
build_variant "clever-girl2-arm64-dotprod" "armv8.2-a+dotprod" "yes"

{
    echo "Engine: Clever Girl 2.1"
    echo "Target: Android Bionic AArch64, API 24"
    echo "NDK: $NDK_VERSION"
    echo "NEON: armv8-a+simd"
    echo "DotProd: armv8.2-a+dotprod (SDOT verified)"
    echo "C++ runtime: static libc++"
    echo "NNUE source: clever/default.bin (embedded into both executables)"
} > dist/build-info.txt

file dist/clever-girl2-arm64-neon dist/clever-girl2-arm64-dotprod
ls -lh dist/
