# Clever Girl 2.1 — Android ARM64 builds

This folder contains the complete Clever Girl 2.1 engine source and its Android build helper.
The host repository only needs the workflow at `.github/workflows/build-clever-android.yml`.

## NNUE network placement

Place the exact Clever Girl 2.1 network file here, directly beside this README and `Makefile`,
with this exact filename:

```text
clever/default.bin
```

The network is embedded into each executable at build time. There is no `nets/` directory.
The uploaded source archive did not contain the network, so the workflow intentionally stops
with a clear error until `default.bin` is supplied.

## Outputs

The Android build produces two standalone UCI executables:

- `dist/clever-girl2-arm64-neon` — baseline ARM64 NEON, no DotProd requirement.
- `dist/clever-girl2-arm64-dotprod` — ARM64 NEON plus DotProd (`SDOT`).

Both target Android Bionic API 24 and link the C++ runtime statically. The DotProd executable
requires a CPU with the ARM DotProd extension; use the baseline NEON executable on devices
without it.

## Build locally with an installed Android NDK

Install NDK 27.2.12479018 and `xxd`, then run:

```bash
ANDROID_NDK_HOME=/path/to/android-ndk-r27c ./build-android.sh
```

The script checks the AArch64/NEON/DotProd compiler feature macros, inspects the resulting ELF,
checks that `libc++_shared.so` is not required, and verifies the `SDOT` instruction in the
DotProd binary.
