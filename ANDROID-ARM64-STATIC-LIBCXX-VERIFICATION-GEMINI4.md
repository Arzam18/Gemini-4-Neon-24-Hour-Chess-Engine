# Gemini 4 Neon — Android static libc++ verification

## Expected result
The Android AArch64 executable should retain the embedded Gen 5 NNUE network
and use the static C++ runtime. DroidFish should no longer need a separate
`libc++_shared.so` file alongside the engine.

## Workflow checks
- Android NDK r27c / API 24 / AArch64.
- Clang driver probe confirms `-static-libstdc++` selects `-Bstatic -lc++`.
- ELF machine: AArch64.
- ELF type: DYN (PIE).
- Interpreter: `/system/bin/linker64`.
- Every LOAD segment alignment: at least 16 KB.
- Dynamic dependencies: no `libc++_shared.so`.
- Disassembly: expected AArch64 NEON vector arithmetic present.
- Binary keeps the existing embedded NNUE payload.

## Not claimed yet
No Android NDK cross-build or on-device DroidFish test has been run in this
editing environment. GitHub Actions must pass all binary checks, and the
resulting executable must then be tested in DroidFish.
