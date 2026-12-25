# Pristine — Android ARM64 NEON port

This port builds Pristine as a native Android ARM64 UCI executable for Android API 24 and newer, using Android NDK r27c.

## What changed

- Added a genuine AArch64 NEON implementation for NNUE feature-accumulator delta updates.
- Added NEON acceleration for full accumulator feature additions.
- Added a NEON SCReLU/output-layer inference path using 16-bit vector multiplies and widening 32-bit multiply-accumulates.
- Kept the existing AVX2 and AVX-512 x86 paths and the scalar fallback.
- Replaced the POSIX `aligned_alloc` call with `posix_memalign`, which is available on Android API 24 and preserves the 64-byte alignment expected by the vectorized code.
- Added an Android Makefile target and GitHub Actions build/test workflow.

## Neural network

The original `net.bin` is embedded into the executable at link/assembly time. No external NNUE file is required at runtime. The build verifies the repository's exact original network asset:

- Size: 1,579,072 bytes
- SHA-256: `d0414f4c25d7a3d84f7032c25bd9ce659f08d5c670c662f8fd198f14d61ab45c`

Do not replace or rename `net.bin`.

## Build locally with the NDK

With NDK r27c installed and `ANDROID_NDK_HOME` set:

```sh
bash tools/build-android-arm64.sh
```

Or use the Makefile target with the NDK compiler on `PATH`:

```sh
make android ANDROID_CC=aarch64-linux-android24-clang
```

The output is `pristine-android-arm64-neon`.

## Validation

The workflow cross-compiles the Android API 24 AArch64 executable and checks its ELF architecture. A separate native ARM64 runner compiles the NEON implementation and checks the UCI handshake, a depth-4 search, and a short benchmark.

The Android artifact still needs to be installed/launched in Chess For All or another Android UCI host for final on-device confirmation.
