# Origin of `vendor/ipir-sp/`

The folders under `vendor/ipir-sp/` are copies of five crates of the IPIR+SP repository of the Zcash wallet services.

| | |
|---|---|
| Repository | `https://github.com/valargroup/ipir-sp` |
| Commit | `791b5287a26e4fe021f6f1a8fe70b7ab23849787` (2026-11-04, "ci: use GitHub-hosted runners for Rust checks (#45)"), crate `ipir-sp` 0.1.0-rc.8 |
| Copied with | `git archive 791b528 inspiring reinspiring ipir-native-client ipir-sp simplepir-kernel \| tar -x` |

## Crates and the licence each declares

| Crate | Version | `license` in its `Cargo.toml` | Licence files it ships |
|---|---|---|---|
| `inspiring` | 0.1.0-rc.3 | `MIT OR Apache-2.0` | `LICENSE-MIT`, `LICENSE-APACHE` |
| `reinspiring` | 0.1.3-rc.1 | `MIT OR Apache-2.0` | none |
| `ipir-native-client` | 0.1.0-rc.1 | `MIT OR Apache-2.0` | `LICENSE-MIT`, `LICENSE-APACHE` |
| `ipir-sp` | 0.1.0-rc.8 | `MIT OR Apache-2.0` | none |
| `simplepir-kernel` | 0.1.0-rc.4 | `MIT OR Apache-2.0` | none |

The repository itself has no licence file at its root. Each crate is published on crates.io at the version copied
here, under `MIT OR Apache-2.0` (checked 2026-11-16), and the copy is used on those terms.

`LICENSE-MIT` and `LICENSE-APACHE` next to this file are the two texts, for the three crates that ship none. They are
the files `inspiring` and `ipir-native-client` ship (identical in both); the copyright line of `LICENSE-MIT`,
"inspiring contributors", is the only one upstream wrote.

## What was copied and what was left out

Every file the commit tracks in the five crate folders, except:

- `inspiring/bench/`, `ipir-sp/bench/` (benchmark reports);
- `inspiring/fuzz/`, `reinspiring/fuzz/` (separate cargo-fuzz workspaces);
- `inspiring/Makefile`, `inspiring/.cargo/config.toml` (a comment only), `inspiring/Cargo.lock` (unused inside a
  workspace).

Kept: sources, tests and their fixtures, benches and examples (the manifests name them), the Python reference
oracles and the security certificate checker under `tools/` (the unit tests of `reinspiring` run
`tools/python-oracle/native_reference.py`), and each crate's README, SECURITY, SPEC and other notes. The
repository's other folders (`nullifier-pir`, `bench-results`, `plans`, `docs`, `scripts`, CI) are not copied.

## Local changes

None to any copied file: `diff -r` against a fresh `git archive` of the same commit shows only the folders left out
above.

Differences in how the crates are built here, all outside the copied files:

- They are members of the workspace `../Cargo.toml`, which supplies the `spiral-rs` workspace dependency with
  upstream's pin (`valar-spiral-rs =0.5.3-rc.1`) and upstream's release profile (opt-level 3, thin LTO, one codegen
  unit) and its `overflow-checks = false` for `valar-spiral-rs` in dev builds.
- `../Cargo.lock` started as upstream's at this commit: every package version upstream locks is kept; the packages
  only `nullifier-pir` needed are gone; the N-API crates of `node/` are added.
- Toolchain 1.92.0 (`../rust-toolchain.toml`) instead of upstream's 1.89.0.
- For `wasm32-unknown-unknown`, `../wasm` gives both `getrandom` majors a source (the host import
  `env.fill_random`); no copied crate is edited for it.

## Checking the copy

```sh
mkdir fresh && git -C <clone of ipir-sp> archive 791b528 inspiring reinspiring ipir-native-client ipir-sp \
  simplepir-kernel | tar -x -C fresh
diff -r fresh vendor/ipir-sp
```

The only differences reported are `Only in fresh/…` for the files listed under "left out".

## In ipir-benchmark-nvidia

This folder was copied from UmbraDB's `examples/private-shielded-sync/ipir/vendor/` (commit `4f362386`). Five things
differ from what is written above:

- `ipir-native-client/src/lib.rs` has patch `../patches/0001-setup-without-columns.patch` applied
  (`NativePublicSetup::new_without_columns`).
- Patch `../patches/0002-faster-block-compile.patch` changes
  `reinspiring/src/{compile,lib,lift_ntt,native,native_matrix}.rs` and `reinspiring/tests/compile_unit.rs`, and adds
  `reinspiring/src/lazy_ntt.rs`. It makes the CPU block compile faster with the same output words and adds one
  read-only accessor for the equality check.
- Patch `../patches/0003-gpu-build-accessors.patch` adds read-only accessors to `reinspiring/src/lift_ntt.rs` and
  `reinspiring/src/native.rs`, for a build of a column block on the GPU. No computation changes.
- Patch `../patches/0004-first-pass-hook.patch` adds `NativeServer::respond_with_first_pass` to
  `ipir-sp/src/native.rs` and `CudaKernel::multiply_power_of_two_timed` to `simplepir-kernel/src/cuda.rs`, for timing
  a whole answer with the CUDA kernel, and makes the CUDA release of the bindings a build feature in
  `simplepir-kernel/Cargo.toml` (`cuda-12`, `cuda-13`).
- Patch `../patches/0005-matrix-handed-over.patch` adds `NativePreprocessed::into_matrix_storage` at the end of
  `reinspiring/src/native_matrix.rs`: a compiled matrix's storage handed over as it is. No computation changes. No
  other copied file is changed.
- The workspace (`../Cargo.toml`) holds these five crates and the benchmark crate `../bench` only; there is no
  `core`, `node` or `wasm` here, and `../Cargo.lock` keeps the versions of the proof of concept's lock for every
  package still used.
