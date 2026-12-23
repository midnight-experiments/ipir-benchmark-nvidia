# Repo layout and sources

Each path of the repository, what it holds, and where it comes from.

| Path | What | From |
|---|---|---|
| `bench.sh` | The whole procedure in one command: tools, setup, the Vulkan layer when needed, the runs, the bundle | new |
| `setup.sh`, `run-all.sh` | The setup (GPU stack check, Deno into `.tools/`, the Rust builds) and the full run's steps | new |
| `REPORT.md` | The standard results | written by `bench/summary.ts` |
| `docs/` | Host requirements, the full run, the other results, what was checked | new |
| `bench/` | The Deno benchmark scripts. The report: `report-run.ts`, `summary.ts`, `table-build.ts`, `cuda-compare.ts`, `check-cpu-answer.ts`. The full run: `fetch-all.ts`, `gpu-compile.ts`, `budget.ts`, `check-run.ts`, `export-site.ts` | new, adapted from the GPU answer-time harness of UmbraDB's private-sync research |
| `gpu/ipir.ts`, `ipir-wgsl.ts`, `ipir-wire.ts`, `device.ts` | `GpuIpirTable`, the WebGPU answer, and its WGSL kernels. In `ipir.ts`, `create` also takes cells and matrices already on the GPU, and `createEmpty` and `writeBlock` are added, for a table built on the GPU; the others are unchanged | UmbraDB, `examples/private-shielded-sync/gpu/` at `c620f0e7` |
| `gpu/block-build.ts` | The build of a column block in WebGPU, and `pack_digest`'s digest of its output | new: a WGSL port of the Metal block build |
| `metal/` | Native Metal kernels (its own Rust crate, macOS only): the build of a column block with `metal_report`, the report's figures; and the fetch (`src/fetch.rs`, `shaders/fetch.metal`) with `metal_fetch` (its checks, times and layout sweep) and `metal_budget` (a chain block built and installed while the tables answer) | the Metal block build of UmbraDB's private-sync research; `metal_report` and the fetch are new, the fetch a port of the CUDA one |
| `ipir/vendor/` | Five IPIR+SP crates (`inspiring`, `reinspiring`, `ipir-native-client`, `ipir-sp`, `simplepir-kernel`), with the five patches applied | UmbraDB at `4f362386`, copied from `valargroup/ipir-sp` at `791b528` |
| `ipir/patches/` | The patches to `ipir/vendor/`: 0001 (a table gains column blocks and keeps the ones it has), 0002 (a faster CPU block compile with the same output words), 0003 (read-only accessors for a GPU build), 0004 (a hook for timing upstream's CUDA kernel, and the CUDA release as a build choice), 0005 (a compiled matrix handed over as it is) | 0001: UmbraDB's private-sync research; the others new |
| `ipir/bench/src/bin/` | The CPU programs: `compile_block`, `block_worker`, `pack_digest`, `cpu_fetch`, `cpu_scan`, `cpu_server`, `gpu_build_prep`; and with CUDA `cuda_fetch` (upstream's kernel), `cuda_fetch_native` (this repository's fetch: its checks, its times, its layout sweep), `cuda_budget` (a chain block built and installed while the tables answer), `cuda_build_digest`, `cuda_build_report` | new, adapted from the compile checks of UmbraDB's private-sync research |
| `ipir/bench/src/cuda_fetch_native.rs`, `cuda_fetch_native.cu` | A fetch in CUDA: the first pass for all the requests of a call, the packing and the rounding on the GPU, a table that stays on the device, and one column block replaced in place | new: a CUDA port of the fetch in `gpu/ipir.ts` |
| `ipir/bench/src/fetch_host.rs` | The host's part of a fetch on a GPU, for CUDA and Metal alike: the call's layout, the requests' packed words, the SHA-256, the answers' bytes | new |
| `ipir/bench/src/rayon_fetch.rs` | A fetch on the CPU alone, on a Rayon pool: the first pass and the packing for all the requests of a call in one pass over the matrix, cut into tiles that stay in the CPU's cache; a column block replaced by swapping a pointer. A block's compiled matrix is kept as upstream keeps it on the same CPU, bit-packed at 27 bits on x86-64 with AVX-512 VBMI and unpacked a tile at a time (or read in one of three other ways, `pack=`), so no second copy is held. Its programs are `rayon_fetch` (its checks, its times, its tiling sweep, the ways to read the matrix compared) and `rayon_budget` (a chain block built and installed while the tables answer) | new: the CUDA fetch's design and arithmetic on CPU threads |
| `ipir/bench/src/packing.rs` | Each column block's compiled packing matrix, computed apart from the server through the crates' public calls | new |
| `ipir/bench/src/column_update.rs`, `bin/rayon_update.rs` | A changed column block compiled and put in place on the CPU alone, today's way and with two changes that can each be turned off: the block's exact hints kept, so that only the columns whose cells changed are brought up to date (one block's hints a table, 32 MiB), and the compiled matrix handed to the table as upstream made it, with no conversion (patch 0005). `rayon_update` checks the result against today's way, word for word, and times both; `rayon_budget --edit … --update full\|fast` does the same for six tables while the server answers | new |
| `ipir/bench/src/cuda_build.rs`, `cuda_build.cu` | The build of a column block in CUDA: the kernels, compiled at start with NVRTC, and their host side | new: a CUDA port of the kernels in `metal/` |
| `ipir/bench/src/gpu_prep.rs`, `rns32.rs` | The GPU builds' constant tables for a table shape, and the CPU's stage outputs to check them against | `rns32.rs` from the Metal block build; the rest new |
| `ipir/build-stock.sh` | Builds `ipir/bench/` without patches 0002 and 0003 | new |
| `ipir/sizes.ts` | IPIR+SP byte lengths, unchanged | UmbraDB, `examples/private-shielded-sync/ipir/` at `c620f0e7` |
| `tools/hide-memory-budget-layer/` | A Vulkan layer that hides `VK_EXT_memory_budget` from wgpu, for NVIDIA GPUs without resizable BAR | new |
| `tools/cuda-feature.sh` | Chooses the CUDA 12 or CUDA 13 bindings from the NVRTC library the host will load | new |
| `results/`, `site/` | The runs' data and notes, and the full runs' files for the overview page | written by the runs |

UmbraDB is https://github.com/midnightntwrk/umbradb. The IPIR+SP crates are the Zcash wallet services' repository,
https://github.com/valargroup/ipir-sp; `ipir/vendor/ORIGIN.md` has the commit and each crate's version.
