# ipir-benchmark-nvidia

This repository measures how fast a server does the four operations of an IPIR+SP private information retrieval
table on a GPU: build the table, update it when a chain block arrives, answer one request, and answer a wallet's call
of 32 requests.

It exists for the design of UmbraDB's private sync modules (spec 00065). There, every table follows the chain block
by block. A block arrives every 6 s, and its table work takes time away from answering wallets: the goal is a block's
work under 1 s, and 3 s is the ceiling.

1. [Run instructions](#run-instructions)
2. [What we are testing today](#what-we-are-testing-today)
3. [Quick results summary](#quick-results-summary)
4. [Repo layout and sources](#repo-layout-and-sources)
5. [Troubleshooting](#troubleshooting)
6. [Licence](#licence)

## Run instructions

Run it on the machine to measure: Linux with an NVIDIA GPU and its driver, or a Mac with Apple silicon.
[docs/hosts.md](docs/hosts.md) lists what the machine needs.

### The standard run: the report

About 30 minutes. It measures the combinations of the next section and writes
`results/<short name>-<date>-report.json`.

```sh
git clone https://github.com/midnight-experiments/ipir-benchmark-nvidia.git
cd ipir-benchmark-nvidia
./bench.sh --install-deps --report --cuda --host <short name> --label "<GPU> + <CPU>"   # Linux, NVIDIA
./bench.sh --install-deps --report --host <short name> --label "<Mac model>"            # macOS
```

- `--install-deps` installs what is missing: the apt packages `build-essential curl unzip git patch ca-certificates
  libvulkan1 vulkan-tools` (as root or with `sudo`) and Rust with rustup into `$HOME`. Without it, `bench.sh` prints
  the command and stops. It never installs a GPU driver.
- `--cuda` adds the CUDA columns. It needs the CUDA driver library and NVRTC ([docs/hosts.md](docs/hosts.md)).
- `--steps LIST --merge FILE` measures only some steps again (`build`, `redimension`, `update1`, `update6`, `native`,
  `fetch`, `update6cuda`, `update6metal`, `fetchrayon`, `update6rayon`, `updaterayon`, `update6rayonedit`) and puts them into a copy of an earlier
  result file of the same machine.
- The run also measures a server on the CPU alone (the Rayon columns): the fetch step runs `rayon_fetch`, and
  `update6rayon` runs `rayon_budget`. `--steps fetchrayon,update6rayon --merge FILE` measures only those two, with no
  GPU work.
- On macOS the run also builds and measures the native Metal kernels in `metal/`: the block build, the fetch and
  the update while answering.
- On an NVIDIA GPU without resizable BAR, `bench.sh` builds and loads the Vulkan layer of
  `tools/hide-memory-budget-layer/` by itself.
- `--quick` with `--report` is a short check of a few minutes; its numbers are not results.

Then write the tables from the machines' result files, here the three files on `main`:

```sh
.tools/deno/deno run --allow-read --allow-write bench/summary.ts --out REPORT.md --readme README.md --cpu M4 \
  "results/m4-max-2026-12-03-report.json=M4" \
  "results/pop-os-2026-12-03-report.json=RTX 20=Ryzen 7 2700X" \
  "results/rtx4090-2026-12-14-report.json=RTX 40=Ryzen 7 7700X"
```

This writes [`REPORT.md`](REPORT.md) and the table under [Quick results summary](#quick-results-summary). No figure
in either is typed by hand.

### The full run

About 100 minutes on a GPU. It measures more table shapes, the CPU compile with and without patch 0002, and a block's
work at three call rates ([docs/full-run.md](docs/full-run.md)). It takes over an hour, so start it inside `tmux` or
`screen`, or with `nohup ./bench.sh --install-deps > bench.log 2>&1 &`.

| Command | What it does |
|---|---|
| `./bench.sh --quick` | Setup and the quick check only, a few minutes. Its numbers are not results |
| `./bench.sh` | Setup, the quick check, the full run on this host's GPU, the overview page's file, the bundle |
| `./bench.sh --cpu` | The same, then the full run again with the answers on the CPU (about 1.5 hours more) |
| `./bench.sh --cpu-only` | The CPU backend alone, also on a host with no GPU |
| `./bench.sh --cuda` | Also upstream's CUDA kernel against the WebGPU path at five shapes, and upstream's own first-pass benchmark |

Other options:

- `--skip-quick` goes straight to the full run.
- `--budget-sets today` keeps the 10-million-output tables (about 4 GiB of GPU memory) out of the block budget.
- `--host NAME` sets the host's name in file names and results (rented machines have random names).
- `--label TEXT` sets the machine's name in the results and on the overview page, for example `--label "RTX 4090 + EPYC 7B13"`.

What a full run leaves, for a host named `box` on an NVIDIA GPU with resizable BAR:

| File | What |
|---|---|
| `results/box-<date>-nvidia.json` | All data, including the machine description and the backend |
| `results/box-<date>-nvidia.md` | A short summary, also printed at the end |
| `site/box-<date>-nvidia-site.json` | The file the overview page reads |
| `results/box-<date>-nvidia-quick.json`, `.md` | The quick check |
| `results/box-<date>-bundle.tar.gz` | All of the above and the run's log, in one file (git ignores it) |

### Sending results back

Either push them from the machine:

```sh
git checkout -b results/<short name> && git add results site && git commit -s -m "Results from <short name>" && git push -u origin HEAD
```

or copy the result files off it (`scp`; a full run packs them into the bundle) and put them at the top of a clone.

## What we are testing today

A combination is an operation, at a size, on a machine, with a code path.

**Operations**

| Operation | What is measured | When a server does it |
|---|---|---|
| Build a whole matrix from scratch | Every column block's hint columns and packing matrix computed from the cells | At server start, when a matrix changes its number of rows, when a matrix is added |
| Update, 1× | One column block of the matrix computed again | When data is added to that block |
| Update, 6× | One chain block: a column block of each of the six matrices, while the GPU answers 2 calls a second | Every 6 s |
| Fetch 1 | One request answered, from its bytes to the answer's bytes | |
| Fetch 32 | The call every wallet sends: 32 requests, padded so that the server cannot tell how many it needed | On every wallet call |
| Calls of 1 per second, calls of 32 per second | The calls a matrix answers per second when calls arrive without a pause, with up to 16 callers at once | Under load |

**Sizes.** A value is one shielded output's read record, 98 bytes. A matrix is the table of all values; a column
block is 2,048 of its columns.

| Values | Matrix (rows × columns) | Column blocks | On the GPU, with the packing matrices |
|---|---|---|---|
| 1M | 4,096 × 12,288 | 6 | 288 MiB |
| 10M | 14,336 × 34,816 | 17 | 1.5 GiB |

**Machines**

| Name | GPU | CPU | Conditions |
|---|---|---|---|
| M4 | Apple M4 Max, 40-core GPU | Apple M4 Max, 16 cores | A laptop in use |
| RTX 20 | GeForce RTX 2060, 6 GB, no resizable BAR | Ryzen 7 2700X | A desktop in use; needs the Vulkan layer |
| RTX 40 | GeForce RTX 4090, 24 GB, resizable BAR on | Ryzen 7 7700X | A shared host: another user's process usually holds about 21 of the card's 24 GiB, and was stopped for the report run |

**Code paths, and what each has code for**

| Path | Machines | Build from scratch | Update | Fetch |
|---|---|---|---|---|
| CPU: the IPIR+SP crates with patch 0002 | M4, as the reference | yes | yes | yes |
| Rayon: this repository's fetch on the CPU alone, on a Rayon pool | M4, and the Ryzen CPUs of the RTX 20 and RTX 40 hosts | the CPU path's code | yes: built by the CPU path's code and installed into the matrix that the CPU answers from | yes, all the requests of a call in one pass |
| WebGPU: Deno 2.7.5, on Metal on the Mac and on Vulkan on NVIDIA | M4, RTX 20, RTX 40 | yes | yes | yes, both steps on the GPU |
| Native Metal: `metal/` | M4 | computing only | yes: built on the GPU and installed into the matrix that answers | yes, both steps on the GPU, all the requests of a call in one pass |
| CUDA: this repository's kernels | RTX 20, RTX 40 | computing only | yes, as Metal | yes, as Metal |
| CUDA, upstream's kernel | RTX 20, RTX 40 | no code | no code | the first pass on the GPU, one request at a time, and the packing on the host's CPU |

- **Computing only**: the blocks are computed and compared with the CPU's, but nothing is installed into a table that
  answers and no calls are answered meanwhile: the native build from scratch is not joined to the native fetch yet.
- The CUDA build is this repository's port of the Metal build. The CUDA fetch is its port of the WebGPU fetch, with
  64-bit integers where WebGPU's shader language has only 32-bit ones, and the Metal fetch is a port of the CUDA
  one. The two native fetches share the host code that reads requests and writes answers.
- The Rayon path is a server with no GPU. The CPU path already builds column blocks on Rayon, so a Rayon column's
  build and 1× update are the CPU path's figures on that machine. What is new is the fetch: the CPU path answers one
  request after another and reads the whole matrix from memory for each; the Rayon fetch multiplies a tile of the
  matrix by every request of the call while the tile is in the CPU's cache, with the arithmetic of the CUDA and Metal
  kernels. It is measured on all three machines. Its columns are named for the CPU and use no GPU: the
  Ryzen 7 2700X (AVX2) is the RTX 20 host's and the Ryzen 7 7700X (AVX-512) the RTX 40 host's.
- Upstream's CUDA kernel is measured as it is, in two more columns of the report's fetch tables. It is not in the
  table below.
- Every GPU result is compared with the CPU's: answers byte for byte, built blocks by a SHA-256 digest over every
  output word.

That is 10 columns (one CPU, three Rayon, one Metal, three WebGPU, two CUDA) by 7 rows by 2 sizes: 140 cells.

The full run tests other combinations: 16 table shapes from 2048 × 2048 to 32768 × 32768, the six tables at the
chain's current size, the CPU compile with the stock crates and with patch 0002, a block's work at 2, 5 and 10 calls
a second, and a CPU backend ([docs/full-run.md](docs/full-run.md)).

## Quick results summary

<!-- report-summary:start -->
| Operation | Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Build from scratch | 1M | 622 ms | 622 ms | 2.37 s | 1.46 s | 78.1 ms\* | 305 ms | 307 ms | 154 ms | 116 ms\* | 57.5 ms\* |
| Build from scratch | 10M | 2.44 s | 2.44 s | 7.97 s | 5.21 s | 250 ms\* | 966 ms | 1.34 s | 495 ms | 443 ms\* | 317 ms\* |
| Update, 1×: one column block | 1M | 101 ms | 101 ms | 382 ms | 228 ms | 28.4 ms | 61.5 ms | 59.3 ms | 47.9 ms | 41.8 ms | 23.1 ms |
| Update, 1×: one column block | 10M | 121 ms | 121 ms | 500 ms | 287 ms | 30.9 ms | 66.9 ms | 71.1 ms | 45.1 ms | 52.4 ms | 34.2 ms |
| Update, 6×: one chain block | 1M | 544 ms (9.1 %) | 567 ms (9.4 %) | 2.19 s (36.5 %) | 1.47 s (24.5 %) | 95.6 ms (1.6 %) | 266 ms (4.4 %) | 252 ms (4.2 %) | 353 ms (5.9 %) | 113 ms (1.9 %) | 40.6 ms (0.7 %) |
| Update, 6×: one chain block | 10M | 627 ms (10.4 %) | 953 ms (15.9 %) | 3.90 s (65.0 %) | 1.89 s (31.5 %) | 156 ms (2.6 %) | 264 ms (4.4 %) | does not fit; 268 ms (4.5 %) at 8M | 384 ms (6.4 %) | does not fit; 142 ms (2.4 %) at 5M | 58.9 ms (1.0 %) |
| Fetch 1 | 1M | 2.4 ms | 1.4 ms | 10.3 ms | 10.1 ms | 0.8 ms | 15.3 ms | 13.2 ms | 12.2 ms | 1.1 ms | 0.4 ms |
| Fetch 1 | 10M | 11.4 ms | 6.9 ms | 51.2 ms | 57.6 ms | 3.4 ms | 18.3 ms | 18.5 ms | 14.5 ms | 5.4 ms | 1.8 ms |
| Fetch 32 | 1M | 77.0 ms | 20.5 ms | 131 ms | 38.3 ms | 7.3 ms | 25.2 ms | 25.8 ms | 15.6 ms | 7.9 ms | 1.6 ms |
| Fetch 32 | 10M | 382 ms | 140 ms | 806 ms | 233 ms | 37.8 ms | 72.5 ms | 81.9 ms | 25.9 ms | 30.3 ms | 6.8 ms |
| Calls of 1 per second | 1M | 428 | 790 | 102 | 101 | 1292 | 546 | 416 | 846 | 953 | 2671 |
| Calls of 1 per second | 10M | 90.9 | 124 | 20.1 | 19.1 | 286 | 228 | 158 | 407 | 190 | 561 |
| Calls of 32 per second | 1M | 12.6 (403 values) | 43.4 (1,389 values) | 8.0 (255 values) | 26.7 (854 values) | 145 (4,628 values) | 71.5 (2,288 values) | 63.5 (2,034 values) | 235 (7,533 values) | 147 (4,699 values) | 695 (22,227 values) |
| Calls of 32 per second | 10M | 2.6 (83 values) | 6.2 (198 values) | 1.3 (40 values) | 4.3 (137 values) | 26.6 (852 values) | 16.8 (537 values) | 13.3 (425 values) | 67.9 (2,172 values) | 27.0 (864 values) | 160 (5,111 values) |

\* Computing only, with native kernels: nothing is installed into a table that answers, and no calls are answered meanwhile.

138 of the 140 cells hold a figure; the others: 2 `does not fit`.

Medians of `./bench.sh --report`: M4 (Apple M4 Max) on 2026-11-26, RTX 20 (RTX 2060 + Ryzen 7 2700X) on 2026-11-26, RTX 40 (RTX 4090 + Ryzen 7 7700X) on 2026-11-27. The 6× rows give the share of the 6 s between two chain blocks in brackets.
<!-- report-summary:end -->

- **Update of a chain block (6×)**, the figure the 6 s depend on: every GPU path is under the 1 s goal. The native
  kernels build the six blocks and install them while the matrices answer: CUDA in about 2 % of the 6 s on the
  RTX 20 and 1 % or less on the RTX 40, Metal in 1.6 % at 1M and 2.6 % at 10M on the M4. WebGPU takes 4 to 6 % on
  the three GPUs. The CPU takes 9 to 10 %.
- **A call during an update waits less with the native kernels.** A fetch 32 that arrives while a chain block is
  built takes 9 to 32 ms with CUDA and 19 to 119 ms with Metal, against 196 to 370 ms with WebGPU on the same
  machines: the native build and the answers have separate streams or queues on the device, the WebGPU ones share
  one queue.
- **WebGPU's 6× update is slowest on the fastest card.** The RTX 40 takes 353 ms at 1M, against 266 ms on the M4 and
  252 ms on the RTX 20. Of the 353 ms, 256 ms is computing the six blocks, which the same card does in 50 ms when
  it has just worked: after the idle time between two chain blocks the WebGPU build is five times slower there. The
  CUDA build on that card does not slow after idle. The cause is not known yet.
- **A server with no GPU (Rayon)**: on the M4's CPU alone, a fetch 32 takes 20.5 ms at 1M and 140 ms at 10M when
  the call is answered in one pass over the matrix, 3.8 and 2.7 times faster than the CPU path's one request after
  another (77.0 and 382 ms). At 1M that is faster than WebGPU on the same machine (25.2 ms); Metal there is 2.8 to
  3.7 times faster still. The 6× update on the CPU alone takes 567 ms at 1M and 953 ms at 10M (9 and 16 % of the
  6 s), against 544 and 627 ms when a GPU answers: at 10M the build and the answers share the cores, and 8 of 30
  chain blocks took longer than the 1 s goal.
- **Rayon on the two Ryzen CPUs**: a fetch 32 is 8 to 9 times faster than the CPU path on the Ryzen 7 7700X (38.3 ms
  at 1M and 233 ms at 10M, against 351 ms and 1.89 s) and 2.1 to 2.7 times faster on the Ryzen 7 2700X (131 and
  806 ms, against 349 ms and 1.72 s). A fetch 1 is no faster on either: one request reads the whole matrix once
  in both paths, and that takes as long as the memory needs to deliver it (10 ms at 1M, 51 to 58 ms at 10M).
  On the 7700X this path keeps the packing matrix as the CPU path does, in 27 bits a word, and unpacks a tile at a
  time, so it holds no second copy. Every card's own fetch is faster than its host's CPU: CUDA by 17 to 35 times for a fetch 32. The 6×
  update on these CPUs takes 1.5 to 3.9 s: the block build alone is 1.3 to 2.0 s there, over the 1 s goal in every
  chain block with or without a GPU to answer, and at 10M on the 2700X over the 3 s budget in every one.
- **A few cells changed, on the CPU alone**: a chain block changes a few cells of a column block, and the Rayon
  server can keep that block's exact hints (32 MiB a table) and take the compiled matrix as the compiler leaves it.
  On the Ryzen 7 7700X one block with 49 cells changed is published in 227 ms at 1M and 275 ms at 10M, against 332
  and 451 ms (1.46 and 1.64 times faster). Six tables changed by one chain block while the CPU answers take 1.20 s
  at 1M and 1.67 s at 10M, against 1.67 and 2.02 s: still over the 1 s goal, because the packing, 220 to 240 ms a
  block, is compiled whole as before. Measured on that CPU only.
- **Fetch 32**: the native kernels are the fastest path on every machine. CUDA is 2.7 to 10 times faster than WebGPU
  on the same card, and Metal 1.9 to 3.5 times faster than WebGPU on the M4. The M4 with Metal is level with the
  RTX 20 with CUDA at 1M (7.3 against 7.9 ms) and a quarter slower at 10M (37.8 against 30.3 ms). Upstream's CUDA
  kernel, which answers one request at a time and packs on the CPU, is 28 to 130 times slower than this
  repository's ([`REPORT.md`](REPORT.md), section 5).
- **Fetch 1**: CUDA answers in 0.4 to 5.4 ms and Metal in 0.8 to 3.4 ms. WebGPU's time holds about 12 ms that do
  not depend on the call: submitting the work and reading the answer back in this harness.
- **Answers per second**: for calls of 32, the RTX 40 with CUDA answers 695 a second at 1M and 160 at 10M; the
  RTX 20 with CUDA 147 and 27; the M4 with Metal 145 and 27. WebGPU reaches a third to two thirds of the native
  rate on the same machine, and needs several callers at once to reach it (up to 16 for calls of 1), because the
  12 ms of waiting in each of its calls overlap between calls.
- **One column block (1×)**: native Metal and native CUDA compute it in half to three quarters of the time WebGPU
  takes on the same GPU.
- **Does not fit**: a 6 GB card cannot hold the six 10M matrices and build their blocks at once. The largest size at
  which it does both is 8M with WebGPU and 5M with CUDA, whose block build keeps about twice the working memory
  (1.9 GiB for six tables).
- **Not joined yet**: the native build from scratch computes every block but does not install them into a matrix
  that answers in the same run, so those four cells stay "computing only".

**Full standard results:** [`REPORT.md`](REPORT.md): each table with its definitions, the GPU memory every operation
needs, what fits on each GPU, and each run's conditions.

**Other results:**

- [docs/other-results.md](docs/other-results.md): the full runs. 16 table shapes, the six tables at the chain's
  current size, the CPU compile with and without patch 0002, the memory of a 6 GB card size by size, and upstream's
  CUDA kernel against WebGPU at five shapes.
- [`results/`](results/): every run's data (`.json`), its summary (`.md`), and the notes on each NVIDIA host
  ([`pop-os-notes.md`](results/pop-os-notes.md), [`rtx4090-notes.md`](results/rtx4090-notes.md)).
- [`site/`](site/): the full runs in the form the overview page reads (https://umbradb-private-sync.pages.dev/).
- [docs/verification.md](docs/verification.md): which parts ran on which machine, and what has not run.

## Repo layout and sources

| Path | What | From |
|---|---|---|
| `bench.sh` | The whole procedure in one command: tools, setup, the Vulkan layer when needed, the runs, the bundle | new |
| `setup.sh`, `run-all.sh` | The setup (GPU stack check, Deno into `.tools/`, the Rust builds) and the full run's steps | new |
| `REPORT.md` | The standard results | written by `bench/summary.ts` |
| `docs/` | Host requirements, the full run, the other results, what was checked | new |
| `bench/` | The Deno benchmark scripts. The report: `report-run.ts`, `summary.ts`, `table-build.ts`, `cuda-compare.ts`, `check-cpu-answer.ts`. The full run: `fetch-all.ts`, `gpu-compile.ts`, `budget.ts`, `check-run.ts`, `export-site.ts` | new, adapted from spec 00065's GPU answer-time harness |
| `gpu/ipir.ts`, `ipir-wgsl.ts`, `ipir-wire.ts`, `device.ts` | `GpuIpirTable`, the WebGPU answer, and its WGSL kernels. In `ipir.ts`, `create` also takes cells and matrices already on the GPU, and `createEmpty` and `writeBlock` are added, for a table built on the GPU; the others are unchanged | UmbraDB, `examples/private-shielded-sync/gpu/` at `c620f0e7` |
| `gpu/block-build.ts` | The build of a column block in WebGPU, and `pack_digest`'s digest of its output | new: a WGSL port of the Metal block build |
| `metal/` | Native Metal kernels (its own Rust crate, macOS only): the build of a column block with `metal_report`, the report's figures; and the fetch (`src/fetch.rs`, `shaders/fetch.metal`) with `metal_fetch` (its checks, times and layout sweep) and `metal_budget` (a chain block built and installed while the tables answer) | the Metal block build of spec 00065's question 21; `metal_report` and the fetch are new, the fetch a port of the CUDA one |
| `ipir/vendor/` | Five IPIR+SP crates (`inspiring`, `reinspiring`, `ipir-native-client`, `ipir-sp`, `simplepir-kernel`), with the five patches applied | UmbraDB at `4f362386`, copied from `valargroup/ipir-sp` at `791b528` |
| `ipir/patches/` | The patches to `ipir/vendor/`: 0001 (a table gains column blocks and keeps the ones it has), 0002 (a faster CPU block compile with the same output words), 0003 (read-only accessors for a GPU build), 0004 (a hook for timing upstream's CUDA kernel, and the CUDA release as a build choice), 0005 (a compiled matrix handed over as it is) | 0001: UmbraDB research, spec 00065; the others new |
| `ipir/bench/src/bin/` | The CPU programs: `compile_block`, `block_worker`, `pack_digest`, `cpu_fetch`, `cpu_scan`, `cpu_server`, `gpu_build_prep`; and with CUDA `cuda_fetch` (upstream's kernel), `cuda_fetch_native` (this repository's fetch: its checks, its times, its layout sweep), `cuda_budget` (a chain block built and installed while the tables answer), `cuda_build_digest`, `cuda_build_report` | new, adapted from spec 00065's compile checks |
| `ipir/bench/src/cuda_fetch_native.rs`, `cuda_fetch_native.cu` | A fetch in CUDA: the first pass for all the requests of a call, the packing and the rounding on the GPU, a table that stays on the device, and one column block replaced in place | new: a CUDA port of the fetch in `gpu/ipir.ts` |
| `ipir/bench/src/fetch_host.rs` | The host's part of a fetch on a GPU, for CUDA and Metal alike: the call's layout, the requests' packed words, the SHA-256, the answers' bytes | new |
| `ipir/bench/src/rayon_fetch.rs` | A fetch on the CPU alone, on a Rayon pool: the first pass and the packing for all the requests of a call in one pass over the matrix, cut into tiles that stay in the CPU's cache; a column block replaced by swapping a pointer. A block's compiled matrix is kept as upstream keeps it on the same CPU, bit-packed at 27 bits on x86-64 with AVX-512 VBMI and unpacked a tile at a time, so no second copy is held. Its programs are `rayon_fetch` (its checks, its times, its tiling sweep) and `rayon_budget` (a chain block built and installed while the tables answer) | new: the CUDA fetch's design and arithmetic on CPU threads |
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

## Troubleshooting

[docs/hosts.md](docs/hosts.md) has the host requirements, containers, and what CUDA needs.

- **"no WebGPU adapter found"**: Deno found no Vulkan device. Run `vulkaninfo --summary`. If it fails or lists no
  NVIDIA GPU, the Vulkan ICD is missing: install `libnvidia-gl-<driver branch>`, or reinstall the driver with its
  Vulkan part. On a headless machine, Vulkan compute works without a display, so no X server is needed. Make sure
  `/dev/nvidia*` exist (`nvidia-smi` works) and that no `VK_ICD_FILENAMES` / `VK_DRIVER_FILES` points elsewhere.
- **"the WebGPU adapter is a software rasterizer"** (llvmpipe, lavapipe, SwiftShader): `run-all.sh` stops, because
  CPU-emulated Vulkan numbers mean nothing. The NVIDIA Vulkan driver is not loaded: same fix as above. Check that
  `vulkaninfo --summary` shows `driverName = NVIDIA`.
- **"WebGPU picked another adapter"**: on a machine with integrated graphics too, Deno picked the wrong GPU. Try
  `DENO_WEBGPU_BACKEND=vulkan ./run-all.sh` (the default on Linux). Disable the integrated GPU's Vulkan ICD for the
  run (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json`), or pass `--allow-non-nvidia` if that is really
  intended.
- **"not enough memory left" for every shape, even small ones**: on an NVIDIA GPU without resizable BAR, wgpu's
  memory-budget check counts the BAR heap, whose usage the driver sums over all processes, the desktop included.
  `bench.sh` builds and loads the Vulkan layer in `tools/hide-memory-budget-layer/` when it sees this; `run-all.sh`
  alone does not. The layer's README shows how to check whether your host needs it and how to load it by hand.
- **Shapes that do not fit in memory**: expected for the largest shapes on 6 GB. A shape whose resident bytes
  (2 bytes a cell plus 32 MiB a column block) exceed the VRAM is skipped without trying. Any other shape is tried, and
  an out-of-memory error, a lost device or a 15-minute timeout is recorded as a skip with its reason. The "largest"
  candidates are tried from 32768×32768 downwards until one runs. If the 10-million-output block-budget set (about
  4 GiB resident) does not fit, its section says so. Free VRAM by closing the desktop session or other GPU programs.
- **Timestamp queries missing** (exec times "—"): the adapter lacks `timestamp-query`. Wall times are still valid.
- **Build errors**: `rustup show` must report 1.92.0 in this folder, and `cc` must exist (`build-essential`). If
  `cargo fetch` fails behind a proxy, set `HTTPS_PROXY`.
- **Very slow or noisy numbers**: check `nvidia-smi -q -d PERFORMANCE` for thermal or power throttling. Set the CPU
  governor to `performance` (`sudo cpupower frequency-set -g performance`). Make sure nothing else runs. The results
  record the load average and governor.
- **`undefined symbol: nvrtcGetNVVM`** (with `--cuda`): the CUDA 12 bindings were built on a host whose NVRTC is
  CUDA 13's. `tools/cuda-feature.sh` chooses the bindings from the installed NVRTC; `IPIR_CUDA_FEATURE=cuda-13` (or
  `cuda-12`) chooses outright.
- **`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`** (with `--cuda`): the installed NVRTC is newer than the driver, which
  refuses what it compiles. `nvidia-smi` prints the CUDA release the driver supports. Put the NVRTC library files of
  that release, or an older one, in `.tools/nvrtc-<release>/` (for example `.tools/nvrtc-13.0/`): `bench.sh` puts
  that folder first in `LD_LIBRARY_PATH`.
- **`not run (card in use)` in the report**: other processes held more than a quarter of the card's memory when the
  run started. What runs out of memory then says nothing about the card, so it is not reported as `does not fit`,
  and the search for the largest size that fits is skipped. Run again when the card is free.
- **`does not fit` in the report's 6× update**: the six matrices and the block build do not fit in the GPU's memory
  together. The run then measures the largest smaller size that does (`bench/gpu-build-sets.ts`).

## Licence

This repository is licensed under Apache-2.0 ([`LICENSE`](LICENSE)).

- The code copied from UmbraDB is Apache-2.0; its notice is in [`NOTICE`](NOTICE).
- The IPIR+SP crates in `ipir/vendor/` are MIT OR Apache-2.0 (`ipir/vendor/ORIGIN.md`, `ipir/vendor/LICENSE-MIT`,
  `ipir/vendor/LICENSE-APACHE`).
