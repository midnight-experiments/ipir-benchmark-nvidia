# What was checked, and where

Which parts of the benchmark ran on which machine, and what has not run. The step numbers are those of
[full-run.md](full-run.md).

The backends, patch 0002's two builds and the site export were added and run on macOS (Apple M4 Max, 16 cores,
48 GB, macOS 15.7.3, Deno 2.7.5, Rust 1.92.0). The full GPU run is `results/m4-max-2026-11-25-metal.json` (78 min).
The CPU backend ran only as `--quick`: there, the CPU's answers equal the GPU's byte for byte at 2048 × 2048,
2048 × 4096 and 4096 × 8192. The full CPU run has not been made. Resizable BAR detection was checked against the
`nvidia-smi -q -d MEMORY` output of the RTX 2060 (BAR1 256 MiB, framebuffer 6144 MiB: `nvidia-no-bar`).

The GPU build of the blocks (step 2b) was written against an RTX 2060 through Vulkan (the desktop of
`results/pop-os-notes.md`, with the Vulkan layer): 12 of 12 digests equal the CPU's at 2,048 to 32,768 rows and seeds
1 to 3, and 12 of 12 for the two six-table sets; each stage's output was also compared with the CPU's on its own
(hint masks, slots before and after the chains, digits, matrix). `./bench.sh --quick` ran there from start to end,
which is the first run of the backends' code on Linux. It was then run on an RTX 4090 with resizable BAR
(`results/rtx4090-notes.md`): the backend is detected as `nvidia`, the Vulkan layer is not needed, 24 of 24 blocks
equal the CPU's, and `./bench.sh --skip-quick --budget-sets today` ran from start to end. On macOS (Metal, M4 Max) it ran
on 2026-11-26: 24 of 24 blocks equal the CPU's, and the block budget ran at both shape sets.

A full run with the GPU build was then made on each of the two NVIDIA hosts ([other-results.md](other-results.md)).

Not run yet: the full run's block budget at the 10-million-output shapes with the blocks built on an NVIDIA GPU (it
needs more than the 6 GB of the RTX 2060, where it was measured at 8 million outputs instead, and the RTX 4090's
memory was held by another user during its full run; on the M4 Max it ran), and the container check in `setup.sh`.
The report run of 2026-11-27 on the RTX 4090, with the card free, did measure it at 2 calls a second
([REPORT.md](../REPORT.md), section 3). Checked on macOS without a benchmark run:
`bench/check-run.ts` and the export against the committed Metal run and against copies of it renamed to `nvidia`,
`nvidia-no-bar` and `nvidia-unknown-bar`; resizable BAR detection against `nvidia-smi -q -d MEMORY` reports with
BAR1 above the framebuffer, at 256 MiB, and absent; and `bench.sh`'s order of steps, with stand-ins for `setup.sh`,
`run-all.sh` and the GPU tools (the layer loaded and not, a failed quick check, a stopped run, the CPU options).
The first `./bench.sh --quick` on a Linux host is the check of the rest.

## The CUDA fetch (2026-11-27)

`cuda_fetch_native` (this repository's CUDA fetch: the first pass for all the requests of a call, the packing and the
rounding on the GPU) checks itself before any timing, and ends with exit code 1 on a difference. On the RTX 2060 and
on the RTX 4090, at 2048 × 2048, 4,096 × 12,288 (1M) and 14,336 × 34,816 (10M), with the CUDA 13 bindings:

- The answers to a call of 32 and to a call of 1 equal `NativeServer::respond`'s, byte for byte, and the dump that
  `cpu_fetch` wrote for the same table.
- The first pass alone and the packing product alone, unrounded, equal upstream's `PreparedU16Query::dot` and
  `NativePreprocessed::prepare_pack`, for all 32 requests. The requests' words for this comparison are read by a
  second, bit-by-bit reader, apart from the fetch's own.
- After `write_block` of a changed column block (new cells, and the matrix the CPU compiled for them), the answers
  equal those of a table built whole on the CPU with those cells. After the first block is written back, they equal
  the first answers again.
- The same changed block built on the device by the CUDA block build and installed from its buffers gives those
  answers too.
- Every layout the sweep tries (`--sweep`: 153 of the first pass, 255 of the packing, 16 for a call of 1) gives the
  CPU's answers, on both cards.
- A table that does not fit ends with `"doesNotFit":true` and the driver's error, not a crash: seen on the RTX 2060
  with six tables above 5 million values (`cuda_budget`).

`cuda_budget` (a chain block built and installed while six tables answer) does not compare answers: its tables are
synthetic. The report's calls-per-second measure compares one answer made through the split calls
(`FetchShape::prepare`, `CudaFetch::run`, `FetchShape::answers`) with the CPU's before it counts.

Not checked: the CUDA 12 bindings. `cuda_fetch_native`, `cuda_budget` and `cuda_fetch` compile with
`--features cuda-12`, but neither host has CUDA 12's NVRTC to run them (with CUDA 13's they stop at
`undefined symbol: nvrtcGetNVVM`, as upstream's kernel does).

## The Rayon fetch (2026-12-03)

`rayon_fetch` (`ipir/bench/src/rayon_fetch.rs`: this repository's fetch on the CPU alone, on a Rayon pool) checks
itself before any timing, and ends with exit code 1 on a difference. On the M4 Max (NEON), at 2048 × 4096,
4,096 × 12,288 (1M) and 14,336 × 34,816 (10M):

- The answers to a call of 32, of 1 and of 5 equal `NativeServer::respond`'s, byte for byte.
- The first pass alone and the packing product alone, unrounded, equal upstream's `PreparedU16Query::dot` and
  `NativePreprocessed::prepare_pack`, for all 32 requests. The requests' words for this comparison are read by a
  second, bit-by-bit reader, apart from the fetch's own.
- After `write_block` of a changed column block (new cells, and the matrix the CPU compiled for them), the answers
  equal those of a table built whole by upstream with those cells. After the first block is installed back from
  buffers handed over (`install_block`), they equal the first answers again.
- Every tiling the sweep tries (`--sweep`: 30 of the first pass and 30 of the packing at 1M, 36 and 30 at 10M) gives
  upstream's answers.

The x86-64 build was run on the same Mac under Rosetta, at 2048 × 4096 and 1M: the same checks pass with the kernel
compiled for SSE2 and for AVX2 (`IPIR_RAYON_SIMD=force-avx2`, because Rosetta runs AVX2 without reporting it). Its
times there say nothing about an x86-64 CPU.

On the two NVIDIA hosts' CPUs (2026-12-03), at 1M and 10M, the same checks pass, and every tiling of the sweep gives
upstream's answers:

- Ryzen 7 7700X (RTX 40 host): the kernel compiled for AVX-512, its first run on a CPU that has it.
- Ryzen 7 2700X (RTX 20 host): the kernel compiled for AVX2, and at 1M also the one compiled for SSE2
  (`IPIR_RAYON_SIMD=baseline`), which takes twice as long for a call of 32 (247 against 124 ms).

The tiling's defaults (`band=16,seg=2048,pband=16,pseg=0`) are the M4's best. On the two Ryzen CPUs the tiling changes
less than the other load on those hosts does: the recorded runs, with the defaults, were faster than the sweep's best
tiling in three of the four cases and 6 % slower in the fourth (the 2700X at 1M). The recorded runs use the defaults
on all three machines. On another CPU, `rayon_fetch <rows> <cols> --sweep` reports its `best`, a value
for `IPIR_RAYON_FETCH`.

A call of 1 on the Ryzen CPUs is bound by memory speed in both paths: it reads the matrix once, at 22 to 30 GB/s.
Timed back to back under the same load on the 7700X, the Rayon fetch 1 took 12.3 and 12.8 ms at 1M against the CPU
path's 11.7 and 12.6 ms, and 73.0 and 65.9 ms at 10M against 61.9 and 62.4 ms. Its packing pass is the slower part
(8.2 against 7.1 ms at 1M): the CPU path stores the packing matrix in 27 bits a word on that CPU (`packed27`), this
path in 32. A kernel that reads the 27-bit storage was not written then; it is now (`pack=direct`, below).

### The compiled matrices bit-packed (2026-12-14)

`rayon_fetch` keeps a block's compiled matrix as upstream's `NativeServer` keeps it on the same CPU: bit-packed at 27
bits an entry on x86-64 with AVX-512 VBMI, 32-bit words elsewhere (`matrix=27` or `matrix=32` in `IPIR_RAYON_FETCH`
chooses). A packed matrix is unpacked a tile of 16 rows at a time into a buffer of the thread's, 256 KiB, and
multiplied from there by each request, so the table holds no second copy: 258 MiB against 288 at 1M, and 1,411 against
1,496 at 10M.

- With `matrix=27` every check above passes on the M4 Max (2048 × 4096, 1M, 10M) and on the Ryzen 7 7700X (2048 × 4096,
  1M, 10M), as with `matrix=32`.
- Timed back to back on the 7700X, twice, while other users' processes used as much CPU as 1 to 17 threads (the machine has 16)
  (`results/rtx4090-2026-12-14-rayon-matrix.json`), the two storages take the same time within the spread between the
  two rounds. A call of 32 at 1M: 43.8 and 47.4 ms packed, 45.3 and 40.6 ms as 32-bit words; at 10M: 294 and 242 ms
  packed, 274 and 252 ms as words. A call of 1 at 1M: 12.1 and 11.7 ms packed, 12.5 and 12.0 ms as words (the CPU
  path: 12.6 and 11.1 ms); at 10M: 69.0 and 62.1 ms packed, 74.5 and 67.2 ms as words (the CPU path: 68.3 and
  63.7 ms). So the Rayon fetch of 1 is no longer slower than the CPU path on this CPU.
- Copying one changed column block in takes longer packed, because the copy packs the matrix: 26 to 30 ms against 19
  to 21 ms at 1M, and 53 to 61 ms against 14 to 15 ms at 10M. A server that takes the matrix from upstream's compile
  has it packed already.
- The report's Rayon column for this machine was measured again that evening with the packed matrices, through the
  report's own two steps and with the host quiet at the start (load average 0.9):
  `results/rtx4090-2026-12-14-report.json`. Against the run of 2026-12-03 with 32-bit words: a call of 1 takes 10.1 ms
  at 1M (11.4 before) and 57.6 ms at 10M (63.4), a call of 32 takes 38.3 ms (39.0) and 233 ms (236), and the table
  holds 258 MiB (288) and 1,411 MiB (1,496).

### Reading the bit-packed matrices faster (2026-12-23)

On a CPU with AVX-512 VBMI the packing unpacks the matrices one entry at a time in a scalar loop: 17 million entries for
two column blocks, whatever the number of requests. A cloud VM showed that this can cost more than the rest of a small
call, while the runs of 2026-12-14 on the 7700X had shown nothing of it. `pack=` in `IPIR_RAYON_FETCH` now chooses how
the packing reads the matrices, and `rayon_fetch <rows> <cols> --ways all` compares the ways in one process, by turns:

| Way | How the packing reads the matrices |
|---|---|
| `one-pass` (`pack=tile`, the default) | one pass for the call, a tile unpacked one entry at a time |
| `cells-once` (`pack=each`) | by upstream's product on its packed matrix, one request after another; the cells are still read once |
| `unpack-8` (`pack=tile8`) | as `one-pass`, unpacked eight entries at a time with AVX-512 VBMI |
| `words` (`matrix=32`) | one pass on 32-bit words: 32 MiB a column block, not 27 |
| `direct` (`pack=direct`) | one pass on the packed entries where they are: eight go into a register and are multiplied by up to four requests |
| `upstream` | `NativeServer::respond`, one request after another |

Every way passes every check above, the call of 5 now also for the two unrounded sums, at 2,048 × 4,096, 10,240 × 4,096
and 1M on both machines, and at 10M on the 7700X. The answers of the timed calls are compared too, not those under load.

Processor time of a call at 10,240 × 4,096, in ms (medians; the wall times, the other shapes and the calls a second are in
[results/2026-12-23-packing-ways.md](../results/2026-12-23-packing-ways.md)):

| CPU | Requests | `one-pass` | `cells-once` | `unpack-8` | `words` | `direct` | `upstream` |
|---|---|---|---|---|---|---|---|
| Xeon 8581C (VM), 4 threads on 2 cores | 1 | 75.2 | 28.6 | 38.7 | 33.8 | 29.0 | 24.4 |
|  | 2 | 97.1 | 50.5 | 60.8 | 57.7 | 46.8 | 46.6 |
|  | 4 | 138 | 93.9 | 104 | 101 | 86.6 | 89.0 |
|  | 8 | 223 | 188 | 197 | 192 | 170 | 168 |
|  | 16 | 396 | 363 | 372 | 368 | 325 | 337 |
|  | 32 | 693 | 665 | 698 | 724 | 627 | 606 |
| 7700X, 4 threads kept on 2 cores | 1 | 32.7 | 14.7 | 18.7 | 17.2 | 14.8 | 9.3 |
|  | 2 | 41.9 | 25.3 | 28.5 | 27.1 | 22.6 | 18.5 |
|  | 4 | 60.6 | 46.1 | 47.9 | 46.4 | 38.4 | 37.0 |
|  | 8 | 98.6 | 87.3 | 86.8 | 85.6 | 72.2 | 74.1 |
|  | 16 | 176 | 169 | 165 | 163 | 140 | 147 |
|  | 32 | 328 | 334 | 320 | 319 | 274 | 295 |
| 7700X, 16 threads on 8 cores | 1 | 41.7 | 32.2 | 33.6 | 35.2 | 31.9 | 33.3 |
|  | 2 | 47.7 | 42.3 | 38.6 | 39.8 | 35.2 | 65.3 |
|  | 4 | 66.4 | 62.6 | 56.6 | 55.2 | 47.7 | 133 |
|  | 8 | 102 | 95.1 | 90.9 | 90.0 | 75.6 | 266 |
|  | 16 | 180 | 187 | 172 | 169 | 146 | 535 |
|  | 32 | 338 | 364 | 324 | 326 | 284 | 1079 |

- **`direct` takes the least time of the ways that read the cells once, on both CPUs.** From 2 requests on it is ahead at
  every shape, by up to 40 % of the next best; only for 2 requests at 1M and 10M on 16 threads is `unpack-8` as fast. For
  1 request it does the same work as `cells-once` and takes the same time; once, under load at 1M on 16 threads,
  `cells-once` answered 5 % more calls a second. It needs no other storage and no threshold.
- `cells-once` helps small calls only. It reads the matrices from memory once a request: on the 7700X with 16 threads it is
  slower than `one-pass` from 2 requests at 10M, from 4 at 1M and from 16 on the two smaller tables; with 4 threads on
  2 cores, at 32. On the VM it never takes more processor time, but at 10,240 × 4,096 with 32 requests its wall time was
  5 and 22 % longer in the two runs.
- `unpack-8` and `words` remove most of the cost of a small call, and stay behind `direct` but for that case.
- For a call of 1 with 4 threads kept on 2 cores, `upstream` takes less processor time than `direct`: 12 to 37 % less on the
  7700X, 4 to 16 % on the VM. The difference is the first pass, which upstream makes on re-tiled cells with AVX-512 VNNI.
  The packing takes the same time. With 16 threads the two are about equal for 1 request, and `upstream` takes about twice
  the time for 2.
- CPUs that keep 32-bit words are not changed: the default way of this program and of the one before it take the same
  time on the Ryzen 7 2700X and on the M4 Max, within the spread between runs
  (`results/2026-12-23-packing-default-unchanged.json`).

**Why the 7700X showed nothing on 2026-12-14.** Its memory was the limit then, and the unpacking was hidden in the wait
for it.

- In that day's file every sum of a call of 1 ran at 20 to 26 GB/s: the cells and the matrices, packed or as words. The
  packing at 1M took 7.5 ms, the time that memory needed to hand over the matrices.
- The unpacking of the 50 million entries of that table takes about 3.6 ms when 8 cores share it (0.58 ns an entry on one
  core), less than the wait. On the VM it takes about 37 ms (1.47 ns an entry, 2 cores), and its memory hands the matrices
  over in 6 ms. So the VM shows it: its packing takes 42 ms with `one-pass` and 6 ms with `direct`.
- The 7700X now reads the matrices at 58 to 69 GB/s, and there the cost shows too: a call of 1 at 1M takes 5.9 ms with
  `one-pass` and 4.5 with `direct` on 16 threads, and 19.6 against 6.5 on 4 threads kept on 2 cores.
- It is the machine that changed, not the program: the program of `main` packs that call in 4.2 ms now. Nor was it the
  other users' load: the evening run of 2026-12-14, with the host quiet at its start, took 10.1 ms for a call of 1 at 1M
  and 57.6 at 10M, against 5.9 and 29.5 now, while a call of 32, which the cores limit, took 38.3 and 233 ms then and 38.4
  and 231 now. The machine was restarted on 2026-12-17. What was changed in its memory is not known.

So what decides is not the kind of CPU but the time to unpack, shared by the cores, against the time of the memory.

- Tried, and not a proof: a second program that only reads memory, beside the measure, to bring the slower memory back.
  With four such threads `direct` still packed at 34 GB/s, not 23, and the difference between the ways stayed.
- The 7700X's figures in the report are from before 2026-12-17, with the slower memory. They are not measured again here.
- The default is not changed, so the report's Rayon columns still describe it.
- Not measured: 10M on the VM (it did not have the memory to spare), a CPU from AMD's server line, more than 16 threads,
  28-bit matrices (this profile makes none), load at 10M, and a table whose blocks are replaced while it answers.

### A few cells changed: the hints kept, the matrix handed over (2026-12-14)

`rayon_update` and `rayon_budget --edit … --update full|fast` (`ipir/bench/src/column_update.rs`) compile and publish
a changed column block on the CPU alone, today's way and with two changes that can each be turned off:

- **The hints kept.** A block's compile computes its exact hints (2,048 words modulo 2^54 for each of 2,048 columns)
  and compiles the packing from them. The table keeps the hints of one block, 32 MiB, bound to the block published
  (the same `Arc`). An update compares the new cells with the published ones column by column and adds, for each
  changed cell at row `g·2048 + k`, the difference times the query polynomial `g` rotated by `k` places, the part
  past the degree negated. A column with more than 32 changed cells is computed whole. The packing is compiled whole
  from the hints, as before.
- **The matrix handed over.** Patch 0005 hands the compiled matrix's storage out of upstream's block (32-bit words,
  or the bit-packed bytes on an AVX-512 host), and the table takes it as it is. Before, each entry was read back
  and written again.

What was checked, on the M4 Max (NEON, 32-bit words) and the Ryzen 7 7700X (AVX-512, bit-packed matrices), at
4,096 × 4,096 and again inside every timed run at 1M and 10M:

- After each update the table equals a table updated today's way: its cells, every word of the matrix, both masks,
  and the answers to calls of 1, 5 and 32. The kept hints equal the hints computed from the cells.
- The cases: a first write; another block (the hints kept are one block's, so it is compiled whole and its hints
  replace them); no change; cells at 0 and 65,535 and at both ends of a column; a row; a column with every cell
  changed; every cell of the block; a change undone, which gives the first hints back; today's update and a block
  put in place directly, which both drop the kept hints; an update that fails, then tried again; two writers of one
  block, where the one that comes late is turned away and changes nothing; writers that race while a reader answers.
- The crossover of 32 is from a measurement (`rayon_update --sweep`): changing a hint in place costs about the same
  per changed cell at every size, and a column computed whole grows with the rows. On the 7700X they meet near 128
  changed cells a column at 2,048 rows and near 512 at 14,336; on the M4 Max, loaded, near 64 and 256.
- Reversing patches 0003 and 0002 for the stock build still applies with 0005 in place.

Measured on the 7700X through the report's steps `updaterayon` and `update6rayonedit`
(`results/rtx4090-2026-12-14-report.json`; load average 2.5 at the start, another user's two processes at 100 % of a
core each throughout). One column block with 49 cells changed, 12 updates a path, medians:

| | Today | Hints kept | Matrix handed over | Both |
|---|---|---|---|---|
| 1M, whole update | 332 ms | 301 ms | 259 ms | 227 ms |
| 1M: hints, packing, put in place | 31.4, 227, 73.2 ms | 1.7, 226, 72.3 ms | 31.4, 226, 0.1 ms | 1.8, 223, 0.0 ms |
| 10M, whole update | 451 ms | 361 ms | 368 ms | 275 ms |
| 10M: hints, packing, put in place | 97.6, 239, 86.3 ms | 5.1, 241, 87.3 ms | 97.8, 241, 0.1 ms | 5.4, 240, 0.0 ms |

- The packing is 220 to 240 ms of every path and is not changed: an update cannot be faster than that on this CPU.
- Six tables changed by one chain block while the CPU answers, 30 chain blocks a path: 1.67 s today against 1.20 s
  at 1M, and 2.02 s against 1.67 s at 10M. Every chain block took more than the 1 s goal in both paths: six
  packings on half the cores at low priority take 1.2 to 1.5 s by themselves.
- A table's build with the matrices handed over: 2.19 s against 1.59 s at 1M and 7.01 s against 5.46 s at 10M (4
  builds a path).
- Not measured: the M4 Max and the Ryzen 7 2700X. The M4 Max was loaded by other work throughout (load average 17
  to 85), so only the checks were run there. A fetch is not changed by this, and its figures in the report are the
  earlier runs'.

Not checked: an update on any x86-64 CPU from Intel (the fetch was, on 2026-12-23), and a machine with more than one
memory node.

`rayon_budget` (a chain block built and installed while six tables answer) does not compare answers: its tables are
synthetic. A call reads one snapshot of the table's blocks, so a block installed during a call is seen by that call
whole or not at all.

## The native Metal fetch (2026-11-27)

`metal_fetch` (`metal/src/fetch.rs`, `metal/shaders/fetch.metal`) is the CUDA fetch ported to Metal, with the same
host code for reading requests and writing answers (`ipir/bench/src/fetch_host.rs`) and the same checks before any
timing. On the M4 Max, at 2048 × 2048, 4,096 × 12,288 (1M) and 14,336 × 34,816 (10M):

- The answers to a call of 32 and to a call of 1 equal `NativeServer::respond`'s, byte for byte.
- The first pass alone and the packing product alone, unrounded, equal upstream's, for all 32 requests.
- A column block replaced from the host, written back, and built on the GPU by the Metal block build and installed
  from its buffers: the answers equal the CPU's each time.
- Every layout of the sweep (`--sweep`: 153 of the first pass, 85 of the packing, 16 for a call of 1) gives the CPU's
  answers. The layout changes the time by less than the run-to-run spread, so the defaults are kept.

Two arithmetic forms were measured on the Apple GPU. The first pass multiplies 16-bit cells, so it can do without a
32-bit high product (`mulhi`): three 32-bit products of 16-bit halves. That form is 27 % faster there (25.9 ms
against 35.4 ms for a call of 32 at 10M) and is the one kept. The packing multiplies 32-bit matrix entries; without
`mulhi` it needs five products and is slower (12.5 ms against 10.4 ms), so it keeps `mulhi`. The CUDA kernels were
not changed.

Not checked: a table of more than 32,768 rows (the Metal first pass adds a segment's rows in 32 bits; `MetalFetch`
refuses such a table), and memory running out (the M4 Max has 48 GB).

The M4's fetch step was measured again on 2026-11-27 for the calls per second, with the laptop in use (load average
6 at the start, 11 at the end): its CPU figures of that step are slower than on 2026-11-26 (fetch 32 at 10M: 427 ms,
against 363 ms).

Before the backends:

Developed and run on macOS (Apple M4 Max, Metal, Deno 2.7.5, Rust 1.92.0). There, the Rust programs build and run,
patch 0001's test passes, every Deno script type-checks and runs, `./run-all.sh --quick` completes, the 10-million
block-budget set runs, and the 32768×32768 shape and the skip logic work.

It has also run on Linux, on one desktop with an RTX 2060 (6 GB, driver 580.159.03, no resizable BAR) and a Ryzen 7
2700X. `results/pop-os-notes.md` has the details. There:

- `setup.sh`'s Deno download and `cargo fetch` work.
- Deno's WebGPU on Vulkan picks the NVIDIA GPU, not llvmpipe, and has timestamp queries. The adapter reports a
  `maxBufferSize` of 2^52, and the 2^30-byte chunks work.
- wgpu's memory-budget check refuses every buffer unless the Vulkan layer in `tools/hide-memory-budget-layer/` is
  loaded. With the layer, every shape up to 32768×32768 and the 10-million set fit in 6 GB, so how out-of-memory shows
  up on a 6 GB card is still not verified.
- The low-priority pool runs each thread at nice 19. On macOS the pool uses the utility QoS class instead.
- `bench/sysinfo.ts` records the CPU model, the RAM and the CPU governor as unknown, because Deno refuses reads of
  `/proc` and `/sys` without `--allow-all`.
