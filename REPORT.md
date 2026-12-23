# Report: a table's four operations at 1 million and 10 million values

Written by `bench/summary.ts` from the result files named at the end; every figure is a median measured by `./bench.sh --report` on that machine. A cell without a figure says why: `not run`, `does not fit` (the GPU's memory ran out), `failed`, `no code`, `no GPU code`.

## 1. Definitions

- **Value**: one shielded output's read record, 98 bytes (49 cells of 2 bytes).
- **Matrix**: the table of all values, rows × columns of cells. One fetch reads one row.
- **Column block**: 2,048 columns of a matrix, the unit that is computed again when data is added.
- **CPU M4**: the vendored crates with patch 0002. **WebGPU**: Deno's WebGPU, on Metal on the Mac and on Vulkan on the NVIDIA cards.
- **Rayon**: a server on the CPU alone, with no GPU. Its fetch is this benchmark's own, on a Rayon pool of every core: the design of the Metal and CUDA fetch, all the requests of a call in one pass over the matrix. A column block is built by the same code as the CPU column's (the vendored crates with patch 0002, which already run on Rayon), so its build and 1× update are that machine's CPU figures; the 6× update is built and installed while the same CPU answers.
- **Metal** and **CUDA**: this benchmark's own native kernels, the same design on both. A fetch answers all the requests of a call in one pass over the matrix and does the packing on the GPU; a column block is built on the GPU and installed into the matrix that answers.
- **CUDA, upstream's kernel**: the CUDA kernel of the IPIR+SP crates as it is. It does the first pass of a fetch for one request per call; the packing runs on that host's CPU. It has no code for a build or an update.

| Values | Matrix (rows × columns) | Column blocks | Cells | On the GPU, with the packing matrices | Request | Answer |
|---|---|---|---|---|---|---|
| 1M | 4,096 × 12,288 | 6 | 96 MiB | 288 MiB | 52.8 kB | 33.9 kB |
| 10M | 14,336 × 34,816 | 17 | 952 MiB | 1.5 GiB | 115.5 kB | 95.8 kB |

## 2. Build a whole matrix from scratch

At server start, when a matrix changes its number of rows, and when a matrix is added. Every column block's hint columns and packing matrix are computed from the cells.

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 622 ms | 622 ms | 2.37 s | 1.15 s | 78.1 ms\* | 305 ms | 307 ms | 150 ms | 116 ms\* | 49.6 ms\* |
| 10M | 2.44 s | 2.44 s | 7.97 s | 4.08 s | 250 ms\* | 966 ms | 1.34 s | 487 ms | 443 ms\* | 174 ms\* |

The WebGPU figure is from the cells in host memory to a table that answers; the table built on the GPU answers 32 requests exactly as the CPU-built one.

\* Computing only, with native kernels: the blocks' hint columns and packing matrices are computed and compared with the CPU's, but nothing is installed into a matrix that answers and no calls are answered meanwhile: the native build from scratch is not joined to the native fetch.

## 3. Update: data added to one column block

The cost is the same whether one value or many were added, as long as they fall in one column block.

**1×: one column block of the matrix computed again**

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 101 ms | 101 ms | 382 ms | 177 ms | 28.4 ms | 61.5 ms | 59.3 ms | 41.0 ms | 41.8 ms | 21.9 ms |
| 10M | 121 ms | 121 ms | 500 ms | 235 ms | 30.9 ms | 66.9 ms | 71.1 ms | 44.1 ms | 52.4 ms | 24.6 ms |

**6×: one chain block, a column block in each of the six matrices**, while the GPU answers 2 calls a second: the time, and its share of the 6 s between blocks.

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 544 ms (9.1 %) | 567 ms (9.4 %) | 2.19 s (36.5 %) | 959 ms (16.0 %) | 95.6 ms (1.6 %) | 266 ms (4.4 %) | 252 ms (4.2 %) | 326 ms (5.4 %) | 113 ms (1.9 %) | 34.4 ms (0.6 %) |
| 10M | 627 ms (10.4 %) | 953 ms (15.9 %) | 3.90 s (65.0 %) | 1.89 s (31.5 %) † | 156 ms (2.6 %) | 264 ms (4.4 %) | does not fit; 268 ms (4.5 %) at 8M | 326 ms (5.4 %) | does not fit; 142 ms (2.4 %) at 5M | 58.9 ms (1.0 %) † |

† RTX 40: measured on 2026-11-27 and 2026-12-14, with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them.

The CPU column computes the six blocks on a low-priority pool of half the cores and writes them to the GPU that answers. The Rayon column computes them on the same pool and installs them into matrices that the CPU itself answers from, with no GPU. The WebGPU, Metal and CUDA columns compute them on the GPU that answers and install them into its matrices.

\* Computing only, with native kernels: the blocks' hint columns and packing matrices are computed and compared with the CPU's, but nothing is installed into a matrix that answers and no calls are answered meanwhile: the native build from scratch is not joined to the native fetch.

**A few cells changed, on the CPU alone.** The rows above compute a column block from all its cells. A chain block changes a few of them. The Rayon server can keep the exact hints of one column block per table (32 MiB): when that block changes, it compares the new cells with the published ones and changes only the hints of the columns that differ, then compiles the packing whole from the hints, as before. It can also put the compiled matrix into the table as the compiler leaves it, with no conversion. Every result was compared with today's: the cells, every word of the matrix, the hints, and the answers.

One column block of the read matrix with one value (49 cells of a row) changed, nothing else running. From the new cells in memory to the block published:

| CPU | Values | Today | Hints kept | Matrix handed over | Both | Both, faster by |
|---|---|---|---|---|---|---|
| Ryzen 7 7700X | 1M | 235 ms | 205 ms | 174 ms | 143 ms | 1.64× |
| Ryzen 7 7700X | 10M | 317 ms | 244 ms | 239 ms | 166 ms | 1.91× |

Other changes to the same block, today → both. A row: one row across the block's 2,048 columns. Every cell: each column has more changed cells than the crossover, so its hint is computed whole, as today. No hints kept: the first change to a block after another block's.

| CPU | Values | A row (2,048 cells) | Four values (49, 17, 32 and 16 cells) | Every cell | No hints kept |
|---|---|---|---|---|---|
| Ryzen 7 7700X | 1M | 240 ms → 147 ms | 236 ms → 140 ms | 244 ms → 169 ms | 237 ms → 172 ms |
| Ryzen 7 7700X | 10M | 307 ms → 171 ms | 310 ms → 164 ms | 309 ms → 245 ms | 302 ms → 239 ms |

One chain block that changes one value in each of the six matrices (49, 17, 16, 16, 32 and 16 cells), while the CPU answers 2 calls of 32 a second: the six updates on the low-priority pool of half the cores, the median of 30 chain blocks, and how many took more than 1 s.

| CPU | Values | Today | Both | Faster by | Over 1 s, today | Over 1 s, both | Fetch 32 meanwhile, today → both |
|---|---|---|---|---|---|---|---|
| Ryzen 7 7700X | 1M | 980 ms | 689 ms | 1.42× | 11 of 30 | 0 of 30 | 41.4 ms → 48.4 ms |
| Ryzen 7 7700X | 10M | 1.39 s | 917 ms | 1.51× | 30 of 30 | 2 of 30 | 168 ms → 181 ms |

The whole read matrix built from its cells to a table that answers, with each block's matrix converted (today) or handed over. The compiler is the same, so only the conversion is saved:

| CPU | Values | Today | Matrix handed over | Faster by |
|---|---|---|---|---|
| Ryzen 7 7700X | 1M | 1.63 s | 1.08 s | 1.51× |
| Ryzen 7 7700X | 10M | 5.59 s | 4.07 s | 1.37× |

The packing compiled from the hints is the larger part of an update and is not changed, which bounds the gain. The edits are synthetic. A fetch is not changed by any of this.

## 4. Fetch 1 value

One request: the wall time from the request's bytes to the answer's bytes.

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 | CUDA, upstream's kernel RTX 20 | CUDA, upstream's kernel RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 2.4 ms | 1.4 ms | 10.3 ms | 6.0 ms | 0.8 ms | 15.3 ms | 13.2 ms | 12.7 ms | 1.1 ms | 0.4 ms | 8.0 ms | 3.1 ms |
| 10M | 11.4 ms | 6.9 ms | 51.2 ms | 57.6 ms † | 3.4 ms | 18.3 ms | 18.5 ms | 14.5 ms † | 5.4 ms | 1.8 ms † | 25.5 ms | 20.8 ms † |

† RTX 40: measured on 2026-11-27 and 2026-12-14, with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them.

## 5. Fetch 32 values (one wallet call)

The call every wallet sends: 32 requests, padded so that the server cannot tell how many it needed.

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 | CUDA, upstream's kernel RTX 20 | CUDA, upstream's kernel RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 77.0 ms | 20.5 ms | 131 ms | 37.8 ms | 7.3 ms | 25.2 ms | 25.8 ms | 15.4 ms | 7.9 ms | 1.5 ms | 258 ms | 100 ms |
| 10M | 382 ms | 140 ms | 806 ms | 233 ms † | 37.8 ms | 72.5 ms | 81.9 ms | 25.9 ms † | 30.3 ms | 6.8 ms † | 840 ms | 666 ms † |

† RTX 40: measured on 2026-11-27 and 2026-12-14, with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them.

The CPU column answers one request after another, each reading the whole matrix from memory. The Rayon column answers the 32 requests in one pass: a tile of the matrix stays in the CPU's cache while it is multiplied by each request, so the matrix is read from memory once per call.

The Metal and CUDA cells answer the 32 requests in one pass over the matrix, with the packing on the GPU. Upstream's kernel does the first pass one request at a time and leaves the packing to that NVIDIA host's CPU, so its call of 32 costs about 32 calls of 1. Every Rayon, WebGPU, Metal and CUDA answer equals the CPU's, byte for byte.

CPU AVX did not improve a fetch at these sizes where that was measured, because the PIR matrices are much larger than the CPU's cache: 96 MiB of cells at 1M and 952 MiB at 10M, against 32 MiB of cache on the Ryzen 7 7700X of the RTX 40 host, the one machine here with AVX-512 VNNI. Measured there on 2026-11-30 for one request: with 4 or more threads the first pass over cells laid out for AVX-512 VNNI took as long as over plain columns (3.8 against 3.2 ms at 1M, 39.2 against 39.2 ms at 10M), because either way the time went to reading the matrix from memory, at 26 to 31 GB/s. That host's memory has been about twice as fast since 2026-12-17 (section 8), and this comparison was not repeated, so it may no longer hold there. The figures are in [docs/other-results.md](docs/other-results.md#the-cpu-first-pass-scanning-columns-against-re-tiled-cells).

## 6. Answers per second

The calls a matrix answers per second when calls arrive without a pause: each caller sends its next call as soon as its last one is answered, for 3 seconds, with 1, 2, 4, 8 and 16 callers. A cell is the highest rate found; section 8 gives the number of callers that reached it. For calls of 32 it also gives the values per second (calls × 32). Upstream's CUDA kernel takes one request at a time, so it has one caller.

**Calls of 1 per second**

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 | CUDA, upstream's kernel RTX 20 | CUDA, upstream's kernel RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 428 | 790 | 102 | 169 | 1292 | 546 | 416 | 858 | 953 | 2704 | 124 | 312 |
| 10M | 90.9 | 124 | 20.1 | 19.1 † | 286 | 228 | 158 | 407 † | 190 | 561 † | 37.7 | 47.6 † |

**Calls of 32 per second**

| Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 | CUDA, upstream's kernel RTX 20 | CUDA, upstream's kernel RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1M | 12.6 (403 values) | 43.4 (1,389 values) | 8.0 (255 values) | 26.7 (856 values) | 145 (4,628 values) | 71.5 (2,288 values) | 63.5 (2,034 values) | 248 (7,931 values) | 147 (4,699 values) | 799 (25,573 values) | 3.9 (123 values) | 9.9 (317 values) |
| 10M | 2.6 (83 values) | 6.2 (198 values) | 1.3 (40 values) | 4.3 (137 values) † | 26.6 (852 values) | 16.8 (537 values) | 13.3 (425 values) | 67.9 (2,172 values) † | 27.0 (864 values) | 160 (5,111 values) † | 1.2 (38 values) | 1.5 (48 values) † |

† RTX 40: measured on 2026-11-27 and 2026-12-14, with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them.

## 7. Memory: what fits on each GPU

What the WebGPU path's buffers hold on the GPU, at most, during each operation (the same on every machine). The Metal and CUDA paths' memory is in section 8.

| Values | To answer (six matrices) | To answer and update (and one chain block being computed) | To build the matrix from scratch (alone on the card) | To re-dimension the matrix while it serves (old and new together) |
|---|---|---|---|---|
| 1M | 1.5 GiB | 2.4 GiB | 897 MiB | 1.2 GiB |
| 10M | 3.8 GiB | 4.8 GiB | 2.2 GiB | 3.8 GiB |

| Values | Operation | M4 | RTX 20 | RTX 40 |
|---|---|---|---|---|
| 1M | Answer | fits | fits | fits |
| 1M | Answer and update | fits | fits | fits |
| 1M | Build from scratch | fits | fits | fits |
| 1M | Re-dimension while serving | fits | fits | fits |
| 10M | Answer | fits | fits | fits |
| 10M | Answer and update | fits | does not fit; largest is 8M | fits |
| 10M | Build from scratch | fits | fits | fits |
| 10M | Re-dimension while serving | fits | fits | fits |

## 8. Detail and conditions

**M4** (Apple M4 Max), `results/m4-max-2026-12-03-report.json`, 2026-11-26:

- Load average (1 min) at the start: 7.8, at the end: 3.4.
- The machine was in use during the run: load average 8 at the start and 3 at the end. The Rayon steps were measured on 2026-12-03 with a load average of 4. In the Rayon 6× update at 1M one chain block of the 30 took 4.3 s; a second run of that step the same day had none over 802 ms (p50 621 ms).
- Measured again on 2026-11-27: fetch (1M, 10M); load average 5.9 at its start.
- Measured again on 2026-11-27: fetch, update6metal (1M, 10M); load average 7.9 at its start.
- Measured again on 2026-12-03: fetchrayon, update6rayon (1M, 10M); load average 3.8 at its start.
- 1M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 1 call(s) of 32, 1 equal to the CPU's, in 142 ms (p50); fetch 32 while an update runs 196 ms, against 41.2 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 146 ms, and 181 ms with the GPU idle for 6 s before; the native Metal build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 53.1 ms, and 98.8 ms after 6 s of idle; Metal fetch 32: 6.4 ms on the device (first pass 2.6 ms, packing 3.6 ms), and on the host 0.3 ms to read and copy the requests in and 0.2 ms to write the answers, the SHA-256 of the requests (0.5 ms) running while the device works; Metal: the matrix holds 288 MiB on the device and a call's buffers 106 MiB; one changed column block is written from the host in 1.6 ms, and installed from the block build's buffers in 0.6 ms; Metal 6× update: 80.9 ms to build the six blocks and 14.7 ms to install them; fetch 32 while it runs 19.0 ms, against 14.1 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 4.1 GiB on the device; Rayon fetch 32 (16 threads, neon): first pass 9.2 ms, packing 10.5 ms, and 0.2 ms to read the requests and 0.2 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 288 MiB in memory and a call's buffers 7 MiB; one changed column block is copied in in 1.9 ms, or installed without a copy; Rayon 6× update: 502 ms to build the six blocks on 8 low-priority threads and 61.5 ms to install them; fetch 32 while it runs 35.9 ms, against 23.6 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 1; the six matrices hold 1.5 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 8 and 2, Rayon 2 and 2, WebGPU 8 and 2, Metal 4 and 2; WebGPU fetch 32: 10.2 ms on the device.
- 10M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 4 call(s) of 32, 4 equal to the CPU's, in 235 ms (p50); fetch 32 while an update runs 268 ms, against 67.7 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 155 ms, and 199 ms with the GPU idle for 6 s before; the native Metal build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 60.7 ms, and 114 ms after 6 s of idle; Metal fetch 32: 36.6 ms on the device (first pass 26.0 ms, packing 10.4 ms), and on the host 0.5 ms to read and copy the requests in and 0.3 ms to write the answers, the SHA-256 of the requests (1.1 ms) running while the device works; Metal: the matrix holds 1.5 GiB on the device and a call's buffers 130 MiB; one changed column block is written from the host in 2.4 ms, and installed from the block build's buffers in 1.1 ms; Metal 6× update: 118 ms to build the six blocks and 31.1 ms to install them; fetch 32 while it runs 119 ms, against 26.7 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 6.6 GiB on the device; Rayon fetch 32 (16 threads, neon): first pass 104 ms, packing 34.2 ms, and 0.4 ms to read the requests and 0.4 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 1.5 GiB in memory and a call's buffers 17 MiB; one changed column block is copied in in 5.9 ms, or installed without a copy; Rayon 6× update: 836 ms to build the six blocks on 8 low-priority threads and 122 ms to install them; fetch 32 while it runs 119 ms, against 79.5 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 8; the six matrices hold 3.8 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 4 and 16, Rayon 1 and 16, WebGPU 16 and 8, Metal 2 and 2; WebGPU fetch 32: 54.0 ms on the device.

**RTX 20** (RTX 2060 + Ryzen 7 2700X), `results/pop-os-2026-12-03-report.json`, 2026-11-26:

- GPU memory in use by others at the start: 530 MiB of 6.0 GiB. Load average (1 min) at the start: 2.8, at the end: 10.6.
- The Rayon steps were measured on 2026-12-03 while this host also served a Preprod UmbraDB: load average 1.9 before the benchmark's own work (the 12.8 at the steps' start is this benchmark's tiling sweep, which had just ended).
- Measured again on 2026-11-27: fetch, update6cuda (1M, 10M); load average 7.4 at its start, 362 MiB of the GPU's memory in use by others.
- Measured again on 2026-12-03: fetchrayon, update6rayon (1M, 10M); load average 12.8 at its start, 2.4 GiB of the GPU's memory in use by others.
- 1M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 1 call(s) of 32, 1 equal to the CPU's, in 133 ms (p50); fetch 32 while an update runs 327 ms, against 27.8 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 115 ms, and 481 ms with the GPU idle for 6 s before; the native CUDA build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 84.7 ms, and 101 ms after 6 s of idle; CUDA fetch 32: 6.4 ms on the device (first pass 2.9 ms, packing 3.2 ms), and on the host 0.7 ms to read and copy the requests in and 0.4 ms to write the answers, the SHA-256 of the requests (0.2 ms) running while the device works; CUDA: the matrix holds 288 MiB on the device and a call's buffers 106 MiB; one changed column block is written from the host in 7.0 ms, and installed from the block build's buffers in 1.7 ms; CUDA 6× update: 103 ms to build the six blocks and 9.4 ms to install them; fetch 32 while it runs 11.6 ms, against 5.3 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 3.7 GiB on the device; Rayon fetch 32 (16 threads, avx2): first pass 64.4 ms, packing 65.1 ms, and 0.3 ms to read the requests and 0.2 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 288 MiB in memory and a call's buffers 7 MiB; one changed column block is copied in in 30.1 ms, or installed without a copy; Rayon 6× update: 1.98 s to build the six blocks on 8 low-priority threads and 190 ms to install them; fetch 32 while it runs 157 ms, against 82.6 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 30; the six matrices hold 1.5 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 16 and 8, Rayon 4 and 4, WebGPU 16 and 2, CUDA 2 and 2; upstream's CUDA kernel, fetch 32: first pass 17.9 ms on the device, packing 223 ms on the CPU; WebGPU fetch 32: 10.6 ms on the device.
- 10M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 4 call(s) of 32, 4 equal to the CPU's, in 177 ms (p50); fetch 32 while an update runs 361 ms, against 55.4 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 148 ms, and 423 ms with the GPU idle for 6 s before; the native CUDA build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 106 ms, and 128 ms after 6 s of idle; CUDA fetch 32: 27.4 ms on the device (first pass 20.3 ms, packing 6.8 ms), and on the host 1.5 ms to read and copy the requests in and 0.8 ms to write the answers, the SHA-256 of the requests (0.4 ms) running while the device works; CUDA: the matrix holds 1.5 GiB on the device and a call's buffers 130 MiB; one changed column block is written from the host in 16.1 ms, and installed from the block build's buffers in 7.0 ms; CUDA 6× update (at 5M): 130 ms to build the six blocks and 12.2 ms to install them; fetch 32 while it runs 32.2 ms, against 13.9 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 5.1 GiB on the device; Rayon fetch 32 (16 threads, avx2): first pass 626 ms, packing 179 ms, and 0.5 ms to read the requests and 0.5 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 1.5 GiB in memory and a call's buffers 17 MiB; one changed column block is copied in in 55.1 ms, or installed without a copy; Rayon 6× update: 3.36 s to build the six blocks on 8 low-priority threads and 452 ms to install them; fetch 32 while it runs 1.04 s, against 578 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 30; the six matrices hold 3.8 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 8 and 16, Rayon 16 and 1, WebGPU 4 and 4, CUDA 2 and 8; upstream's CUDA kernel, fetch 32: first pass 196 ms on the device, packing 607 ms on the CPU; WebGPU fetch 32: 63.9 ms on the device.

**RTX 40** (RTX 4090 + Ryzen 7 7700X), `results/rtx4090-2026-12-23-report.json`, 2026-12-23:

- GPU memory in use by others at the start: 792 MiB of 24.0 GiB. Load average (1 min) at the start: 2.7, at the end: 15.3.
- This host's memory changed when it was restarted on 2026-12-17: in the first pass of one request at 1M it is read at 62 GB/s, against 28 GB/s on 2026-12-14. The reason is unknown. All steps were measured again on 2026-12-23, and those shown are from a quiet host: other users' processes used 2 % of one core (median). The load average at the start is this benchmark's own build, and the one at the end is from other work on this shared host, which disturbed three steps at 10M.
- † Kept from `results/rtx4090-2026-12-14-report.json` at 10M: update6cuda (2026-11-27), fetch (2026-11-27), update6rayon (2026-12-14), fetchrayon (2026-12-14), with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them. What this section says about them at 10M is from then too.
- 1M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 1 call(s) of 32, 1 equal to the CPU's, in 43.7 ms (p50); fetch 32 while an update runs 246 ms, against 23.9 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 50.0 ms, and 304 ms with the GPU idle for 6 s before; the native CUDA build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 29.8 ms, and 31.6 ms after 6 s of idle; CUDA fetch 32: 1.0 ms on the device (first pass 0.4 ms, packing 0.5 ms), and on the host 0.2 ms to read and copy the requests in and 0.1 ms to write the answers, the SHA-256 of the requests (0.1 ms) running while the device works; CUDA: the matrix holds 288 MiB on the device and a call's buffers 106 MiB; one changed column block is written from the host in 3.1 ms, and installed from the block build's buffers in 0.5 ms; CUDA 6× update: 31.9 ms to build the six blocks and 2.5 ms to install them; fetch 32 while it runs 4.4 ms, against 1.7 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 3.7 GiB on the device; Rayon fetch 32 (16 threads, avx512): first pass 17.9 ms, packing 19.6 ms, and 0.1 ms to read the requests and 0.1 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 258 MiB in memory and a call's buffers 7 MiB; one changed column block is copied in in 18.1 ms, or installed without a copy; Rayon 6× update: 855 ms to build the six blocks on 8 low-priority threads and 111 ms to install them; fetch 32 while it runs 44.0 ms, against 25.8 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 6; the six matrices hold 1.4 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 4 and 16, Rayon 8 and 8, WebGPU 16 and 16, CUDA 2 and 2; upstream's CUDA kernel, fetch 32: first pass 3.6 ms on the device, packing 86.3 ms on the CPU; WebGPU fetch 32: 2.1 ms on the device.
- 10M: the GPU-built matrix answers as the CPU-built one (32 of 32); during the re-dimension the old matrix answered 1 call(s) of 32, 1 equal to the CPU's, in 75.9 ms (p50); fetch 32 while an update runs 326 ms, against 35.0 ms otherwise; no block of 30 over 1 s: yes; the six blocks computed alone on the GPU 65.1 ms, and 298 ms with the GPU idle for 6 s before; the native CUDA build's output equals the CPU's in 3 of 3 blocks; its six blocks alone 37.3 ms, and 39.2 ms after 6 s of idle; CUDA fetch 32: 5.2 ms on the device (first pass 3.8 ms, packing 1.2 ms), and on the host 0.7 ms to read and copy the requests in and 0.3 ms to write the answers, the SHA-256 of the requests (0.1 ms) running while the device works; CUDA: the matrix holds 1.5 GiB on the device and a call's buffers 130 MiB; one changed column block is written from the host in 12.0 ms, and installed from the block build's buffers in 1.0 ms; CUDA 6× update: 54.9 ms to build the six blocks and 4.0 ms to install them; fetch 32 while it runs 26.4 ms, against 4.4 ms otherwise; no block of 30 over 1 s: yes; the six matrices, the calls' buffers and the build hold 6.2 GiB on the device; Rayon fetch 32 (16 threads, avx512): first pass 179 ms, packing 53.2 ms, and 0.4 ms to read the requests and 0.3 ms to write the answers, the SHA-256 of the requests running beside the passes; Rayon: the matrix holds 1.4 GiB in memory and a call's buffers 17 MiB; one changed column block is copied in in 50.0 ms, or installed without a copy; Rayon 6× update: 1.69 s to build the six blocks on 8 low-priority threads and 189 ms to install them; fetch 32 while it runs 173 ms, against 110 ms otherwise (round robin over the six matrices); no block of 30 over 1 s: no, 30; the six matrices hold 3.6 GiB in memory; callers at the highest rate of answers per second, for calls of 1 and of 32: the CPU 16 and 16, Rayon 16 and 1, WebGPU 16 and 8, CUDA 4 and 2; upstream's CUDA kernel, fetch 32: first pass 34.0 ms on the device, packing 608 ms on the CPU; WebGPU fetch 32: 11.2 ms on the device.

The WebGPU wall time of a fetch has about 12 ms that do not depend on the call (submitting the work and reading the answer back in this harness). A GPU left idle for the 6 s between blocks computes an update more slowly than one that just worked.
