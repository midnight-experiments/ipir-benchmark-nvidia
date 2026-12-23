# What is measured

The operations, the sizes, the machines and the code paths: a combination is one of each.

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
| RTX 40 | GeForce RTX 4090, 24 GB, resizable BAR on | Ryzen 7 7700X | A shared host; other users' processes held 0.8 of the card's 24 GiB during the run of 2026-12-23. Its memory has been about twice as fast since 2026-12-17 |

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
a second, and a CPU backend ([docs/full-run.md](full-run.md)).
