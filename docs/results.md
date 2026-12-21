# Results, read

What the figures of the README's table show, operation by operation. Every table, with its definitions, is in
[`REPORT.md`](../REPORT.md).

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
  chain block with or without a GPU to answer, and at 10M on the 2700X, when the CPU answers too, over the 3 s ceiling
  in every one.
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
  repository's ([`REPORT.md`](../REPORT.md), section 5).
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
  that answers in the same run, so those six cells stay "computing only".

**Full standard results:** [`REPORT.md`](../REPORT.md): each table with its definitions, the GPU memory every operation
needs, what fits on each GPU, and each run's conditions.

**Other results:**

- [docs/other-results.md](other-results.md): the full runs. 16 table shapes, the six tables at the chain's
  current size, the CPU compile with and without patch 0002, the memory of a 6 GB card size by size, and upstream's
  CUDA kernel against WebGPU at five shapes.
- [`results/`](../results/): every run's data (`.json`), its summary (`.md`), and the notes on each NVIDIA host
  ([`pop-os-notes.md`](../results/pop-os-notes.md), [`rtx4090-notes.md`](../results/rtx4090-notes.md)).
- [`site/`](../site/): the full runs in the form the overview page reads (https://umbradb-private-sync.pages.dev/).
- [docs/verification.md](verification.md): which parts ran on which machine, and what has not run.
