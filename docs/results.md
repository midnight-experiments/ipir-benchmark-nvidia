# Results, read

What the figures of the README's table show, operation by operation. Every table, with its definitions, is in
[`REPORT.md`](../REPORT.md).

**The RTX 40 host's memory changed.** Since a restart on 2026-12-17 its CPU reads memory about twice as fast; the reason
is unknown ([verification.md](verification.md#the-rtx-40-hosts-memory-changed-2026-12-17)). Its figures are from
2026-12-23, except at 10M the fetches, the calls per second, and the 6× updates with Rayon and with CUDA: those are from
before the change, marked `†` in the tables and "old memory" here.

- **Update of a chain block (6×)**, the figure the 6 s depend on: every GPU path is under the 1 s goal. The native
  kernels build the six blocks and install them while the matrices answer: CUDA in about 2 % of the 6 s on the
  RTX 20 and 1 % or less on the RTX 40, Metal in 1.6 % at 1M and 2.6 % at 10M on the M4. WebGPU takes 4 to 5 % on
  the three GPUs. The M4's CPU takes 9 to 10 %.
- **A call during an update waits less with the native kernels.** A fetch 32 that arrives while a chain block is
  built takes 4 to 32 ms with CUDA and 19 to 119 ms with Metal, against 196 to 361 ms with WebGPU on the same
  machines: the native build and the answers have separate streams or queues on the device, the WebGPU ones share
  one queue.
- **WebGPU's 6× update is slowest on the fastest card.** The RTX 40 takes 326 ms at 1M, against 266 ms on the M4 and
  252 ms on the RTX 20. Of the 326 ms, 238 ms is computing the six blocks, which the same card does in 50 ms when
  it has just worked: after the idle time between two chain blocks the WebGPU build is five times slower there. The
  CUDA build on that card does not slow after idle. The cause is not known yet.
- **A server with no GPU (Rayon)**: on the M4's CPU alone, a fetch 32 takes 20.5 ms at 1M and 140 ms at 10M when
  the call is answered in one pass over the matrix, 3.8 and 2.7 times faster than the CPU path's one request after
  another (77.0 and 382 ms). At 1M that is faster than WebGPU on the same machine (25.2 ms); Metal there is 2.8 to
  3.7 times faster still. The 6× update on the CPU alone takes 567 ms at 1M and 953 ms at 10M (9 and 16 % of the
  6 s), against 544 and 627 ms when a GPU answers: at 10M the build and the answers share the cores, and 8 of 30
  chain blocks took longer than the 1 s goal.
- **Rayon on the two Ryzen CPUs**: a fetch 32 at 1M takes 37.8 ms on the Ryzen 7 7700X, 4.2 times faster than the CPU
  path (160 ms). The faster memory halved the CPU path's time there (351 ms before), because that path reads the matrix
  once a request; it did not change Rayon's (38.3 ms before), which reads it once a call and is limited by the cores. At
  10M the two took 233 ms and 1.89 s, with the old memory. On the Ryzen 7 2700X Rayon is 2.1 to 2.7 times faster (131
  and 806 ms, against 349 ms and 1.72 s).
- **A fetch 1 on those CPUs is limited by memory**, and Rayon is no faster than the CPU path: both read the whole matrix
  once. On the 2700X it takes 10 ms at 1M and 51 ms at 10M. On the 7700X it takes 6.0 ms at 1M, against 5.0 ms for the
  CPU path; with the old memory both took 10 to 11 ms at 1M, and 58 to 59 ms at 10M.
  On the 7700X this path keeps the packing matrix as the CPU path does, in 27 bits a word, and unpacks a tile at a
  time, so it holds no second copy. Every card's own fetch is faster than its host's CPU: CUDA by 17 to 34 times for a
  fetch 32 (the 34 with the old memory).
- **The 6× update on those CPUs**: the 7700X takes 959 ms at 1M while it answers, and 6 of 30 chain blocks took longer
  than the 1 s goal; with the old memory it took 1.47 s and missed the goal in every block. At 10M it took 1.89 s, with
  the old memory. When the GPU answers and the CPU only builds, it takes 1.03 s at 1M and 1.21 s at 10M, over the goal in
  22 and in 30 of 30 blocks. The 2700X takes 2.19 s at 1M and 3.90 s at 10M: over the goal in every block, and at 10M
  over the 3 s ceiling in every one.
- **A few cells changed, on the CPU alone**: a chain block changes a few cells of a column block, and the Rayon
  server can keep that block's exact hints (32 MiB a table) and take the compiled matrix as the compiler leaves it.
  On the Ryzen 7 7700X one block with 49 cells changed is published in 143 ms at 1M and 166 ms at 10M, against 235
  and 317 ms (1.64 and 1.91 times faster). Six tables changed by one chain block while the CPU answers take 689 ms
  at 1M and 917 ms at 10M, against 980 ms and 1.39 s. That is under the 1 s goal in every block at 1M and in 28 of 30 at
  10M; with the old memory it was over the goal in every block (1.20 and 1.67 s). Most of what is left is the packing,
  about 140 ms a block (220 to 240 ms before), which is compiled whole as before. Measured on that CPU only.
- **Fetch 32**: the native kernels are the fastest path on every machine. CUDA is 2.7 to 10 times faster than WebGPU
  on the same card, and Metal 1.9 to 3.5 times faster than WebGPU on the M4. The M4 with Metal is level with the
  RTX 20 with CUDA at 1M (7.3 against 7.9 ms) and a quarter slower at 10M (37.8 against 30.3 ms). Upstream's CUDA
  kernel, which answers one request at a time and packs on the CPU, is 28 to 98 times slower than this
  repository's ([`REPORT.md`](../REPORT.md), section 5; the 98 with the old memory).
- **Fetch 1**: CUDA answers in 0.4 to 5.4 ms and Metal in 0.8 to 3.4 ms. WebGPU's time holds about 12 ms that do
  not depend on the call: submitting the work and reading the answer back in this harness.
- **Answers per second**: for calls of 32, the RTX 40 with CUDA answers 799 a second at 1M and 160 at 10M (old memory);
  the RTX 20 with CUDA 147 and 27; the M4 with Metal 145 and 27. WebGPU reaches a third to two thirds of the native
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
