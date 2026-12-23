# ipir-benchmark-nvidia

This repository measures how fast a server does the four operations of an IPIR+SP private information retrieval
table on a GPU: build the table, update it when a chain block arrives, answer one request, and answer a wallet's call
of 32 requests.

It exists for the design of UmbraDB's private sync modules (`mod-shielded` and `mod-dust`). There, every table follows
the chain block by block. A block arrives every 6 s, and its table work takes time away from answering wallets: the goal
is a block's work under 1 s, and 3 s is the ceiling.

## Quick start

Run it on the machine to measure: Linux with an NVIDIA GPU and its driver, or a Mac with Apple silicon
([docs/hosts.md](docs/hosts.md) lists what the machine needs). The standard run takes about 30 minutes and writes
`results/<short name>-<date>-report.json`:

```sh
git clone https://github.com/midnight-experiments/ipir-benchmark-nvidia.git
cd ipir-benchmark-nvidia
./bench.sh --install-deps --report --cuda --host <short name> --label "<GPU> + <CPU>"   # Linux, NVIDIA
./bench.sh --install-deps --report --host <short name> --label "<Mac model>"            # macOS
```

`--install-deps` installs the apt packages and Rust when they are missing, never a GPU driver; `--cuda` adds the CUDA
columns. [docs/running.md](docs/running.md) has every option, how the tables below are written from the result files,
and how to send results back. A longer run of about 100 minutes measures more table shapes:
[docs/full-run.md](docs/full-run.md).

## What is measured

| | |
|---|---|
| Operations | Build a whole matrix, update one column block (1×), update a chain block (6×), fetch 1 value, fetch 32 values, calls answered per second |
| Sizes | 1M and 10M values of 98 bytes, one a shielded output's read record |
| Machines | M4 (Apple M4 Max), RTX 20 (RTX 2060 + Ryzen 7 2700X), RTX 40 (RTX 4090 + Ryzen 7 7700X) |
| Code paths | The CPU, Rayon on the CPU alone, WebGPU, native Metal, CUDA |

Each one defined, and what every code path has code for: [docs/scope.md](docs/scope.md).

## Benchmarks

<!-- report-summary:start -->
| Operation | Values | CPU M4 | Rayon M4 | Rayon Ryzen 7 2700X | Rayon Ryzen 7 7700X | Metal M4 | WebGPU M4 | WebGPU RTX 20 | WebGPU RTX 40 | CUDA RTX 20 | CUDA RTX 40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Build from scratch | 1M | 622 ms | 622 ms | 2.37 s | 1.15 s | 78.1 ms\* | 305 ms | 307 ms | 150 ms | 116 ms\* | 49.6 ms\* |
| Build from scratch | 10M | 2.44 s | 2.44 s | 7.97 s | 4.08 s | 250 ms\* | 966 ms | 1.34 s | 487 ms | 443 ms\* | 174 ms\* |
| Update, 1×: one column block | 1M | 101 ms | 101 ms | 382 ms | 177 ms | 28.4 ms | 61.5 ms | 59.3 ms | 41.0 ms | 41.8 ms | 21.9 ms |
| Update, 1×: one column block | 10M | 121 ms | 121 ms | 500 ms | 235 ms | 30.9 ms | 66.9 ms | 71.1 ms | 44.1 ms | 52.4 ms | 24.6 ms |
| Update, 6×: one chain block | 1M | 544 ms (9.1 %) | 567 ms (9.4 %) | 2.19 s (36.5 %) | 959 ms (16.0 %) | 95.6 ms (1.6 %) | 266 ms (4.4 %) | 252 ms (4.2 %) | 326 ms (5.4 %) | 113 ms (1.9 %) | 34.4 ms (0.6 %) |
| Update, 6×: one chain block | 10M | 627 ms (10.4 %) | 953 ms (15.9 %) | 3.90 s (65.0 %) | 1.89 s (31.5 %) † | 156 ms (2.6 %) | 264 ms (4.4 %) | does not fit; 268 ms (4.5 %) at 8M | 326 ms (5.4 %) | does not fit; 142 ms (2.4 %) at 5M | 58.9 ms (1.0 %) † |
| Fetch 1 | 1M | 2.4 ms | 1.4 ms | 10.3 ms | 6.0 ms | 0.8 ms | 15.3 ms | 13.2 ms | 12.7 ms | 1.1 ms | 0.4 ms |
| Fetch 1 | 10M | 11.4 ms | 6.9 ms | 51.2 ms | 57.6 ms † | 3.4 ms | 18.3 ms | 18.5 ms | 14.5 ms † | 5.4 ms | 1.8 ms † |
| Fetch 32 | 1M | 77.0 ms | 20.5 ms | 131 ms | 37.8 ms | 7.3 ms | 25.2 ms | 25.8 ms | 15.4 ms | 7.9 ms | 1.5 ms |
| Fetch 32 | 10M | 382 ms | 140 ms | 806 ms | 233 ms † | 37.8 ms | 72.5 ms | 81.9 ms | 25.9 ms † | 30.3 ms | 6.8 ms † |
| Calls of 1 per second | 1M | 428 | 790 | 102 | 169 | 1292 | 546 | 416 | 858 | 953 | 2704 |
| Calls of 1 per second | 10M | 90.9 | 124 | 20.1 | 19.1 † | 286 | 228 | 158 | 407 † | 190 | 561 † |
| Calls of 32 per second | 1M | 12.6 (403 values) | 43.4 (1,389 values) | 8.0 (255 values) | 26.7 (856 values) | 145 (4,628 values) | 71.5 (2,288 values) | 63.5 (2,034 values) | 248 (7,931 values) | 147 (4,699 values) | 799 (25,573 values) |
| Calls of 32 per second | 10M | 2.6 (83 values) | 6.2 (198 values) | 1.3 (40 values) | 4.3 (137 values) † | 26.6 (852 values) | 16.8 (537 values) | 13.3 (425 values) | 67.9 (2,172 values) † | 27.0 (864 values) | 160 (5,111 values) † |

\* Computing only, with native kernels: nothing is installed into a table that answers, and no calls are answered meanwhile.

† RTX 40: measured on 2026-11-27 and 2026-12-14, with that host's slower memory of before 2026-12-17: other work disturbed these steps in the run of 2026-12-23, and another user's job kept the host too busy to repeat them.

138 of the 140 cells hold a figure; the others: 2 `does not fit`.

Medians of `./bench.sh --report`: M4 (Apple M4 Max) on 2026-11-26, steps measured again up to 2026-12-03; RTX 20 (RTX 2060 + Ryzen 7 2700X) on 2026-11-26, steps measured again up to 2026-12-03; RTX 40 (RTX 4090 + Ryzen 7 7700X) on 2026-12-23. The 6× rows give the share of the 6 s between two chain blocks in brackets.
<!-- report-summary:end -->

- **A chain block's update (6×)**, the figure the 6 s depend on: every GPU path is under the 1 s goal.
- **Fetch 32**: the native kernels, Metal and CUDA, are the fastest path on every machine.
- **A server with no GPU**: on the M4's CPU alone, Rayon answers a fetch 32 in 20.5 ms at 1M and 140 ms at 10M.
- **Does not fit**: a 6 GB card cannot hold the six 10M matrices and build their blocks at once.

What the figures show, operation by operation: [docs/results.md](docs/results.md). Every table with its definitions
and conditions: [`REPORT.md`](REPORT.md). The full runs: [docs/other-results.md](docs/other-results.md). Which
parts ran on which machine: [docs/verification.md](docs/verification.md).

## How it is built

`bench.sh` is the whole procedure in one command. `bench/` holds the Deno benchmark scripts, `metal/` the native Metal
kernels, and `ipir/` the IPIR+SP crates with this repository's patches and its CPU and CUDA programs. Result files are
in `results/`. Each path and where it comes from: [docs/layout.md](docs/layout.md).

## Troubleshooting

A run that stops on a missing WebGPU adapter, on memory that does not fit, or on a CUDA or NVRTC mismatch:
[docs/troubleshooting.md](docs/troubleshooting.md).

## Licence

This repository is licensed under Apache-2.0 ([`LICENSE`](LICENSE)).

- The code copied from UmbraDB is Apache-2.0; its notice is in [`NOTICE`](NOTICE).
- The IPIR+SP crates in `ipir/vendor/` are MIT OR Apache-2.0 (`ipir/vendor/ORIGIN.md`, `ipir/vendor/LICENSE-MIT`,
  `ipir/vendor/LICENSE-APACHE`).
