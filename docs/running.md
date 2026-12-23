# Running the benchmark

The standard run and its options, writing the tables, the full run and its files, and sending results back.

Run it on the machine to measure: Linux with an NVIDIA GPU and its driver, or a Mac with Apple silicon.
[docs/hosts.md](hosts.md) lists what the machine needs.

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
- `--cuda` adds the CUDA columns. It needs the CUDA driver library and NVRTC ([docs/hosts.md](hosts.md)).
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
  "results/rtx4090-2026-12-23-report.json=RTX 40=Ryzen 7 7700X"
```

A result file can keep some steps from an earlier file of the same machine, when a run was disturbed. It names them in
`kept`, and the tables mark those cells with `†` and say when they were measured.

This writes [`REPORT.md`](../REPORT.md) and the table under [Benchmarks](../README.md#benchmarks). Every cell
of their tables is computed from the result files.

### The full run

About 100 minutes on a GPU. It measures more table shapes, the CPU compile with and without patch 0002, and a block's
work at three call rates ([docs/full-run.md](full-run.md)). It takes over an hour, so start it inside `tmux` or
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
