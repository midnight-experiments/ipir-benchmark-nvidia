# Troubleshooting

The messages a run can stop on or print, and what to do about each.

[docs/hosts.md](hosts.md) has the host requirements, containers, and what CUDA needs.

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
