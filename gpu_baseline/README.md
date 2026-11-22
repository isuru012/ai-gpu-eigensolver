# CUDA LOBPCG baseline

The baseline invokes upstream PyTorch `torch.lobpcg(method="ortho")` from the official `2.11.0+cu126` wheel. The runner does not patch the solver or compile custom kernels. The repository has no FASTEig source tree. The FASTEig catalog describes the solver collection and lists a contact, so any future FASTEig comparison needs verified source, version, license and build instructions. [PyTorch release and wheels](https://pytorch.org/get-started/previous-versions/#v2110) · [FASTEig catalog](https://scidac-fastmath.lbl.gov/software-catalog/software_fasteig)

## Windows compatibility

Run natively on the local Windows RTX 3060 Ti. The official Windows wheel supplies its CUDA 12.6 user-space libraries and includes `sm_86`. Both profiles ran on driver 610.88. The wheel uses its own compiled binaries, so its setup needs neither the installed 13.5 Toolkit nor the Visual Studio 2019 compiler. Native Windows supports this baseline without WSL2. [PyTorch release and wheels](https://pytorch.org/get-started/previous-versions/#v2110) · [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/why-cuda-compatibility.html)

The separate [CUDA toolchain probe](toolchain_probe.cu) compiled and ran using CUDA 13.5.37, MSVC 19.29 x64, and `-arch=sm_86 -std=c++17 --cudart static`. The probe returned 42 from the device and reported runtime and driver API values of `13030`. Driver 610.88 is in NVIDIA's R610 branch, and `nvidia-smi` reports CUDA 13.3 support. NVIDIA lists R620 for CUDA 13.5 features. This test exercises basic kernel execution on the installed driver under CUDA 13.x minor-version compatibility. [Probe output](../results/gpu_lobpcg_rtx3060ti_2026-11-22/toolchain_probe.txt) · [NVIDIA Windows compiler support](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/#system-requirements) · [CUDA 13.5 driver branches](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/#cuda-driver)

## Reproduce the local run

From PowerShell in the repository root, reuse the existing pinned wheel if available. To provision a fresh environment, run `py -3.10 -m gpu_baseline.build .venv` when `.venv` is absent or pass a new path and use its `Scripts/python.exe` below.

```powershell
nvidia-smi
$Python = '.\.venv\Scripts\python.exe'
& $Python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_properties(0)); print(torch.cuda.get_arch_list())"
$RunRoot = 'artifacts/lobpcg-local-' + (Get-Date -Format 'yyyyMMdd-HHmmss')
$Inputs = 'results/gpu_lobpcg_rtx3060ti_2026-11-22/inputs'
& $Python -m gpu_baseline.run $Inputs "$RunRoot/v1"
& $Python -m gpu_baseline.validate $Inputs "$RunRoot/v1"
& $Python -m gpu_baseline.run $Inputs "$RunRoot/accuracy" --solver-profile gpu_baseline/accuracy_profile.json
& $Python -m gpu_baseline.validate $Inputs "$RunRoot/accuracy"
```

Use the same archived fixtures across both profiles. To generate a new fixture archive, run `& $Python -m gpu_baseline.prepare "$RunRoot/inputs"` and assign that path to `$Inputs` for both runs. The runner uses logical `cuda:0` and fails if CUDA is unavailable. Add `--case separated-42` for one trace, or use `--device cpu` to exercise the harness without CUDA. The two profiles vary only the native tolerance. On this machine the original profile produced 12 numerical failures, so its validator returned 1. The confirmation profile used the analytic bound in the protocol and all 12 passed. [Original validation](../results/gpu_lobpcg_rtx3060ti_2026-11-22/v1/validation.json) · [Confirmation validation](../results/gpu_lobpcg_rtx3060ti_2026-11-22/accuracy/validation.json)

The build script saves `resolved-packages.txt`. Archive it and use `--constraints path/to/resolved-packages.txt` to constrain a repeat install on the same OS and architecture. Archive the Windows build, Python version, repository revision and working-tree changes. Retain the exact wheel files and checksums if byte-for-byte environment reconstruction is needed.

## Planning for 8 GB VRAM

The pilot uses 100 × 100 FP64 matrices. A dense matrix of this size occupies 80,000 bytes. Both runs peaked at about 9.72 MiB allocated and 22.0 MiB reserved in the PyTorch CUDA allocator. Context and library allocations can sit outside those counts, and the Windows display also uses GPU memory. Check live free memory before planning a larger case.

For a future dense matrix of order `n`, one FP64 matrix alone needs `8*n*n` bytes. Allow for copies, solver blocks, library workspace, and existing GPU allocations before choosing a size. Sparse cases use COO on the GPU. The current fixture format and independent eigendecomposition/SVD still use dense host memory, so large sparse workloads need a separate storage and reference-validation plan. Keep the published 100 × 100 suite fixed while establishing the baseline.

## Inputs and outputs to archive

- The input directory contains `manifest.json` with a copy of the configuration, generator environment and SHA-256 digests. Per-case NPZ files provide exact float64 `matrix` and `initial` arrays. The runner transfers sparse cases as coalesced COO and rotated as dense. The CPU validator reconstructs CSR for sparse residual calculations. Dense archival arrays and dense references are sized for this pilot.
- The run directory contains `run.json` with the input manifest digest, selected cases, GPU model and UUID, compute capability, total memory, raw `nvidia-smi` and driver output, `nvcc` output if on PATH, and PyTorch, CUDA build, package and build metadata. Record the Windows build and any competing GPU workloads alongside it. The driver’s reported CUDA support and the CUDA version used to build PyTorch are distinct.
- Each case JSON records synchronized solver wall time, warnings, native iteration count and convergence, norm estimates and final native criterion, and CUDA allocator before/peak allocated and reserved bytes. Memory values include PyTorch allocations and allocator caching. They cover a different scope from total device memory or CUDA library workspaces. Record `nvidia-smi -q` separately if device-wide memory and clock observations are needed. The single timing per case is for correctness bring-up.
- Each successful solve exports `eigenvalues` of shape `(3,)` and `eigenvectors` of shape `(100, 3)` as float64 arrays in a case NPZ. The CPU verifier checks archive digests and independently writes `validation.json`. Validation exits 0 for all PASS, 1 for numerical FAIL, and 2 for a case-level infrastructure or data error. The solver command exits 1 if a case failed to return an export. Run validation even after such a failure to account for all selected cases.

The provisional validation limits and measurement definitions are in the [experimental protocol](../Research_Experimental_Protocol_v1.md) and [configuration](benchmark.json).
