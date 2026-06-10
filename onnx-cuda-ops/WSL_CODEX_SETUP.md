# Publish + Run CUDA project from Ubuntu WSL with Codex

This guide shows how to:

1. Push this branch to your GitHub account (`nesher2`).
2. Clone it in Ubuntu WSL.
3. Run Codex in that local clone.
4. Build and run the CUDA smoke test + benchmark on your NVIDIA laptop GPU.

## 1) Push branch to your GitHub repo

If your local git clone does not have a remote yet:

```bash
git remote add origin https://github.com/nesher2/nesher2.github.io.git
```

Push the current branch:

```bash
git push -u origin docs/wsl-codex-github-handoff
```

If GitHub asks for authentication, use either:
- GitHub CLI (`gh auth login`), or
- a Personal Access Token (PAT) as HTTPS password.

## 2) Clone in Ubuntu WSL

Inside Ubuntu WSL terminal:

```bash
cd ~
git clone https://github.com/nesher2/nesher2.github.io.git
cd nesher2.github.io
git checkout docs/wsl-codex-github-handoff
```

## 3) Run Codex in WSL against this repo

From repository root:

```bash
codex
```

When Codex starts in this folder, it can read and edit all files in the clone.

Tip: if you want Codex to stay only in this repo, launch it from this directory and keep all work inside it.

## 4) Install CUDA toolkit in WSL (if missing)

Check tools:

```bash
nvcc --version
nvidia-smi
```

If missing, install NVIDIA driver support for WSL + CUDA toolkit for Ubuntu in WSL, then re-check commands.

## 5) Build and run CUDA correctness test

```bash
cd onnx-cuda-ops
cmake -S . -B build-smoke -DBUILD_ORT_CUSTOM_OPS=OFF -DBUILD_CUDA_SMOKE_TEST=ON -DBUILD_CUDA_BENCHMARK=OFF
cmake --build build-smoke -j
./build-smoke/cuda_kernels_smoke_test
```

Expected output includes `CUDA smoke test passed`.

## 6) Run CUDA benchmark with timing metrics

```bash
cd onnx-cuda-ops
cmake -S . -B build-bench -DBUILD_ORT_CUSTOM_OPS=OFF -DBUILD_CUDA_SMOKE_TEST=OFF -DBUILD_CUDA_BENCHMARK=ON
cmake --build build-bench -j
CUDA_BENCH_SIZE=16777216 CUDA_BENCH_WARMUP=30 CUDA_BENCH_ITERS=200 ./build-bench/cuda_kernels_benchmark
```

Metrics printed:
- `device_name`
- `elapsed_ms_total`
- `elapsed_ms_per_iter`
- `effective_ops_per_sec`
- `effective_bandwidth_gb_s`

## 7) Continue collaboration with Codex

In WSL, keep using Codex in this repo, commit changes, and push branches:

```bash
git add .
git commit -m "Your update"
git push
```

Then open PRs from GitHub UI (or `gh pr create`).
