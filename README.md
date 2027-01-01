# Project Atlas V0.1 Zenith
Architecture-aware CPU compute runtime targeting AMD Zen 2 (Ryzen 7 3800X), investigating how far specialized software closes the gap to Ryzen 9 5900X-class performance in selected multicore workloads. No parity claim is made without physical evidence.
## Status
Implemented: C++20 runtime, CPUID topology, persistent thread pool, aligned arena, scalar + AVX2/FMA dot/axpy/GEMV, cache-blocked packed-panel GEMM FP32 (4x8 register-blocked microkernel) and FP64, dispatch, telemetry CSV/JSON, Catalyst candidate gate (>2% reproducible gain, correctness, protected regression), CLI.
Incomplete: Atlas Studio GUI, full CCX affinity pinning (contiguous chunk scheduling only), fusion, adaptive profiles, sparse/convolution/raytracing kernels, ETW telemetry, Cinebench/5900X physical comparison.
## Build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/atlas info
./build/atlas validate
./build/atlas benchmark 1024 8
## Theory
3800X 8 cores at 4.45 GHz, two AVX2 FMA/cycle: FP32 1139.2 GFLOPS, FP64 569.6 GFLOPS. 5900X 12 cores at 4.2 GHz illustrative: FP32 1612.8, FP64 806.4. 3800X is 70.6% of that arithmetic ceiling.
## Physical validation (3800X, after other GPU work finishes, one test at a time)
Build Release x64 on SSTGxf, run atlas info, validate, benchmark 512/1024/2048 at 1/2/4/8/12/16 threads, record effective clocks, temps, power. Compare only same precision/dimensions/threads. Do not modify BIOS/voltage/timings.

## Genesis Phase II Division II

Copy worktree of `D:\SSTGxf\atlas` (original preserved). CCX scheduling
is executed in the real GEMM dispatch: `GemmOptions` selects
auto/compact/spread/single-ccx, row tiling comes from the execution
plan, `ThreadPool::parallel_chunks` runs each plan chunk exactly once,
affinity pinning is best-effort with restore, and the executed plan is
returned to the caller. Correctness is tested per policy in
`tests/test_gemm_dispatch.cpp`; no speedup is claimed without a
physical benchmark.
