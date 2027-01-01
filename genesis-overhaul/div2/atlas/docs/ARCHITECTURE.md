# Architecture
Core: runtime, version, C API atlas_version. Topology: CPUID vendor/brand/cache/AVX2/FMA with OSXSAVE+XCR0 check. Scheduler: persistent pool, contiguous chunks for cache locality, CCX affinity pinning is future work, not claimed. Fabric: aligned arena. Vector: scalar reference plus AVX2/FMA kernels isolated in kernels.cpp, runtime dispatch. GEMM: NC/KC blocking, packed B panels, FP32 4 rows x 8 cols register accumulation over KC. Catalyst gate in catalyst_accept.
Zen 2 CCX: 3800X L3 is two 16MB CCXs, cross-CCX traffic is slower, contiguous row blocks keep a worker slice stable.
