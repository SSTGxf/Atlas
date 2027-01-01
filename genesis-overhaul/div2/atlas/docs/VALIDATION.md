# Validation
atlas validate checks dot and GEMM vs scalar reference at irregular sizes 1,3,5,7,17,33,64,65,80,96,127,128,129,257. Tests also cover arena alignment/overflow, thread pool, Catalyst gates, theoretical peak math.
Physical 3800X validation is pending and must not be claimed from VM or CI results.
