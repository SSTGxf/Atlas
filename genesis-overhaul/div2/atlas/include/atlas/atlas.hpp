#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
namespace atlas {
inline constexpr const char* version() { return "0.1.0-zenith"; }
struct Topology {
  std::string vendor, brand;
  unsigned logical = 0, physical = 0;
  std::size_t l1d = 0, l2 = 0, l3 = 0, cache_line = 64;
  bool avx2 = false, fma = false, sse42 = false;
  std::string to_json() const;
};
Topology detect_topology();
class ThreadPool {
 public:
  explicit ThreadPool(unsigned threads = 0);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;
  unsigned size() const;
  // CCX-aware hint: chunks are assigned in contiguous blocks so a worker
  // keeps a stable slice (cache locality); affinity is best-effort on Linux.
  void parallel_for(std::size_t n, const std::function<void(std::size_t, std::size_t)>& fn);
 private:
  struct Impl; std::unique_ptr<Impl> impl_;
};
class Arena {
 public:
  explicit Arena(std::size_t bytes, std::size_t alignment = 64);
  ~Arena(); Arena(const Arena&) = delete; Arena& operator=(const Arena&) = delete;
  void* allocate(std::size_t bytes, std::size_t alignment = 64);
  void reset();
  std::size_t used() const; std::size_t capacity() const;
 private:
  void* base_ = nullptr; std::size_t cap_ = 0, off_ = 0;
};
// Kernels. Dispatch picks AVX2/FMA when CPU+OS support it, else scalar.
double dot_f32(const float* a, const float* b, std::size_t n);
double dot_f64(const double* a, const double* b, std::size_t n);
void axpy_f32(float alpha, const float* x, float* y, std::size_t n);
void gemv_f32(const float* A, const float* x, float* y, std::size_t m, std::size_t n, ThreadPool* pool = nullptr);
// C(m x n) = A(m x k) * B(k x n), row-major, cache-blocked, packed B panels.
void gemm_f32(const float* A, const float* B, float* C, std::size_t m, std::size_t n, std::size_t k, ThreadPool* pool = nullptr);
void gemm_f64(const double* A, const double* B, double* C, std::size_t m, std::size_t n, std::size_t k, ThreadPool* pool = nullptr);
const char* dispatch_name();
struct BenchResult {
  std::string name; std::size_t n = 0; unsigned threads = 1;
  double seconds = 0, gflops = 0, error = 0;
  std::string to_json() const;
  static std::string csv_header();
  std::string to_csv() const;
};
BenchResult bench_gemm_f32(std::size_t n, unsigned threads, int repeats = 3);
BenchResult bench_gemm_f64(std::size_t n, unsigned threads, int repeats = 3);
bool validate(std::string* report = nullptr);
// Catalyst-compatible candidate gate: accept only reproducible >2% gain,
// correctness pass, no protected regression >2%.
struct Candidate { std::string id; double baseline_s = 0, candidate_s = 0, protected_regression = 0; bool correct = false; };
bool catalyst_accept(const Candidate& c, std::string* reason = nullptr);
double theoretical_gflops_fp32(unsigned cores, double ghz); // cores*ghz*32, two AVX2 FMA per cycle
double theoretical_gflops_fp64(unsigned cores, double ghz); // cores*ghz*16
} // namespace atlas
extern "C" const char* atlas_version();
