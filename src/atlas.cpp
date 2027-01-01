#include "atlas/atlas.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <sstream>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
namespace atlas {
static void cpuid_(unsigned leaf, unsigned sub, unsigned r[4]) {
#if defined(_MSC_VER)
  int v[4]; __cpuidex(v, (int)leaf, (int)sub);
  for (int i = 0; i < 4; i++) r[i] = (unsigned)v[i];
#elif defined(__x86_64__)
  __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#else
  r[0]=r[1]=r[2]=r[3]=0;
#endif
}
Topology detect_topology() {
  Topology t; t.logical = std::thread::hardware_concurrency();
  t.physical = t.logical ? std::max(1u, t.logical / 2) : 1;
  unsigned r[4]; cpuid_(0, 0, r);
  char vend[13] = {}; std::memcpy(vend, &r[1], 4); std::memcpy(vend+4, &r[3], 4); std::memcpy(vend+8, &r[2], 4);
  t.vendor = vend;
  char brand[49] = {};
  for (unsigned i = 0; i < 3; i++) { cpuid_(0x80000002 + i, 0, r); std::memcpy(brand + i*16, r, 16); }
  t.brand = brand;
  while (!t.brand.empty() && t.brand.back() == ' ') t.brand.pop_back();
  cpuid_(1, 0, r);
  t.sse42 = (r[2] >> 20) & 1; t.fma = (r[2] >> 12) & 1;
  bool osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
  unsigned max_leaf; cpuid_(0,0,r); max_leaf = r[0];
  if (max_leaf >= 7) { cpuid_(7, 0, r); t.avx2 = (r[1] >> 5) & 1; }
  if (!(osxsave && avx)) { t.avx2 = false; t.fma = false; }
#if defined(__x86_64__) && !defined(_MSC_VER)
  if (osxsave) { unsigned lo, hi; __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    if ((lo & 0x6) != 0x6) { t.avx2 = false; t.fma = false; } }
#endif
  // AMD cache leaves; harmless zeros elsewhere, fall back to Zen2 defaults only if AMD.
  cpuid_(0x80000005, 0, r); t.l1d = ((r[2] >> 24) & 0xff) * 1024; t.cache_line = r[2] & 0xff;
  cpuid_(0x80000006, 0, r); t.l2 = ((r[2] >> 16) & 0xffff) * 1024; t.l3 = ((r[3] >> 18) & 0x3fff) * 512 * 1024;
  if (!t.cache_line) t.cache_line = 64;
  return t;
}
std::string Topology::to_json() const {
  std::ostringstream o;
  o << "{\"vendor\":\"" << vendor << "\",\"brand\":\"" << brand << "\",\"logical\":" << logical
    << ",\"physical_est\":" << physical << ",\"l1d\":" << l1d << ",\"l2\":" << l2 << ",\"l3\":" << l3
    << ",\"cache_line\":" << cache_line << ",\"avx2\":" << avx2 << ",\"fma\":" << fma << ",\"sse42\":" << sse42 << "}";
  return o.str();
}
struct ThreadPool::Impl {
  std::vector<std::thread> workers; std::mutex m; std::condition_variable cv, done_cv;
  std::function<void(std::size_t,std::size_t)> job; std::size_t n = 0, chunk = 0;
  std::atomic<std::size_t> next{0}; unsigned remaining = 0; bool stop = false; uint64_t generation = 0;
  // Phase II plan dispatch: whole plan chunks, exactly once each.
  std::function<void(const Chunk&)> chunk_job;
  const Chunk* chunks = nullptr; std::size_t chunk_count = 0;
  std::atomic<std::size_t> next_chunk{0}; bool plan_mode = false;
  explicit Impl(unsigned threads) {
    if (!threads) threads = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned i = 1; i < threads; i++) workers.emplace_back([this]{ loop(); });
  }
  void loop() {
    uint64_t seen = 0;
    for (;;) { std::unique_lock lk(m); cv.wait(lk, [&]{ return stop || generation != seen; });
      if (stop) return; seen = generation; bool plan = plan_mode; lk.unlock();
      if (plan) run_plan_chunks(); else run_chunks();
      lk.lock(); if (--remaining == 0) done_cv.notify_one(); }
  }
  void run_plan_chunks() {
    for (;;) { std::size_t i = next_chunk.fetch_add(1);
      if (i >= chunk_count) return;
      chunk_job(chunks[i]); }
  }
  void run_chunks() {
    for (;;) { std::size_t b = next.fetch_add(chunk); if (b >= n) return;
      job(b, std::min(n, b + chunk)); }
  }
  ~Impl() { { std::lock_guard lk(m); stop = true; } cv.notify_all();
    for (auto& w : workers) if (w.joinable()) w.join(); }
};
ThreadPool::ThreadPool(unsigned t) : impl_(std::make_unique<Impl>(t)) {}
ThreadPool::~ThreadPool() = default;
unsigned ThreadPool::size() const { return (unsigned)impl_->workers.size() + 1; }
void ThreadPool::parallel_for(std::size_t n, const std::function<void(std::size_t,std::size_t)>& fn) {
  if (!n) return;
  if (size() == 1 || n < 8) { fn(0, n); return; }
  auto& im = *impl_;
  { std::lock_guard lk(im.m); im.job = fn; im.n = n; im.plan_mode = false;
    im.chunk = std::max<std::size_t>(1, (n + size()*4 - 1) / (size()*4));
    im.next = 0; im.remaining = (unsigned)im.workers.size(); im.generation++; }
  im.cv.notify_all(); im.run_chunks();
  std::unique_lock lk(im.m); im.done_cv.wait(lk, [&]{ return im.remaining == 0; });
}
void ThreadPool::parallel_chunks(const ExecutionPlan& plan,
                                 const std::function<void(const Chunk&)>& fn) {
  if (plan.chunks.empty()) return;
  if (size() == 1 || plan.chunks.size() == 1) {
    for (const auto& c : plan.chunks) if (c.end > c.begin) fn(c);
    return;
  }
  auto& im = *impl_;
  { std::lock_guard lk(im.m); im.chunk_job = fn; im.plan_mode = true;
    im.chunks = plan.chunks.data(); im.chunk_count = plan.chunks.size();
    im.next_chunk = 0; im.remaining = (unsigned)im.workers.size();
    im.generation++; }
  im.cv.notify_all(); im.run_plan_chunks();
  std::unique_lock lk(im.m); im.done_cv.wait(lk, [&]{ return im.remaining == 0; });
  im.chunks = nullptr; im.chunk_count = 0; im.plan_mode = false;
}
CcxTopology detect_ccx_topology() {
  Topology t = detect_topology();
  CcxTopology topo;
  topo.logical_cores = t.logical ? t.logical : topo.logical_cores;
  topo.physical_cores = t.physical ? t.physical : topo.physical_cores;
  if (topo.logical_cores < topo.physical_cores)
    topo.logical_cores = topo.physical_cores;
  // Zen 2 3800X shape: two 4-core CCXs. Other shapes stay single-CCX
  // unless the caller supplies an explicit topology; guessing a CCX
  // count for unknown silicon would make the plan a fiction.
  topo.ccx_count = (topo.physical_cores == 8 && topo.logical_cores == 16)
                       ? 2 : 1;
  if (topo.physical_cores % topo.ccx_count != 0) topo.ccx_count = 1;
  if (t.l3) topo.l3_per_ccx_bytes = t.l3;
  return topo;
}
Arena::Arena(std::size_t bytes, std::size_t alignment) : cap_(bytes) {
#if defined(_MSC_VER)
  base_ = _aligned_malloc(bytes, alignment);
#else
  if (posix_memalign(&base_, alignment, bytes)) base_ = nullptr;
#endif
}
Arena::~Arena() {
#if defined(_MSC_VER)
  _aligned_free(base_);
#else
  std::free(base_);
#endif
}
void* Arena::allocate(std::size_t bytes, std::size_t alignment) {
  std::size_t p = (off_ + alignment - 1) & ~(alignment - 1);
  if (!base_ || p + bytes > cap_) return nullptr;
  off_ = p + bytes; return (char*)base_ + p;
}
void Arena::reset() { off_ = 0; }
std::size_t Arena::used() const { return off_; }
std::size_t Arena::capacity() const { return cap_; }
static bool use_avx2() { static bool v = []{ auto t = detect_topology(); return t.avx2 && t.fma; }(); return v; }
const char* dispatch_name() { return use_avx2() ? "avx2+fma" : "scalar"; }
double theoretical_gflops_fp32(unsigned cores, double ghz) { return cores * ghz * 32.0; }
double theoretical_gflops_fp64(unsigned cores, double ghz) { return cores * ghz * 16.0; }
bool catalyst_accept(const Candidate& c, std::string* reason) {
  auto no = [&](const char* r){ if (reason) *reason = r; return false; };
  if (!c.correct) return no("correctness failed");
  if (c.baseline_s <= 0 || c.candidate_s <= 0) return no("invalid timing");
  if (c.candidate_s > c.baseline_s * 0.98) return no("gain under 2% gate");
  if (c.protected_regression > 0.02) return no("protected regression over 2%");
  if (reason) *reason = "accepted";
  return true;
}
std::string BenchResult::to_json() const {
  std::ostringstream o; o << "{\"name\":\"" << name << "\",\"n\":" << n << ",\"threads\":" << threads
    << ",\"seconds\":" << seconds << ",\"gflops\":" << gflops << ",\"error\":" << error << "}"; return o.str();
}
std::string BenchResult::csv_header() { return "name,n,threads,seconds,gflops,error"; }
std::string BenchResult::to_csv() const {
  std::ostringstream o; o << name << "," << n << "," << threads << "," << seconds << "," << gflops << "," << error; return o.str();
}
template <typename T>
static BenchResult bench_gemm(std::size_t n, unsigned threads, int repeats, const char* name,
                              void (*gemm)(const T*,const T*,T*,std::size_t,std::size_t,std::size_t,ThreadPool*)) {
  std::vector<T> A(n*n), B(n*n), C(n*n);
  std::mt19937 rng(12345); std::uniform_real_distribution<double> d(-1, 1);
  for (auto& v : A) v = (T)d(rng); for (auto& v : B) v = (T)d(rng);
  ThreadPool pool(threads);
  gemm(A.data(), B.data(), C.data(), n, n, n, &pool); // warmup
  double best = 1e100;
  for (int i = 0; i < repeats; i++) {
    auto t0 = std::chrono::steady_clock::now();
    gemm(A.data(), B.data(), C.data(), n, n, n, &pool);
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    best = std::min(best, s);
  }
  BenchResult r; r.name = name; r.n = n; r.threads = threads; r.seconds = best;
  r.gflops = 2.0 * (double)n * n * n / best / 1e9;
  // spot-check one element against scalar reference
  double ref = 0; for (std::size_t k = 0; k < n; k++) ref += (double)A[k] * B[k*n];
  r.error = std::abs(ref - (double)C[0]);
  return r;
}
BenchResult bench_gemm_f32(std::size_t n, unsigned t, int r) { return bench_gemm<float>(n, t, r, "gemm_f32", gemm_f32); }
BenchResult bench_gemm_f64(std::size_t n, unsigned t, int r) { return bench_gemm<double>(n, t, r, "gemm_f64", gemm_f64); }
bool validate(std::string* report) {
  std::ostringstream o; bool ok = true;
  for (std::size_t n : {1, 3, 7, 31, 64, 65, 127, 128, 129, 257}) {
    std::vector<float> a(n), b(n); std::mt19937 rng((unsigned)n);
    std::uniform_real_distribution<float> d(-1, 1);
    double ref = 0; for (std::size_t i = 0; i < n; i++) { a[i]=d(rng); b[i]=d(rng); ref += (double)a[i]*b[i]; }
    double err = std::abs(dot_f32(a.data(), b.data(), n) - ref);
    if (err > 1e-3) { ok = false; o << "dot n=" << n << " err=" << err << "\n"; }
  }
  const std::array<std::array<std::size_t,3>,5> shapes{{{1,1,1},{3,5,7},{64,64,64},{65,33,17},{128,96,80}}};
  for (auto [m, n, k] : shapes) {
    std::vector<float> A(m*k), B(k*n), C(m*n, -999.f);
    std::mt19937 rng(7); std::uniform_real_distribution<float> d(-1, 1);
    for (auto& v : A) v = d(rng); for (auto& v : B) v = d(rng);
    ThreadPool pool(4); gemm_f32(A.data(), B.data(), C.data(), m, n, k, &pool);
    double maxerr = 0;
    for (std::size_t i = 0; i < m; i++) for (std::size_t j = 0; j < n; j++) {
      double ref = 0; for (std::size_t q = 0; q < k; q++) ref += (double)A[i*k+q]*B[q*n+j];
      maxerr = std::max(maxerr, std::abs(ref - C[i*n+j]));
    }
    o << "gemm " << m << "x" << n << "x" << k << " maxerr=" << maxerr << "\n";
    if (maxerr > 1e-2) ok = false;
  }
  o << (ok ? "VALIDATE PASS" : "VALIDATE FAIL") << " dispatch=" << dispatch_name() << "\n";
  if (report) *report = o.str();
  return ok;
}
} // namespace atlas
extern "C" const char* atlas_version() { return atlas::version(); }
