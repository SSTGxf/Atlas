// Phase II: CCX scheduling executed in the real GEMM dispatch.
// Correctness vs a scalar reference for every policy, plan coverage,
// SingleCcx worker cap, SMT opt-in, and serial fallback. No timing, no
// benchmark, no performance claim.
#include "atlas/atlas.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <random>
#include <set>
#include <vector>
using namespace atlas;

template <typename T>
static double max_err(const std::vector<T>& A, const std::vector<T>& B,
                      const std::vector<T>& C, std::size_t m, std::size_t n,
                      std::size_t k) {
  double worst = 0;
  for (std::size_t i = 0; i < m; i++)
    for (std::size_t j = 0; j < n; j++) {
      double ref = 0;
      for (std::size_t q = 0; q < k; q++)
        ref += (double)A[i * k + q] * B[q * n + j];
      worst = std::max(worst, std::abs(ref - (double)C[i * n + j]));
    }
  return worst;
}

static GemmOptions explicit_3800x(SchedPolicy policy) {
  GemmOptions o;
  o.auto_policy = false;
  o.policy = policy;
  o.topo_explicit = true;  // deterministic on any test machine
  o.topo = CcxTopology{};  // 8 physical / 16 logical / 2 CCX / 16 MiB L3
  o.force_parallel = true;
  return o;
}

int main() {
  const std::size_t shapes[][3] = {{1, 1, 1},   {3, 5, 7},   {64, 64, 64},
                                   {65, 33, 17}, {128, 96, 80}, {257, 129, 65}};
  ThreadPool pool(8);
  for (auto policy :
       {SchedPolicy::Compact, SchedPolicy::Spread, SchedPolicy::SingleCcx}) {
    for (auto [m, n, k] : shapes) {
      std::vector<float> A(m * k), B(k * n), C(m * n, -999.f);
      std::mt19937 rng(42);
      std::uniform_real_distribution<float> d(-1, 1);
      for (auto& v : A) v = d(rng);
      for (auto& v : B) v = d(rng);
      ExecutionPlan plan;
      gemm_f32(A.data(), B.data(), C.data(), m, n, k, &pool,
               explicit_3800x(policy), &plan);
      assert(max_err(A, B, C, m, n, k) < 1e-2);
      assert(plan.policy == policy);
      assert(plan.covers_exactly(m));
      if (m > 0) assert(plan.max_chunk() - plan.min_chunk() <= 1);
      // Physical cores first, unique, no SMT without opt-in.
      std::set<unsigned> cores;
      for (auto& c : plan.chunks) {
        assert(!c.smt_sibling);
        assert(cores.insert(c.core).second);
        assert(c.ccx < 2);
      }
      if (policy == SchedPolicy::SingleCcx && m >= 64) {
        assert(plan.workers() == 4);  // capped at one CCX
        for (auto& c : plan.chunks) assert(c.ccx == 0);
      }
      if (policy == SchedPolicy::Compact && m >= 64 && plan.workers() == 8) {
        // Compact fills CCX 0 first, then CCX 1.
        for (unsigned i = 0; i < 4; i++) assert(plan.chunks[i].ccx == 0);
        for (unsigned i = 4; i < 8; i++) assert(plan.chunks[i].ccx == 1);
      }
      if (policy == SchedPolicy::Spread && plan.workers() >= 2) {
        assert(plan.chunks[0].ccx == 0 && plan.chunks[1].ccx == 1);
      }
    }
  }

  // f64 dispatch through the same plan path.
  {
    const std::size_t m = 96, n = 80, k = 64;
    std::vector<double> A(m * k), B(k * n), C(m * n, -999.0);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> d(-1, 1);
    for (auto& v : A) v = d(rng);
    for (auto& v : B) v = d(rng);
    ExecutionPlan plan;
    gemm_f64(A.data(), B.data(), C.data(), m, n, k, &pool,
             explicit_3800x(SchedPolicy::Spread), &plan);
    assert(max_err(A, B, C, m, n, k) < 1e-9);
    assert(plan.covers_exactly(m));
  }

  // Auto policy: small working set stays compact, large spreads.
  {
    std::vector<float> A(64 * 64, 0.5f), B(64 * 64, 0.25f), C(64 * 64, 0.f);
    GemmOptions o = explicit_3800x(SchedPolicy::Spread);
    o.auto_policy = true;
    ExecutionPlan plan;
    gemm_f32(A.data(), B.data(), C.data(), 64, 64, 64, &pool, o, &plan);
    assert(plan.fits_single_ccx_l3);
    assert(plan.policy == SchedPolicy::Compact);
    assert(std::abs(C[0] - 64 * 0.125f) < 1e-3);
  }

  // SMT only on explicit opt-in, past the physical core count.
  {
    ThreadPool big(16);
    std::vector<float> A(256 * 8, 1.f), B(8 * 8, 1.f), C(256 * 8, 0.f);
    GemmOptions o = explicit_3800x(SchedPolicy::Spread);
    ExecutionPlan plan;
    gemm_f32(A.data(), B.data(), C.data(), 256, 8, 8, &big, o, &plan);
    assert(plan.workers() == 8);
    o.allow_smt = true;
    gemm_f32(A.data(), B.data(), C.data(), 256, 8, 8, &big, o, &plan);
    assert(plan.workers() == 16);
    for (unsigned i = 8; i < 16; i++) assert(plan.chunks[i].smt_sibling);
    assert(std::abs(C[0] - 8.f) < 1e-3);
  }

  // Serial fallback: no pool still correct, plan still reported.
  {
    std::vector<float> A(33 * 17, 2.f), B(17 * 9, 3.f), C(33 * 9, 0.f);
    ExecutionPlan plan;
    gemm_f32(A.data(), B.data(), C.data(), 33, 9, 17, nullptr,
             explicit_3800x(SchedPolicy::Compact), &plan);
    assert(plan.covers_exactly(33));
    assert(std::abs(C[0] - 17 * 6.f) < 1e-3);
  }

  // parallel_chunks executes every chunk exactly once.
  {
    Workload wl; wl.items = 10007; wl.requested_threads = 8;
    auto plan = make_plan(CcxTopology{}, wl, SchedPolicy::Spread);
    std::vector<int> seen(10007, 0);
    pool.parallel_chunks(plan, [&](const Chunk& c) {
      for (std::size_t i = c.begin; i < c.end; i++) seen[i]++;
    });
    for (int v : seen) assert(v == 1);
  }

  // Detected topology is at least self-consistent on this machine.
  {
    auto topo = detect_ccx_topology();
    std::string why;
    assert(topo.valid(&why));
  }

  std::cout << "GEMM DISPATCH TESTS PASS\n";
  return 0;
}
