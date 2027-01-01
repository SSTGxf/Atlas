#pragma once
// Execution plan + CCX scheduler policy (Genesis 2027, Division II).
//
// This decides *which worker gets which contiguous slice* and which CCX
// that worker belongs to. Phase II executes the plan in the real GEMM
// dispatch (ThreadPool::parallel_chunks, best-effort affinity pinning in
// kernels.cpp); the plan itself stays a pure function of (topology,
// workload, policy), fully testable offline, and makes no performance
// claim without a physical benchmark.
#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace atlas {

struct CcxTopology {
  unsigned physical_cores = 8;   // 3800X defaults; caller supplies real values
  unsigned logical_cores = 16;
  unsigned ccx_count = 2;        // Zen 2 3800X: two CCXs
  std::size_t l3_per_ccx_bytes = 16u * 1024 * 1024;

  unsigned cores_per_ccx() const {
    return ccx_count ? physical_cores / ccx_count : physical_cores;
  }
  bool valid(std::string* why = nullptr) const {
    auto fail = [&](const char* m) { if (why) *why = m; return false; };
    if (physical_cores == 0) return fail("physical_cores is 0");
    if (logical_cores < physical_cores) return fail("logical < physical");
    if (ccx_count == 0) return fail("ccx_count is 0");
    if (physical_cores % ccx_count != 0)
      return fail("physical_cores not divisible by ccx_count");
    return true;
  }
};

enum class SchedPolicy {
  Compact,    // fill CCX 0 first; best when working set fits one CCX's L3
  Spread,     // round-robin workers across CCXs; best for large/streaming work
  SingleCcx,  // cap workers at one CCX regardless of request
};

inline const char* policy_name(SchedPolicy p) {
  switch (p) {
    case SchedPolicy::Compact: return "compact";
    case SchedPolicy::Spread: return "spread";
    case SchedPolicy::SingleCcx: return "single-ccx";
  }
  return "unknown";
}

struct Workload {
  std::size_t items = 0;          // e.g. GEMM rows
  std::size_t bytes_per_item = 0; // for working-set estimate; 0 = unknown
  unsigned requested_threads = 0; // 0 = all physical cores
  bool allow_smt = false;         // SMT siblings only if explicitly allowed
};

struct Chunk {
  unsigned worker = 0;
  unsigned ccx = 0;
  unsigned core = 0;              // physical core index the worker maps to
  bool smt_sibling = false;
  std::size_t begin = 0, end = 0; // [begin, end), contiguous
};

struct ExecutionPlan {
  SchedPolicy policy = SchedPolicy::Spread;
  std::vector<Chunk> chunks;
  std::size_t working_set_bytes = 0;
  bool fits_single_ccx_l3 = false;
  std::string rationale;

  unsigned workers() const { return static_cast<unsigned>(chunks.size()); }
  // Invariant check: chunks tile [0, items) exactly once, in order.
  bool covers_exactly(std::size_t items) const {
    std::size_t expect = 0;
    for (const auto& c : chunks) {
      if (c.begin != expect || c.end < c.begin) return false;
      expect = c.end;
    }
    return expect == items;
  }
  std::size_t max_chunk() const {
    std::size_t m = 0;
    for (const auto& c : chunks) m = std::max(m, c.end - c.begin);
    return m;
  }
  std::size_t min_chunk() const {
    std::size_t m = chunks.empty() ? 0 : chunks[0].end - chunks[0].begin;
    for (const auto& c : chunks) m = std::min(m, c.end - c.begin);
    return m;
  }
};

// Choose a policy from the working set when the caller has no preference:
// fits one CCX's L3 -> stay compact; otherwise spread across CCXs.
inline SchedPolicy recommend_policy(const CcxTopology& topo,
                                    const Workload& wl) {
  if (wl.bytes_per_item == 0) return SchedPolicy::Spread;  // unknown: spread
  std::size_t ws = wl.items * wl.bytes_per_item;
  return ws <= topo.l3_per_ccx_bytes ? SchedPolicy::Compact
                                     : SchedPolicy::Spread;
}

inline ExecutionPlan make_plan(const CcxTopology& topo, const Workload& wl,
                               SchedPolicy policy) {
  ExecutionPlan plan;
  plan.policy = policy;
  plan.working_set_bytes = wl.items * wl.bytes_per_item;
  plan.fits_single_ccx_l3 =
      wl.bytes_per_item != 0 &&
      plan.working_set_bytes <= topo.l3_per_ccx_bytes;

  unsigned cap = wl.allow_smt ? topo.logical_cores : topo.physical_cores;
  if (policy == SchedPolicy::SingleCcx) cap = std::min(cap, topo.cores_per_ccx());
  unsigned workers = wl.requested_threads ? wl.requested_threads : cap;
  workers = std::min(workers, cap);
  if (wl.items > 0) workers = std::min<std::size_t>(workers, wl.items);
  if (workers == 0) workers = 1;

  // Worker -> (ccx, core, smt) assignment per policy. Physical cores first;
  // SMT siblings are only assigned past the physical count (allow_smt).
  std::vector<Chunk> chunks;
  chunks.reserve(workers);
  unsigned per_ccx = topo.cores_per_ccx() ? topo.cores_per_ccx() : 1;
  for (unsigned w = 0; w < workers; ++w) {
    Chunk c;
    c.worker = w;
    unsigned phys_slot = w % topo.physical_cores;
    c.smt_sibling = w >= topo.physical_cores;
    if (policy == SchedPolicy::Spread) {
      // Round-robin CCXs, then cores inside the CCX.
      unsigned ccx = phys_slot % topo.ccx_count;
      unsigned core_in_ccx = (phys_slot / topo.ccx_count) % per_ccx;
      c.ccx = ccx;
      c.core = ccx * per_ccx + core_in_ccx;
    } else {  // Compact / SingleCcx: fill one CCX before touching the next
      c.core = phys_slot;
      c.ccx = per_ccx ? phys_slot / per_ccx : 0;
    }
    chunks.push_back(c);
  }

  // Contiguous, balanced tiling: chunk sizes differ by at most one item,
  // so no worker's slice straddles another's and locality is stable.
  std::size_t base = workers ? wl.items / workers : 0;
  std::size_t rem = workers ? wl.items % workers : 0;
  std::size_t pos = 0;
  for (unsigned w = 0; w < workers; ++w) {
    std::size_t len = base + (w < rem ? 1 : 0);
    chunks[w].begin = pos;
    chunks[w].end = pos + len;
    pos += len;
  }
  plan.chunks = std::move(chunks);
  plan.rationale = std::string(policy_name(policy)) + ": " +
      std::to_string(workers) + " workers, working set " +
      std::to_string(plan.working_set_bytes) + " bytes, " +
      (plan.fits_single_ccx_l3 ? "fits one CCX L3" : "exceeds/unknown vs one CCX L3") +
      "; plan tiling, affinity best-effort in dispatch";
  return plan;
}

}  // namespace atlas
