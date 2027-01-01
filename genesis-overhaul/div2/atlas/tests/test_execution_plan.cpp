#include "atlas/execution_plan.hpp"
#include <cassert>
#include <iostream>
#include <set>
using namespace atlas;

int main() {
  CcxTopology topo;  // 3800X shape: 8 physical / 16 logical / 2 CCX
  std::string why;
  assert(topo.valid(&why));
  assert(topo.cores_per_ccx() == 4);
  CcxTopology bad; bad.physical_cores = 7;
  assert(!bad.valid(&why));

  // Coverage + balance for every policy, several sizes incl. non-divisible.
  for (auto policy : {SchedPolicy::Compact, SchedPolicy::Spread,
                      SchedPolicy::SingleCcx}) {
    for (std::size_t items : {0u, 1u, 3u, 100u, 1024u, 10007u}) {
      Workload wl; wl.items = items;
      auto plan = make_plan(topo, wl, policy);
      assert(plan.covers_exactly(items));
      if (items > 0) assert(plan.max_chunk() - plan.min_chunk() <= 1);
    }
  }

  // Compact fills CCX 0 first; Spread alternates CCXs.
  {
    Workload wl; wl.items = 800; wl.requested_threads = 4;
    auto compact = make_plan(topo, wl, SchedPolicy::Compact);
    for (auto& c : compact.chunks) assert(c.ccx == 0);
    auto spread = make_plan(topo, wl, SchedPolicy::Spread);
    assert(spread.chunks[0].ccx == 0 && spread.chunks[1].ccx == 1);
    assert(spread.chunks[2].ccx == 0 && spread.chunks[3].ccx == 1);
    // No two workers share a physical core.
    std::set<unsigned> cores;
    for (auto& c : spread.chunks) assert(cores.insert(c.core).second);
  }

  // SingleCcx caps at cores_per_ccx even when more threads are requested.
  {
    Workload wl; wl.items = 4096; wl.requested_threads = 16;
    auto plan = make_plan(topo, wl, SchedPolicy::SingleCcx);
    assert(plan.workers() == 4);
    for (auto& c : plan.chunks) assert(c.ccx == 0);
  }

  // SMT: physical first, siblings only when allowed and requested past 8.
  {
    Workload wl; wl.items = 1600; wl.requested_threads = 16;
    auto no_smt = make_plan(topo, wl, SchedPolicy::Spread);
    assert(no_smt.workers() == 8);
    for (auto& c : no_smt.chunks) assert(!c.smt_sibling);
    wl.allow_smt = true;
    auto smt = make_plan(topo, wl, SchedPolicy::Spread);
    assert(smt.workers() == 16);
    for (unsigned i = 0; i < 8; ++i) assert(!smt.chunks[i].smt_sibling);
    for (unsigned i = 8; i < 16; ++i) assert(smt.chunks[i].smt_sibling);
  }

  // Recommendation follows the working set vs one CCX's L3 (16 MiB).
  {
    Workload small; small.items = 1024; small.bytes_per_item = 1024;  // 1 MiB
    assert(recommend_policy(topo, small) == SchedPolicy::Compact);
    assert(make_plan(topo, small, SchedPolicy::Compact).fits_single_ccx_l3);
    Workload big; big.items = 65536; big.bytes_per_item = 1024;       // 64 MiB
    assert(recommend_policy(topo, big) == SchedPolicy::Spread);
    assert(!make_plan(topo, big, SchedPolicy::Spread).fits_single_ccx_l3);
    Workload unknown; unknown.items = 1024;  // bytes unknown -> spread
    assert(recommend_policy(topo, unknown) == SchedPolicy::Spread);
  }

  // Workers never exceed items (no empty-slice workers for tiny work).
  {
    Workload wl; wl.items = 3; wl.requested_threads = 8;
    auto plan = make_plan(topo, wl, SchedPolicy::Spread);
    assert(plan.workers() == 3 && plan.covers_exactly(3));
  }

  std::cout << "EXECUTION PLAN TESTS PASS\n";
  return 0;
}
