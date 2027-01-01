#include "atlas/atlas.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
int main(){
 std::string r; bool ok=atlas::validate(&r); std::cout<<r; assert(ok);
 atlas::Arena arena(4096); void* p=arena.allocate(100,64); assert(p&&((uintptr_t)p%64==0));
 assert(arena.allocate(100000)==nullptr); arena.reset(); assert(arena.used()==0);
 atlas::ThreadPool pool(4); std::vector<int> v(10000,0);
 pool.parallel_for(v.size(),[&](std::size_t b,std::size_t e){for(std::size_t i=b;i<e;i++)v[i]=1;});
 for(int x:v) assert(x==1);
 std::string why;
 assert(atlas::catalyst_accept({"a",1.0,0.9,0.0,true},&why));
 assert(!atlas::catalyst_accept({"b",1.0,0.995,0.0,true},&why));
 assert(!atlas::catalyst_accept({"c",1.0,0.9,0.0,false},&why));
 assert(std::abs(atlas::theoretical_gflops_fp32(8,4.45)-1139.2)<0.01);
 assert(std::abs(atlas::theoretical_gflops_fp64(8,4.45)-569.6)<0.01);
 std::cout<<"ALL TESTS PASS\n"; return 0;
}
