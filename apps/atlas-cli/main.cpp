#include "atlas/atlas.hpp"
#include <cstdlib>
#include <iostream>
#include <string>
int main(int argc,char**argv){
 std::string cmd=argc>1?argv[1]:"info";
 if(cmd=="version"){std::cout<<"atlas "<<atlas::version()<<"\n";return 0;}
 if(cmd=="info"||cmd=="topology"){auto t=atlas::detect_topology();
   std::cout<<t.to_json()<<"\ndispatch="<<atlas::dispatch_name()<<"\n";
   std::cout<<"theoretical_fp32_8c_4.45ghz="<<atlas::theoretical_gflops_fp32(8,4.45)<<" GFLOPS\n";
   std::cout<<"theoretical_fp64_8c_4.45ghz="<<atlas::theoretical_gflops_fp64(8,4.45)<<" GFLOPS\n";return 0;}
 if(cmd=="validate"){std::string r;bool ok=atlas::validate(&r);std::cout<<r;return ok?0:1;}
 if(cmd=="benchmark"){std::size_t n=argc>2?std::strtoull(argv[2],nullptr,10):512;
   unsigned th=argc>3?(unsigned)std::atoi(argv[3]):0;
   if(!th) th=atlas::detect_topology().logical;
   std::cout<<atlas::BenchResult::csv_header()<<"\n";
   std::cout<<atlas::bench_gemm_f32(n,th).to_csv()<<"\n";
   std::cout<<atlas::bench_gemm_f64(n,th).to_csv()<<"\n";return 0;}
 std::cerr<<"usage: atlas info|topology|benchmark [n] [threads]|validate|version\n";return 2;
}
