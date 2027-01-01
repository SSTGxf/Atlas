#include "atlas/atlas.hpp"
#include <algorithm>
#include <cstring>
#include <vector>
#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define ATLAS_AVX2 1
#endif
namespace atlas {
// Scalar references (always available, correctness fallback)
static double dot_f32_scalar(const float* a, const float* b, std::size_t n) {
  double s0=0,s1=0,s2=0,s3=0; std::size_t i=0;
  for (; i+4<=n; i+=4){s0+=(double)a[i]*b[i];s1+=(double)a[i+1]*b[i+1];s2+=(double)a[i+2]*b[i+2];s3+=(double)a[i+3]*b[i+3];}
  for (; i<n; i++) s0+=(double)a[i]*b[i];
  return (s0+s1)+(s2+s3);
}
static double dot_f64_scalar(const double* a, const double* b, std::size_t n) {
  double s0=0,s1=0; std::size_t i=0;
  for (; i+2<=n; i+=2){s0+=a[i]*b[i];s1+=a[i+1]*b[i+1];}
  for (; i<n; i++) s0+=a[i]*b[i];
  return s0+s1;
}
#ifdef ATLAS_AVX2
static double dot_f32_avx2(const float* a, const float* b, std::size_t n) {
  __m256 s0=_mm256_setzero_ps(), s1=_mm256_setzero_ps(), s2=_mm256_setzero_ps(), s3=_mm256_setzero_ps();
  std::size_t i=0;
  for (; i+32<=n; i+=32){
    s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
    s1=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+8),_mm256_loadu_ps(b+i+8),s1);
    s2=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+16),_mm256_loadu_ps(b+i+16),s2);
    s3=_mm256_fmadd_ps(_mm256_loadu_ps(a+i+24),_mm256_loadu_ps(b+i+24),s3);
  }
  for (; i+8<=n; i+=8) s0=_mm256_fmadd_ps(_mm256_loadu_ps(a+i),_mm256_loadu_ps(b+i),s0);
  __m256 s=_mm256_add_ps(_mm256_add_ps(s0,s1),_mm256_add_ps(s2,s3));
  __m128 lo=_mm256_castps256_ps128(s), hi=_mm256_extractf128_ps(s,1);
  __m128 sum=_mm_add_ps(lo,hi); sum=_mm_hadd_ps(sum,sum); sum=_mm_hadd_ps(sum,sum);
  double total=_mm_cvtss_f32(sum);
  for (; i<n; i++) total+=(double)a[i]*b[i];
  return total;
}
static double dot_f64_avx2(const double* a, const double* b, std::size_t n) {
  __m256d s0=_mm256_setzero_pd(), s1=_mm256_setzero_pd();
  std::size_t i=0;
  for (; i+8<=n; i+=8){
    s0=_mm256_fmadd_pd(_mm256_loadu_pd(a+i),_mm256_loadu_pd(b+i),s0);
    s1=_mm256_fmadd_pd(_mm256_loadu_pd(a+i+4),_mm256_loadu_pd(b+i+4),s1);
  }
  for (; i+4<=n; i+=4) s0=_mm256_fmadd_pd(_mm256_loadu_pd(a+i),_mm256_loadu_pd(b+i),s0);
  __m256d s=_mm256_add_pd(s0,s1);
  __m128d lo=_mm256_castpd256_pd128(s), hi=_mm256_extractf128_pd(s,1);
  __m128d sum=_mm_add_pd(lo,hi); sum=_mm_hadd_pd(sum,sum);
  double total=_mm_cvtsd_f64(sum);
  for (; i<n; i++) total+=a[i]*b[i];
  return total;
}
#endif
static bool avx2_ok() { static bool v=[]{auto t=detect_topology(); return t.avx2&&t.fma;}(); return v; }
double dot_f32(const float* a,const float* b,std::size_t n){
#ifdef ATLAS_AVX2
  if (avx2_ok()) return dot_f32_avx2(a,b,n);
#endif
  return dot_f32_scalar(a,b,n);
}
double dot_f64(const double* a,const double* b,std::size_t n){
#ifdef ATLAS_AVX2
  if (avx2_ok()) return dot_f64_avx2(a,b,n);
#endif
  return dot_f64_scalar(a,b,n);
}
void axpy_f32(float alpha,const float* x,float* y,std::size_t n){
#ifdef ATLAS_AVX2
  if (avx2_ok()){ __m256 a=_mm256_set1_ps(alpha); std::size_t i=0;
    for(;i+8<=n;i+=8) _mm256_storeu_ps(y+i,_mm256_fmadd_ps(a,_mm256_loadu_ps(x+i),_mm256_loadu_ps(y+i)));
    for(;i<n;i++) y[i]+=alpha*x[i]; return; }
#endif
  for(std::size_t i=0;i<n;i++) y[i]+=alpha*x[i];
}
void gemv_f32(const float* A,const float* x,float* y,std::size_t m,std::size_t n,ThreadPool* pool){
  auto work=[&](std::size_t b,std::size_t e){ for(std::size_t i=b;i<e;i++) y[i]=(float)dot_f32(A+i*n,x,n); };
  if(pool) pool->parallel_for(m,work); else work(0,m);
}
// Cache-blocked GEMM: pack B panel (KC x NC), row blocks across threads.
template<typename T>
static void gemm_impl(const T* A,const T* B,T* C,std::size_t m,std::size_t n,std::size_t k,ThreadPool* pool){
  std::fill(C,C+m*n,T(0));
  constexpr std::size_t MC=64, NC=256, KC=256;
  std::vector<T> packed(KC*NC);
  for(std::size_t jc=0;jc<n;jc+=NC){
    std::size_t nc=std::min(NC,n-jc);
    for(std::size_t pc=0;pc<k;pc+=KC){
      std::size_t kc=std::min(KC,k-pc);
      for(std::size_t q=0;q<kc;q++) std::memcpy(&packed[q*nc],&B[(pc+q)*n+jc],nc*sizeof(T));
      auto rows=[&](std::size_t b,std::size_t e){
#ifdef ATLAS_AVX2
        if constexpr (sizeof(T)==4) {
          for(std::size_t i=b;i<e;i+=4){
            std::size_t rows_here=std::min<std::size_t>(4,e-i);
            for(std::size_t j=0;j<nc;j+=8){
              std::size_t cols=std::min<std::size_t>(8,nc-j);
              if(rows_here==4 && cols==8){
                __m256 c0=_mm256_loadu_ps((float*)&C[(i)*n+jc+j]);
                __m256 c1=_mm256_loadu_ps((float*)&C[(i+1)*n+jc+j]);
                __m256 c2=_mm256_loadu_ps((float*)&C[(i+2)*n+jc+j]);
                __m256 c3=_mm256_loadu_ps((float*)&C[(i+3)*n+jc+j]);
                for(std::size_t q=0;q<kc;q++){
                  __m256 bv=_mm256_loadu_ps((const float*)&packed[q*nc+j]);
                  c0=_mm256_fmadd_ps(_mm256_set1_ps((float)A[i*k+pc+q]),bv,c0);
                  c1=_mm256_fmadd_ps(_mm256_set1_ps((float)A[(i+1)*k+pc+q]),bv,c1);
                  c2=_mm256_fmadd_ps(_mm256_set1_ps((float)A[(i+2)*k+pc+q]),bv,c2);
                  c3=_mm256_fmadd_ps(_mm256_set1_ps((float)A[(i+3)*k+pc+q]),bv,c3);
                }
                _mm256_storeu_ps((float*)&C[i*n+jc+j],c0);
                _mm256_storeu_ps((float*)&C[(i+1)*n+jc+j],c1);
                _mm256_storeu_ps((float*)&C[(i+2)*n+jc+j],c2);
                _mm256_storeu_ps((float*)&C[(i+3)*n+jc+j],c3);
              } else {
                for(std::size_t r=0;r<rows_here;r++) for(std::size_t q=0;q<kc;q++){
                  T aik=A[(i+r)*k+pc+q];
                  for(std::size_t jj=0;jj<cols;jj++) C[(i+r)*n+jc+j+jj]+=aik*packed[q*nc+j+jj];
                }
              }
            }
          }
          return;
        }
#endif
        for(std::size_t i=b;i<e;i++){
          T* __restrict crow=&C[i*n+jc];
          for(std::size_t q=0;q<kc;q++){
            T aik=A[i*k+pc+q]; const T* __restrict brow=&packed[q*nc];
            for(std::size_t j=0;j<nc;j++) crow[j]+=aik*brow[j];
          }
        }
      };
      if(pool && m>=64) pool->parallel_for(m,rows); else rows(0,m);
    }
  }
}
void gemm_f32(const float* A,const float* B,float* C,std::size_t m,std::size_t n,std::size_t k,ThreadPool* p){gemm_impl<float>(A,B,C,m,n,k,p);}
void gemm_f64(const double* A,const double* B,double* C,std::size_t m,std::size_t n,std::size_t k,ThreadPool* p){gemm_impl<double>(A,B,C,m,n,k,p);}
} // namespace atlas
