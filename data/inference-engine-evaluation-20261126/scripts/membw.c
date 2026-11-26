// Lesebandbreite des DRAM, AVX2, n Threads (OpenMP), Puffer 4 GiB (>> 20 MiB L3).
// gcc -O3 -march=native -fopenmp membw.c -o membw ; ./membw 1 2 4 6 8 10 12 16 20
// Misst reine Lese-Bandbreite (Summe über 256-bit-Loads), wie es ein bandbreitengebundener
// Dot-Product-Kernel bestenfalls erreicht. Bindung: OMP_PROC_BIND/OMP_PLACES von außen.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int argc,char**argv){
  size_t bytes=(size_t)4<<30; size_t n=bytes/32;
  __m256i* a=aligned_alloc(64,bytes);
  #pragma omp parallel for schedule(static)
  for(size_t i=0;i<n;i++) a[i]=_mm256_set1_epi64x(i);
  for(int k=1;k<argc;k++){
    int th=atoi(argv[k]); omp_set_num_threads(th);
    double best=0;
    for(int rep=0;rep<5;rep++){
      volatile long long sink=0; double t0=now();
      #pragma omp parallel
      { __m256i s0=_mm256_setzero_si256(),s1=s0,s2=s0,s3=s0;
        #pragma omp for schedule(static)
        for(size_t i=0;i<n;i+=4){ s0=_mm256_add_epi64(s0,a[i]); s1=_mm256_add_epi64(s1,a[i+1]);
                                  s2=_mm256_add_epi64(s2,a[i+2]); s3=_mm256_add_epi64(s3,a[i+3]); }
        s0=_mm256_add_epi64(_mm256_add_epi64(s0,s1),_mm256_add_epi64(s2,s3));
        long long x[4]; _mm256_storeu_si256((__m256i*)x,s0);
        #pragma omp atomic
        sink+=x[0]+x[1]+x[2]+x[3]; }
      double dt=now()-t0, gbs=bytes/dt/1e9; if(gbs>best) best=gbs;
    }
    printf("threads %2d  read %.2f GB/s (best of 5, 4 GiB)\n",th,best); fflush(stdout);
  }
  return 0;
}
