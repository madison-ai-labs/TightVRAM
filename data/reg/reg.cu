// Machbarkeitstest Ideen 1/3/4 aus docs/idee-schnelleres-laden.md: cudaHostRegister auf memfd (4K, THP, hugetlb)
// und auf ein Datei-mmap der GGUF; Registrierzeit und H2D-Rate, Vergleich cudaHostAlloc.
// Aufruf: reg <GiB> <gguf>
#include <cuda_runtime.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <chrono>
static double now(){ return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void *dbuf; static const size_t DB = 256ull<<20;
static double h2d(void *h, size_t n){
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  for (size_t o=0;o<n && o<DB*2;o+=DB) cudaMemcpy(dbuf,(char*)h+o,DB,cudaMemcpyHostToDevice);
  cudaEventRecord(a);
  for (size_t o=0;o+DB<=n;o+=DB) cudaMemcpyAsync(dbuf,(char*)h+o,DB,cudaMemcpyHostToDevice);
  cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
  cudaError_t e=cudaGetLastError(); if(e) { printf("  h2d err %s\n",cudaGetErrorString(e)); return 0; }
  return (n/DB*DB)/1e9/(ms/1e3);
}
static void reg(const char *name, void *p, size_t n, unsigned flags){
  double t=now(); cudaError_t e=cudaHostRegister(p,n,flags); double tr=now()-t;
  if(e){ printf("%-22s register FAIL %s (%.3f s)\n",name,cudaGetErrorString(e),tr); cudaGetLastError(); return; }
  double bw=h2d(p,n);
  t=now(); cudaHostUnregister(p); double tu=now()-t;
  printf("%-22s register %.3f s (%.1f GB/s)  h2d %.2f GB/s  unregister %.3f s\n",name,tr,n/1e9/tr,bw,tu);
}
static void memfd_case(const char *name, size_t n, unsigned mfd_flags, bool thp){
  int fd=memfd_create(name,mfd_flags); if(fd<0){ printf("%-22s memfd_create FAIL %s\n",name,strerror(errno)); return; }
  if(ftruncate(fd,n)){ printf("%-22s ftruncate FAIL %s\n",name,strerror(errno)); close(fd); return; }
  void *p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0); if(p==MAP_FAILED){ printf("%-22s mmap FAIL %s\n",name,strerror(errno)); close(fd); return; }
  if(thp) madvise(p,n,MADV_HUGEPAGE);
  double t=now(); for(size_t o=0;o<n;o+=4096) ((volatile char*)p)[o]=1; double tf=now()-t;
  printf("%-22s fill %.3f s (%.1f GB/s)\n",name,tf,n/1e9/tf);
  reg(name,p,n,cudaHostRegisterDefault);
  // simulierter Neustart: gleiche Seiten aus dem FD neu mappen und registrieren
  munmap(p,n); p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
  char nm[64]; snprintf(nm,sizeof nm,"%s re-mmap",name); reg(nm,p,n,cudaHostRegisterDefault);
  munmap(p,n); close(fd);
}
int main(int argc,char**argv){
  size_t n=(size_t)atof(argc>1?argv[1]:"2")*(1ull<<30); const char *gguf=argc>2?argv[2]:nullptr;
  cudaFree(0); cudaMalloc(&dbuf,DB);
  printf("size %.2f GB\n",n/1e9);
  { void *h; double t=now(); cudaError_t e=cudaHostAlloc(&h,n,cudaHostAllocDefault); double ta=now()-t;
    if(e) printf("cudaHostAlloc FAIL %s\n",cudaGetErrorString(e));
    else { printf("%-22s alloc %.3f s (%.1f GB/s)  h2d %.2f GB/s\n","cudaHostAlloc",ta,n/1e9/ta,h2d(h,n)); t=now(); cudaFreeHost(h); printf("%-22s free %.3f s\n","cudaHostAlloc",now()-t); } }
  memfd_case("memfd-4k",n,0,false);
  memfd_case("memfd-thp",n,0,true);
  memfd_case("memfd-hugetlb",n,MFD_HUGETLB,false);
  if(gguf){
    int fd=open(gguf,O_RDONLY); off_t off=1ull<<30;  // 1 GiB in die Datei, 4K-ausgerichtet
    void *p=mmap(nullptr,n,PROT_READ,MAP_SHARED,fd,off);
    double t=now(); for(size_t o=0;o<n;o+=4096) (void)((volatile char*)p)[o]; printf("%-22s fault-in %.3f s\n","gguf-mmap",now()-t);
    reg("gguf-mmap ro",p,n,cudaHostRegisterReadOnly);
    reg("gguf-mmap default",p,n,cudaHostRegisterDefault);
    munmap(p,n); close(fd);
  }
  return 0;
}
