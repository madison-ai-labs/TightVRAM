// Hugepages zur Laufzeit: memfd MFD_HUGETLB aus Surplus-Seiten (nr_hugepages=0, nr_overcommit_hugepages=N).
// Misst mmap (dort reserviert der Kernel die Seiten), fill, cudaHostRegister, H2D, und ob die Seiten nach close()
// wieder an das System zurueckgehen (HugePages_Surp -> 0).   nvcc -O2 -o hp hp.cu
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <ctime>
#include <sys/mman.h>
#include <unistd.h>
#include <cuda_runtime.h>
static double now(){ timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void mi(const char*tag){ FILE*f=fopen("/proc/meminfo","r"); char l[256]; printf("  [%s]",tag);
  while(fgets(l,sizeof l,f)) if(!strncmp(l,"HugePages_Total",15)||!strncmp(l,"HugePages_Surp",14)||!strncmp(l,"MemFree",7)||!strncmp(l,"Cached",6)){ l[strcspn(l,"\n")]=0; char*s=l; while(*s&&*s!=':')s++; *s=0; printf(" %s=%s",l,s+1+strspn(s+1," ")); }
  printf("\n"); fclose(f); }
int main(int argc,char**argv){
  size_t n=(size_t)(atof(argc>1?argv[1]:"20.21")*1e9); n=(n+(2u<<20)-1)&~(size_t)((2u<<20)-1);
  printf("size %.2f GB = %zu Hugepages\n",n/1e9,n>>21); mi("vorher");
  double t=now(); int huge=!getenv("NOHUGE"); int fd=memfd_create("experten",(huge?MFD_HUGETLB:0)|MFD_CLOEXEC);
  if(fd<0||ftruncate(fd,n)){ printf("memfd/ftruncate FAIL %s\n",strerror(errno)); return 1; }
  void*p=mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0); double tm=now()-t;
  if(p==MAP_FAILED){ printf("mmap FAIL %s nach %.3f s\n",strerror(errno),tm); mi("nach FAIL"); return 2; }
  printf("mmap (Reservierung) %.3f s\n",tm); mi("nach mmap");
  t=now(); for(size_t o=0;o<n;o+=4096) ((volatile char*)p)[o]=1; double tf=now()-t;
  printf("fill %.3f s (%.1f GB/s)\n",tf,n/1e9/tf); mi("nach fill");
  size_t ch=getenv("CHUNK_GB")?(size_t)(atof(getenv("CHUNK_GB"))*(1ull<<30)):n; ch=(ch+(2u<<20)-1)&~(size_t)((2u<<20)-1);
  t=now(); cudaError_t e=cudaSuccess; size_t nreg=0;
  for(size_t o=0;o<n&&!e;o+=ch){ size_t l=o+ch>n?n-o:ch; e=cudaHostRegister((char*)p+o,l,cudaHostRegisterDefault); if(!e) nreg++; }
  double tr=now()-t;
  if(e){ printf("register FAIL %s nach %zu Stuecken a %.2f GiB\n",cudaGetErrorString(e),nreg,ch/1073741824.0); cudaGetLastError(); }
  else { void*d; size_t m=1ull<<30; cudaMalloc(&d,m); cudaMemcpy(d,p,m,cudaMemcpyHostToDevice); cudaDeviceSynchronize();
    t=now(); for(size_t o=0;o+m<=n;o+=m) cudaMemcpy(d,(char*)p+o,m,cudaMemcpyHostToDevice); cudaDeviceSynchronize(); double th=now()-t;
    printf("register %.3f s (%zu Stuecke)  h2d %.2f GB/s\n",tr,nreg,(n/m)*m/1e9/th);
    if(nreg>1){ size_t m2=256u<<20; char*q=(char*)p+ch-m2/2; t=now(); for(int k=0;k<8;k++) cudaMemcpy(d,q,m2,cudaMemcpyHostToDevice);
      cudaDeviceSynchronize(); double tx=now()-t; e=cudaGetLastError(); printf("  ueber Stueckgrenze: h2d %.2f GB/s %s\n",8*m2/1e9/tx,e?cudaGetErrorString(e):"ok"); }
    cudaFree(d); for(size_t o=0;o<n;o+=ch) cudaHostUnregister((char*)p+o); }
  t=now(); munmap(p,n); close(fd); printf("munmap+close %.3f s\n",now()-t); mi("nach close");
  return 0; }
