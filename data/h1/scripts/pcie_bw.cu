// H2D/D2H-Bandbreite, gepinnt (cudaHostAlloc) und pageable (malloc), Blockgrößen 1 MiB..512 MiB.
// nvcc -O2 -arch=sm_86 -ccbin g++-13 pcie_bw.cu -o pcie_bw ; ./pcie_bw
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("CUDA %s @%d\n",cudaGetErrorString(e),__LINE__);exit(1);}}while(0)
static float run(void*dst,const void*src,size_t n,cudaMemcpyKind k,int reps){
  cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaMemcpy(dst,src,n,k));
  CK(cudaEventRecord(a)); for(int i=0;i<reps;i++) CK(cudaMemcpyAsync(dst,src,n,k)); CK(cudaEventRecord(b));
  CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b)); return (float)n*reps/(ms*1e-3)/1e9;
}
int main(){
  size_t maxn=(size_t)512<<20; void *d,*hp,*hu;
  CK(cudaMalloc(&d,maxn)); CK(cudaHostAlloc(&hp,maxn,cudaHostAllocDefault)); hu=malloc(maxn);
  memset(hp,1,maxn); memset(hu,1,maxn);
  printf("%10s %10s %10s %10s %10s\n","MiB","H2D_pin","H2D_page","D2H_pin","D2H_page");
  for(size_t n=(size_t)1<<20;n<=maxn;n*=4){
    int reps = n<(64u<<20)?50:8;
    printf("%10zu %10.2f %10.2f %10.2f %10.2f\n",n>>20,
      run(d,hp,n,cudaMemcpyHostToDevice,reps),run(d,hu,n,cudaMemcpyHostToDevice,reps),
      run(hp,d,n,cudaMemcpyDeviceToHost,reps),run(hu,d,n,cudaMemcpyDeviceToHost,reps));
  }
  int lw=0; return 0;
}
