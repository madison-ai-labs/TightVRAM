// Welche Kombination aus memfd-Seal, Mapping und cudaHostRegister-Flag geht? 1 GiB, ein Stueck.
// nvcc -O2 -o seal seal.cu
#include <cstdio>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cuda_runtime.h>
static const size_t N = 1ull << 30;
static int mk(unsigned seals) {
  int fd = memfd_create("t", MFD_CLOEXEC | MFD_ALLOW_SEALING);
  ftruncate(fd, N); fallocate(fd, 0, 0, N);
  char *p = (char *) mmap(nullptr, N, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  memset(p, 1, N); munmap(p, N);
  if (seals && fcntl(fd, F_ADD_SEALS, seals)) printf("  F_ADD_SEALS 0x%x: %s\n", seals, strerror(errno));
  return fd;
}
static void probe(const char *name, unsigned seals, int prot, unsigned flags, bool mprot_ro) {
  int fd = mk(seals);
  void *p = mmap(nullptr, N, prot, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) { printf("%-44s mmap: %s\n", name, strerror(errno)); close(fd); return; }
  cudaError_t e = cudaHostRegister(p, N, flags);
  if (e) { printf("%-44s register: %s\n", name, cudaGetErrorString(e)); cudaGetLastError(); munmap(p, N); close(fd); return; }
  if (mprot_ro && mprotect(p, N, PROT_READ)) printf("  mprotect: %s\n", strerror(errno));
  void *d; cudaMalloc(&d, N); cudaMemcpy(d, p, N, cudaMemcpyHostToDevice); cudaDeviceSynchronize();
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  cudaEventRecord(a); for (int i = 0; i < 4; i++) cudaMemcpyAsync(d, p, N, cudaMemcpyHostToDevice); cudaEventRecord(b);
  cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
  e = cudaGetLastError();
  printf("%-44s ok, h2d %.2f GB/s %s\n", name, 4 * N / 1e9 / (ms / 1e3), e ? cudaGetErrorString(e) : "");
  cudaFree(d); cudaHostUnregister(p); munmap(p, N); close(fd);
}
int main() {
  int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrHostRegisterReadOnlySupported, 0);
  printf("cudaDevAttrHostRegisterReadOnlySupported = %d\n", v);
  const unsigned SZ = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
  probe("RW, default", 0, PROT_READ | PROT_WRITE, cudaHostRegisterDefault, false);
  probe("RW, ReadOnly-Flag", 0, PROT_READ | PROT_WRITE, cudaHostRegisterReadOnly, false);
  probe("FUTURE_WRITE, PROT_READ, default", SZ | F_SEAL_FUTURE_WRITE, PROT_READ, cudaHostRegisterDefault, false);
  probe("WRITE, PROT_READ, default", SZ | F_SEAL_WRITE, PROT_READ, cudaHostRegisterDefault, false);
  probe("SHRINK|GROW|SEAL, RW, default, dann mprotect RO", SZ, PROT_READ | PROT_WRITE, cudaHostRegisterDefault, true);
  probe("SHRINK|GROW|SEAL, RW, Portable, mprotect RO", SZ, PROT_READ | PROT_WRITE, cudaHostRegisterPortable, true);
  return 0;
}
