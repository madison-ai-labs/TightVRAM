// Phase G Lastgenerator: H2D-Kopien in Expertengröße mit vorgegebener Rate aus gepinntem Host-Speicher.
// Quelle groß (DRAM) oder klein (L3-resident) trennt DRAM-Konkurrenz von PCIe-/Kopier-Engine-Effekten.
//   contend --rate-gbs R (0 = so schnell wie möglich) --src-mib S --seconds T [--chunk B] [--cpu-threads N --cpu-mib M]
// --cpu-threads: statt/zusätzlich CPU-Lesestrom (Kontrolle: DRAM-Last ohne PCIe). Ausgabe: eine JSON-Zeile auf stdout.
// Build: nvcc -O3 -arch=sm_86 -ccbin g++-13 -Xcompiler -march=native contend.cu -o contend -lpthread
#include <cuda_runtime.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <algorithm>
#include <vector>
#include <atomic>

static double now() { timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static std::atomic<int> stop_cpu{0};
struct CpuArg { const char *buf; size_t n; double bytes; };
static void *cpu_reader(void *p) {
  CpuArg *a = (CpuArg *)p; const unsigned long long *w = (const unsigned long long *)a->buf; size_t nw = a->n / 8;
  unsigned long long a0 = 0, a1 = 0, a2 = 0, a3 = 0; double b = 0;
  while (!stop_cpu.load(std::memory_order_relaxed)) {
    for (size_t i = 0; i + 4 <= nw; i += 4) { a0 += w[i]; a1 += w[i + 1]; a2 += w[i + 2]; a3 += w[i + 3]; }
    b += a->n;
  }
  volatile unsigned long long s = a0 + a1 + a2 + a3; (void)s; a->bytes = b; return NULL;
}

int main(int argc, char **argv) {
  double rate = 0, secs = 10; size_t src_mib = 2048, chunk = 1920000; int cpu_threads = 0; size_t cpu_mib = 1024;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rate-gbs")) rate = atof(argv[++i]);
    else if (!strcmp(argv[i], "--src-mib")) src_mib = atol(argv[++i]);
    else if (!strcmp(argv[i], "--seconds")) secs = atof(argv[++i]);
    else if (!strcmp(argv[i], "--chunk")) chunk = atol(argv[++i]);
    else if (!strcmp(argv[i], "--cpu-threads")) cpu_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--cpu-mib")) cpu_mib = atol(argv[++i]);
  }
  std::vector<pthread_t> th(cpu_threads); std::vector<CpuArg> ca(cpu_threads);
  for (int t = 0; t < cpu_threads; t++) {
    char *b = (char *)aligned_alloc(64, cpu_mib << 20); memset(b, t + 1, cpu_mib << 20);
    ca[t] = {b, cpu_mib << 20, 0}; pthread_create(&th[t], NULL, cpu_reader, &ca[t]);
  }
  size_t src_bytes = src_mib << 20; char *h = NULL, *d = NULL; size_t dev_bytes = 256u << 20;
  bool copies = rate >= 0 && src_mib > 0;
  std::vector<double> lat; double t0 = now(), t_end = t0 + secs, copied = 0; long n = 0;
  if (copies) {
    cudaHostAlloc(&h, src_bytes, cudaHostAllocDefault); memset(h, 7, src_bytes);
    cudaMalloc(&d, dev_bytes);
    cudaStream_t s; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    size_t off = 0, doff = 0; t0 = now(); t_end = t0 + secs;
    while (now() < t_end) {
      if (rate > 0) { double due = t0 + (n * (double)chunk) / (rate * 1e9); while (now() < due) {} }
      if (off + chunk > src_bytes) off = 0;
      if (doff + chunk > dev_bytes) doff = 0;
      cudaEventRecord(e0, s);
      cudaMemcpyAsync(d + doff, h + off, chunk, cudaMemcpyHostToDevice, s);
      cudaEventRecord(e1, s); cudaEventSynchronize(e1);
      float ms; cudaEventElapsedTime(&ms, e0, e1); lat.push_back(ms);
      off += chunk; doff += chunk; copied += chunk; n++;
    }
  } else {
    while (now() < t_end) { timespec ts{0, 10000000}; nanosleep(&ts, NULL); }
  }
  double el = now() - t0;
  stop_cpu = 1; double cpub = 0;
  for (int t = 0; t < cpu_threads; t++) { pthread_join(th[t], NULL); cpub += ca[t].bytes; }
  std::sort(lat.begin(), lat.end());
  auto q = [&](double p) { return lat.empty() ? 0.0 : lat[std::min(lat.size() - 1, (size_t)(p * lat.size()))]; };
  printf("{\"rate_target_gbs\":%.3f,\"src_mib\":%zu,\"chunk\":%zu,\"seconds\":%.3f,\"copies\":%ld,\"h2d_gbs\":%.3f,"
         "\"lat_ms_p50\":%.4f,\"lat_ms_p90\":%.4f,\"lat_ms_p99\":%.4f,\"copy_gbs_while_busy\":%.3f,\"cpu_threads\":%d,\"cpu_read_gbs\":%.3f}\n",
         rate, src_mib, chunk, el, n, copied / el / 1e9, q(.5), q(.9), q(.99),
         lat.empty() ? 0.0 : chunk / (q(.5) * 1e-3) / 1e9, cpu_threads, cpub / el / 1e9);
  return 0;
}
