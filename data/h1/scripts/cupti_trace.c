// Phase G: CUPTI-Aktivitäts-Tracer als CUDA-Injection (CUDA_INJECTION64_PATH), keine Änderung an der Engine.
// Zeichnet GPU-Kernel, Kopien, Memsets und (Modus full) Runtime-/Driver-API-Aufrufe und Syncs mit Zeitstempeln auf.
// Aktiv ab cuInit (Graphs werden so auch instrumentiert), geschrieben werden nur Datensätze in Fenstern:
// Fenster offen, solange die Datei $CUPTI_CTL existiert (Polling 2 ms). Ausgabe TSV in $CUPTI_OUT.
//   K start end dev ctx stream corr graphId name
//   M start end bytes copyKind srcKind dstKind stream corr       (copyKind 1=HtoD 2=DtoH 8=DtoD 10=PtoP; Kind 1=pageable 2=pinned 3=device)
//   S start end type stream event corr                          (Synchronization; type 1=event 2=stream-wait 3=stream 4=ctx)
//   R/D start end tid cbid corr                                 (Runtime/Driver-API)
//   W on|off cupti_ts realtime_ns monotonic_ns                  (Fenstergrenzen, Uhrenabgleich)
// Modus: CUPTI_KINDS=gpu (K,M,Memset) | full (zusätzlich R,D,S). Build:
//   gcc -O2 -shared -fPIC cupti_trace.c -o cupti_trace.so -lcupti -lpthread
#include <cupti.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define BUF (16u << 20)
#define MAXW 4096
static FILE *out;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static uint64_t won[MAXW], woff[MAXW];
static volatile int nw = 0, open_ = 0;
static unsigned long long dropped_total = 0, kept = 0, seen = 0;

static int inwin(uint64_t t) {
  int n = nw;
  for (int i = n - 1; i >= 0; i--) {
    if (t >= won[i] && (t <= woff[i] || (i == n - 1 && open_))) return 1;
    if (t > woff[i] && !(i == n - 1 && open_)) return 0;  // Fenster sind zeitlich geordnet
  }
  return 0;
}

static void CUPTIAPI breq(uint8_t **b, size_t *sz, size_t *maxrec) {
  *b = aligned_alloc(8, BUF); *sz = BUF; *maxrec = 0;
}

static void CUPTIAPI bdone(CUcontext c, uint32_t sid, uint8_t *b, size_t sz, size_t valid) {
  CUpti_Activity *r = NULL;
  pthread_mutex_lock(&mu);
  while (cuptiActivityGetNextRecord(b, valid, &r) == CUPTI_SUCCESS) {
    seen++;
    switch (r->kind) {
    case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
    case CUPTI_ACTIVITY_KIND_KERNEL: {
      CUpti_ActivityKernel9 *k = (CUpti_ActivityKernel9 *)r;
      if (!inwin(k->start)) break;
      kept++;
      fprintf(out, "K\t%llu\t%llu\t%u\t%u\t%u\t%u\t%u\t%s\n", (unsigned long long)k->start, (unsigned long long)k->end,
              k->deviceId, k->contextId, k->streamId, k->correlationId, k->graphId, k->name ? k->name : "?");
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMCPY: {
      CUpti_ActivityMemcpy5 *m = (CUpti_ActivityMemcpy5 *)r;
      if (!inwin(m->start)) break;
      kept++;
      fprintf(out, "M\t%llu\t%llu\t%llu\t%u\t%u\t%u\t%u\t%u\n", (unsigned long long)m->start, (unsigned long long)m->end,
              (unsigned long long)m->bytes, m->copyKind, m->srcKind, m->dstKind, m->streamId, m->correlationId);
      break;
    }
    case CUPTI_ACTIVITY_KIND_MEMSET: {
      CUpti_ActivityMemset4 *m = (CUpti_ActivityMemset4 *)r;
      if (!inwin(m->start)) break;
      kept++;
      fprintf(out, "E\t%llu\t%llu\t%llu\t%u\t%u\n", (unsigned long long)m->start, (unsigned long long)m->end,
              (unsigned long long)m->bytes, m->streamId, m->correlationId);
      break;
    }
    case CUPTI_ACTIVITY_KIND_SYNCHRONIZATION: {
      CUpti_ActivitySynchronization *s = (CUpti_ActivitySynchronization *)r;
      if (!inwin(s->start)) break;
      kept++;
      fprintf(out, "S\t%llu\t%llu\t%u\t%u\t%u\t%u\n", (unsigned long long)s->start, (unsigned long long)s->end,
              (unsigned)s->type, s->streamId, s->cudaEventId, s->correlationId);
      break;
    }
    case CUPTI_ACTIVITY_KIND_RUNTIME:
    case CUPTI_ACTIVITY_KIND_DRIVER: {
      CUpti_ActivityAPI *a = (CUpti_ActivityAPI *)r;
      if (!inwin(a->start)) break;
      kept++;
      fprintf(out, "%c\t%llu\t%llu\t%u\t%u\t%u\n", r->kind == CUPTI_ACTIVITY_KIND_RUNTIME ? 'R' : 'D',
              (unsigned long long)a->start, (unsigned long long)a->end, a->threadId, a->cbid, a->correlationId);
      break;
    }
    default: break;
    }
  }
  size_t dr = 0;
  cuptiActivityGetNumDroppedRecords(c, sid, &dr);
  if (dr) { dropped_total += dr; fprintf(out, "X\tdropped\t%zu\n", dr); }
  fflush(out);
  pthread_mutex_unlock(&mu);
  free(b);
}

static uint64_t ns(clockid_t c) { struct timespec t; clock_gettime(c, &t); return (uint64_t)t.tv_sec * 1000000000ull + t.tv_nsec; }

static void *ctl(void *arg) {
  const char *path = getenv("CUPTI_CTL");
  for (;;) {
    int on = access(path, F_OK) == 0;
    if (on && !open_ && nw < MAXW) {
      uint64_t t; cuptiGetTimestamp(&t);
      won[nw] = t; woff[nw] = 0; nw++; open_ = 1;
      pthread_mutex_lock(&mu);
      fprintf(out, "W\ton\t%llu\t%llu\t%llu\n", (unsigned long long)t, (unsigned long long)ns(CLOCK_REALTIME),
              (unsigned long long)ns(CLOCK_MONOTONIC));
      fflush(out); pthread_mutex_unlock(&mu);
    } else if (!on && open_) {
      uint64_t t; cuptiGetTimestamp(&t);
      woff[nw - 1] = t; open_ = 0;
      cuptiActivityFlushAll(0);
      pthread_mutex_lock(&mu);
      fprintf(out, "W\toff\t%llu\t%llu\t%llu\tseen=%llu kept=%llu dropped=%llu\n", (unsigned long long)t,
              (unsigned long long)ns(CLOCK_REALTIME), (unsigned long long)ns(CLOCK_MONOTONIC), seen, kept, dropped_total);
      fflush(out); pthread_mutex_unlock(&mu);
    }
    usleep(2000);
  }
  return NULL;
}

int InitializeInjection(void) {
  const char *o = getenv("CUPTI_OUT"), *k = getenv("CUPTI_KINDS");
  if (!o || !getenv("CUPTI_CTL")) return 1;
  char p[512]; snprintf(p, sizeof p, "%s.%d.tsv", o, getpid());
  out = fopen(p, "w");
  if (!out) return 1;
  fprintf(out, "# cupti_trace pid=%d kinds=%s\n", getpid(), k ? k : "gpu");
  cuptiActivityRegisterCallbacks(breq, bdone);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
  cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
  if (k && !strcmp(k, "full")) {
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_DRIVER);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION);
  }
  pthread_t th; pthread_create(&th, NULL, ctl, NULL); pthread_detach(th);
  return 1;
}
