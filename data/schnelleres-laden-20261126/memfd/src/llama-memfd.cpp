#include "llama-memfd.h"

#include "llama-model-loader.h"
#include "llama-mmap.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#define LLAMA_MEMFD_SUPPORTED 1
#endif

// all messages go to stderr: LLAMA_LOG_INFO from the lib does not show up in the llama-server journal
#define MFD_LOG(...) do { fprintf(stderr, "llama-memfd: " __VA_ARGS__); fputc('\n', stderr); fflush(stderr); } while (0)

#ifndef LLAMA_MEMFD_SUPPORTED

namespace llama_memfd {
ggml_backend_buffer_t alloc(ggml_context *, ggml_backend_buffer_type_t, const llama_model_loader &) { return nullptr; }
bool restored(ggml_backend_buffer_t) { return false; }
void begin(const llama_model_loader &) {}
void publish() {}
void finish() {}
}

#else

namespace {

constexpr const char * FDNAME      = "llama-experten";
constexpr uint32_t     FMT_VERSION = 1;
constexpr size_t       HDR_SIZE    = 4096;
constexpr size_t       PAGE        = 4096;
// no write seal: F_SEAL_WRITE/FUTURE_WRITE force a PROT_READ mapping, and cudaHostRegister on that fails on the
// RTX 3070 (invalid argument; cudaHostRegisterReadOnly: not supported, cudaDevAttrHostRegisterReadOnlySupported = 0,
// measured 2026-11-26, scripts/seal.cu). Size and seal set are frozen, writes are blocked by mprotect(PROT_READ)
// in the only process that maps it, content is checked by samples against the GGUF on every restore.
constexpr unsigned     SEALS_REQ   = F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL;
constexpr int          N_SAMPLES   = 8;     // 4 KiB blocks per tensor, evenly spread, first and last included

// ggml-cuda: register [ptr, ptr+size) and wrap it as a CUDA_Host buffer; on_free(ud) runs after unregister
typedef ggml_backend_buffer_t (*from_ptr_t)(void * ptr, size_t size, bool read_only, void (*on_free)(void *), void * ud);

struct hdr {
    char     magic[8];       // "LLMEXPFD"
    uint32_t version;        // FMT_VERSION
    uint32_t hdr_struct;     // sizeof(hdr)
    uint32_t complete;       // 1 once the data is fully loaded and sealed
    uint32_t n_files;
    uint64_t data_offset;    // HDR_SIZE
    uint64_t data_size;      // bytes used by the tensors (padded to the buffer alignment)
    uint64_t file_size;      // memfd size = data_offset + data_size rounded up to PAGE
    uint64_t n_tensors;
    uint64_t identity_hash;  // GGUF files: dev, ino, size, mtime
    uint64_t layout_hash;    // buft, alignment, per tensor name/type/ne/nb/offset/size/file offset
    char     buft[32];
    char     path0[1024];    // first GGUF, for the log only
};
static_assert(sizeof(hdr) <= HDR_SIZE, "header too large");

struct ent {
    ggml_tensor * t;
    size_t        off;    // offset in the buffer
    int           idx;    // source file, -1 without weight
    size_t        foffs;  // offset in the source file
    size_t        nbytes;
};

struct mapping {
    void * p;
    size_t n;
};

struct state {
    bool inited     = false;
    bool attempted  = false;
    int  stored_fd  = -1;          // fd handed back by systemd, not (yet) used
    uint64_t dropped_size = 0;     // size of a stored memfd dropped in this process
    bool dropped_verified = false; // its pages are verifiably gone (punch hole, st_blocks 0)
    // new memfd waiting for publish()
    int    new_fd   = -1;
    void * new_map  = nullptr;
    size_t new_size = 0;
    hdr    new_hdr  = {};
    std::vector<ggml_backend_buffer_t> restored;
};

state g;

double now_s() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

uint64_t fnv(uint64_t h, const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}
template <typename T> uint64_t fnv_v(uint64_t h, const T & v) { return fnv(h, &v, sizeof(v)); }
constexpr uint64_t FNV0 = 0xcbf29ce484222325ull;

bool send_notify(const char * msg, int fd) {
    const char * e = getenv("NOTIFY_SOCKET");
    if (!e || !*e) {
        return false;
    }
    sockaddr_un sa = {};
    sa.sun_family = AF_UNIX;
    const size_t len = strlen(e);
    if (len >= sizeof(sa.sun_path)) {
        return false;
    }
    memcpy(sa.sun_path, e, len);
    if (sa.sun_path[0] == '@') {
        sa.sun_path[0] = 0;
    }
    const int s = socket(AF_UNIX, SOCK_DGRAM | SOCK_CLOEXEC, 0);
    if (s < 0) {
        return false;
    }
    iovec iov = { const_cast<char *>(msg), strlen(msg) };
    msghdr mh = {};
    mh.msg_name    = &sa;
    mh.msg_namelen = (socklen_t) (offsetof(sockaddr_un, sun_path) + len);
    mh.msg_iov     = &iov;
    mh.msg_iovlen  = 1;
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))];
    if (fd >= 0) {
        memset(cbuf, 0, sizeof(cbuf));
        mh.msg_control    = cbuf;
        mh.msg_controllen = sizeof(cbuf);
        cmsghdr * c = CMSG_FIRSTHDR(&mh);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type  = SCM_RIGHTS;
        c->cmsg_len   = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(c), &fd, sizeof(int));
    }
    const ssize_t r = sendmsg(s, &mh, MSG_NOSIGNAL);
    const int err = errno;
    close(s);
    if (r < 0) {
        MFD_LOG("sd_notify fehlgeschlagen: %s", strerror(err));
        return false;
    }
    return true;
}

// like sd_notify_barrier: returns once systemd has processed every earlier message (or after timeout_ms)
bool barrier(int timeout_ms) {
    int p[2];
    if (pipe2(p, O_CLOEXEC) != 0) {
        return false;
    }
    const bool sent = send_notify("BARRIER=1", p[1]);
    close(p[1]);
    bool ok = false;
    if (sent) {
        pollfd pfd = { p[0], 0, 0 };
        ok = poll(&pfd, 1, timeout_ms) == 1 && (pfd.revents & POLLHUP);
    }
    close(p[0]);
    return ok;
}

// Frees the pages of the stored memfd here and now, before systemd lets go of it: punch a hole over the whole file
// (allowed, there is no write seal; SHRINK/GROW do not block it) and check st_blocks == 0. That is a release
// condition that can be checked, independent of when systemd closes its copy. Without it (punch refused, e.g. a
// foreign memfd with a write seal) create() falls back to waiting for MemAvailable, with a timeout.
void drop_stored(const char * why) {
    if (g.stored_fd < 0) {
        return;
    }
    const int fd = g.stored_fd;
    g.stored_fd = -1;
    const double t0 = now_s();
    struct stat st;
    const off_t sz = fstat(fd, &st) == 0 ? st.st_size : 0;
    bool freed = false;
    if (sz > 0) {
        if (fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, 0, sz) != 0) {
            MFD_LOG("punch hole: %s", strerror(errno));
        } else if (fstat(fd, &st) != 0 || st.st_blocks != 0) {
            MFD_LOG("punch hole: st_blocks %lld statt 0", (long long) st.st_blocks);
        } else {
            freed = true;
        }
    }
    const double t1 = now_s();
    send_notify("FDSTOREREMOVE=1\nFDNAME=llama-experten", -1);
    const bool b = barrier(5000);
    close(fd);
    g.dropped_size     = sz > 0 ? (uint64_t) sz : 0;
    g.dropped_verified = freed;
    MFD_LOG("gespeicherter memfd verworfen (%s): %s; FDSTOREREMOVE gesendet%s", why,
            freed ? "Seiten freigegeben (punch hole, st_blocks 0)" : "Freigabe nicht nachpruefbar",
            b ? ", von systemd bestaetigt" : ", Barrier ohne Antwort");
    if (freed) {
        MFD_LOG("Freigabe %.2f GB in %.3f s", sz / 1e9, t1 - t0);
    }
}

void init() {
    if (g.inited) {
        return;
    }
    g.inited = true;
    const char * pid   = getenv("LISTEN_PID");
    const char * nfds  = getenv("LISTEN_FDS");
    const char * names = getenv("LISTEN_FDNAMES");
    if (!pid || !nfds || (pid_t) strtol(pid, nullptr, 10) != getpid()) {
        return;
    }
    const int n = atoi(nfds);
    std::vector<std::string> nm;
    if (names) {
        std::string s = names;
        size_t a = 0;
        for (;;) {
            size_t b = s.find(':', a);
            nm.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) {
                break;
            }
            a = b + 1;
        }
    }
    for (int i = 0; i < n; i++) {
        const int fd = 3 + i;
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        const std::string name = i < (int) nm.size() ? nm[i] : "";
        if (name != FDNAME) {
            continue;
        }
        if (g.stored_fd < 0) {
            g.stored_fd = fd;
        } else {
            close(fd); // FileDescriptorStoreMax=1 makes this impossible; FDSTOREREMOVE by name drops every copy
        }
    }
    if (g.stored_fd >= 0) {
        MFD_LOG("memfd aus dem FD-Store erhalten (fd %d)", g.stored_fd);
    }
}

bool enabled(const llama_model_loader & ml) {
    const char * en = getenv("LLAMA_EXPERT_MEMFD");
    return en && strcmp(en, "1") == 0 && ml.use_direct_io && getenv("NOTIFY_SOCKET") != nullptr;
}

std::string fd_path(int fd) {
    char lnk[64];
    char buf[4096];
    snprintf(lnk, sizeof(lnk), "/proc/self/fd/%d", fd);
    const ssize_t r = readlink(lnk, buf, sizeof(buf) - 1);
    if (r <= 0) {
        return "";
    }
    buf[r] = 0;
    return buf;
}

bool make_hdr(const llama_model_loader & ml, ggml_backend_buffer_type_t buft, size_t align, const std::vector<ent> & es,
              size_t data_size, hdr & h) {
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, "LLMEXPFD", 8);
    h.version     = FMT_VERSION;
    h.hdr_struct  = sizeof(hdr);
    h.complete    = 0;
    h.n_files     = (uint32_t) ml.files.size();
    h.data_offset = HDR_SIZE;
    h.data_size   = data_size;
    h.file_size   = HDR_SIZE + GGML_PAD(data_size, PAGE);
    h.n_tensors   = es.size();
    snprintf(h.buft, sizeof(h.buft), "%s", ggml_backend_buft_name(buft));

    uint64_t id = FNV0;
    for (size_t i = 0; i < ml.files.size(); i++) {
        struct stat st;
        if (fstat(ml.files[i]->file_id(), &st) != 0) {
            MFD_LOG("fstat GGUF %zu: %s", i, strerror(errno));
            return false;
        }
        id = fnv_v(id, (uint64_t) st.st_dev);
        id = fnv_v(id, (uint64_t) st.st_ino);
        id = fnv_v(id, (uint64_t) st.st_size);
        id = fnv_v(id, (int64_t) st.st_mtim.tv_sec);
        id = fnv_v(id, (int64_t) st.st_mtim.tv_nsec);
        if (i == 0) {
            snprintf(h.path0, sizeof(h.path0), "%s", fd_path(ml.files[i]->file_id()).c_str());
        }
    }
    h.identity_hash = id;

    uint64_t lh = FNV0;
    lh = fnv(lh, h.buft, strlen(h.buft));
    lh = fnv_v(lh, (uint64_t) align);
    lh = fnv_v(lh, (uint64_t) es.size());
    for (const auto & e : es) {
        const char * name = ggml_get_name(e.t);
        lh = fnv(lh, name, strlen(name) + 1);
        lh = fnv_v(lh, (int32_t) e.t->type);
        lh = fnv(lh, e.t->ne, sizeof(e.t->ne));
        lh = fnv(lh, e.t->nb, sizeof(e.t->nb));
        lh = fnv_v(lh, (uint64_t) e.off);
        lh = fnv_v(lh, (uint64_t) e.nbytes);
        lh = fnv_v(lh, (int32_t) e.idx);
        lh = fnv_v(lh, (uint64_t) e.foffs);
    }
    h.layout_hash = lh;
    return true;
}

const char * hdr_mismatch(const hdr & a, const hdr & b) {
    if (memcmp(a.magic, b.magic, 8) != 0)  return "magic";
    if (a.version != b.version)            return "Formatversion";
    if (a.hdr_struct != b.hdr_struct)      return "Kopfgroesse";
    if (a.complete != 1)                   return "nicht vollstaendig";
    if (a.n_files != b.n_files)            return "Anzahl GGUF-Dateien";
    if (a.data_offset != b.data_offset)    return "data_offset";
    if (a.data_size != b.data_size)        return "Datengroesse";
    if (a.file_size != b.file_size)        return "memfd-Groesse";
    if (a.n_tensors != b.n_tensors)        return "Anzahl Tensoren";
    if (a.identity_hash != b.identity_hash) return "Modellidentitaet (GGUF dev/ino/size/mtime)";
    if (a.layout_hash != b.layout_hash)    return "Tensorlayout";
    if (strncmp(a.buft, b.buft, sizeof(a.buft)) != 0) return "Puffertyp";
    return nullptr;
}

// N_SAMPLES blocks of up to 4 KiB per tensor (first and last included) against the GGUF
const char * sample_check(const llama_model_loader & ml, const std::vector<ent> & es, const uint8_t * data) {
    std::vector<int> fds(ml.files.size(), -1);
    const char * res = nullptr;
    std::vector<uint8_t> buf(4096);
    for (size_t i = 0; i < ml.files.size() && !res; i++) {
        const std::string p = fd_path(ml.files[i]->file_id());
        fds[i] = open(p.c_str(), O_RDONLY | O_CLOEXEC);
        if (fds[i] < 0) {
            res = "GGUF nicht lesbar";
        }
    }
    for (const auto & e : es) {
        if (res) break;
        if (e.idx < 0) continue;
        const size_t n = std::min<size_t>(e.nbytes, buf.size());
        for (int k = 0; k < N_SAMPLES && !res; k++) {
            const size_t at = (e.nbytes - n) / (N_SAMPLES - 1) * k + (k == N_SAMPLES - 1 ? (e.nbytes - n) % (N_SAMPLES - 1) : 0);
            if (pread(fds[e.idx], buf.data(), n, (off_t) (e.foffs + at)) != (ssize_t) n) {
                res = "GGUF-Lesefehler";
            } else if (memcmp(buf.data(), data + e.off + at, n) != 0) {
                res = "Inhalt weicht von der GGUF ab";
            }
        }
    }
    for (int fd : fds) {
        if (fd >= 0) close(fd);
    }
    return res;
}

// diagnosis only (LLAMA_EXPERT_MEMFD_VERIFY=full): every byte of every tensor against the GGUF, ~20 GB read.
// Buffered pread in 16 MiB pieces, each dropped from the page cache right after (no 2 x 20 GB in RAM).
const char * full_check(const llama_model_loader & ml, const std::vector<ent> & es, const uint8_t * data) {
    const double t0 = now_s();
    const size_t CH = 16u << 20;
    std::vector<uint8_t> buf(CH);
    std::vector<int> fds(ml.files.size(), -1);
    const char * res = nullptr;
    for (size_t i = 0; i < ml.files.size() && !res; i++) {
        fds[i] = open(fd_path(ml.files[i]->file_id()).c_str(), O_RDONLY | O_CLOEXEC);
        if (fds[i] < 0) {
            res = "GGUF nicht lesbar";
        }
    }
    uint64_t total = 0;
    for (const auto & e : es) {
        if (res) break;
        if (e.idx < 0) continue;
        for (size_t at = 0; at < e.nbytes && !res; at += CH) {
            const size_t n = std::min(CH, e.nbytes - at);
            const off_t fo = (off_t) (e.foffs + at);
            if (pread(fds[e.idx], buf.data(), n, fo) != (ssize_t) n) {
                res = "GGUF-Lesefehler";
                break;
            }
            posix_fadvise(fds[e.idx], fo, (off_t) n, POSIX_FADV_DONTNEED);
            if (memcmp(buf.data(), data + e.off + at, n) != 0) {
                size_t k = 0;
                while (k < n && buf[k] == data[e.off + at + k]) k++;
                MFD_LOG("Vollpruefung: Abweichung in %s bei Tensor-Byte %zu (memfd-Offset %zu)", ggml_get_name(e.t),
                        at + k, (size_t) HDR_SIZE + e.off + at + k);
                res = "Inhalt weicht von der GGUF ab (Vollpruefung)";
            }
            total += n;
        }
    }
    for (int fd : fds) {
        if (fd >= 0) close(fd);
    }
    const double dt = now_s() - t0;
    MFD_LOG("Vollpruefung: %.2f GB in %.2f s (%.2f GB/s), %s", total / 1e9, dt, dt > 0 ? total / 1e9 / dt : 0.0, res ? "Abweichung" : "gleich");
    return res;
}

bool verify_full() {
    const char * v = getenv("LLAMA_EXPERT_MEMFD_VERIFY");
    return v && strcmp(v, "full") == 0;
}

uint64_t mem_available() {
    FILE * f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char l[256];
    uint64_t kb = 0;
    while (fgets(l, sizeof(l), f)) {
        if (sscanf(l, "MemAvailable: %lu kB", &kb) == 1) break;
    }
    fclose(f);
    return kb * 1024;
}

void on_free(void * ud) {
    auto * m = (mapping *) ud;
    munmap(m->p, m->n);
    delete m;
}

bool place(ggml_backend_buffer_t buf, const std::vector<ent> & es) {
    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
    for (const auto & e : es) {
        if (ggml_backend_tensor_alloc(buf, e.t, base + e.off) != GGML_STATUS_SUCCESS) {
            MFD_LOG("tensor_alloc %s fehlgeschlagen", ggml_get_name(e.t));
            return false;
        }
    }
    return true;
}

enum class restore_res { ok, invalid, no_pin };

restore_res try_restore(const llama_model_loader & ml, const hdr & want, const std::vector<ent> & es, from_ptr_t fn,
                        ggml_backend_buffer_t & out) {
    const int fd = g.stored_fd;
    const double t0 = now_s();
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        MFD_LOG("ungueltig: kein regulaeres memfd");
        return restore_res::invalid;
    }
    const std::string p = fd_path(fd);
    if (p.rfind("/memfd:llama-experten", 0) != 0) {
        MFD_LOG("ungueltig: Name %s", p.c_str());
        return restore_res::invalid;
    }
    if ((uint64_t) st.st_size != want.file_size) {
        MFD_LOG("ungueltig: Groesse %lld statt %llu", (long long) st.st_size, (unsigned long long) want.file_size);
        return restore_res::invalid;
    }
    const int seals = fcntl(fd, F_GET_SEALS);
    if (seals < 0 || (unsigned(seals) & SEALS_REQ) != SEALS_REQ) {
        MFD_LOG("ungueltig: Seals 0x%x, gebraucht 0x%x", seals, SEALS_REQ);
        return restore_res::invalid;
    }
    hdr have;
    if (pread(fd, &have, sizeof(have), 0) != (ssize_t) sizeof(have)) {
        MFD_LOG("ungueltig: Kopf nicht lesbar");
        return restore_res::invalid;
    }
    if (const char * why = hdr_mismatch(have, want)) {
        MFD_LOG("ungueltig: %s (gespeichert fuer %s)", why, have.path0);
        return restore_res::invalid;
    }
    // RW only for cudaHostRegister (see SEALS_REQ), read-only right after it
    void * map = mmap(nullptr, want.file_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        MFD_LOG("mmap: %s", strerror(errno));
        return restore_res::invalid;
    }
    const uint8_t * data = (const uint8_t *) map + want.data_offset;
    if (const char * why = sample_check(ml, es, data)) {
        MFD_LOG("ungueltig: %s", why);
        munmap(map, want.file_size);
        return restore_res::invalid;
    }
    if (verify_full()) {
        if (const char * why = full_check(ml, es, data)) {
            MFD_LOG("ungueltig: %s", why);
            munmap(map, want.file_size);
            return restore_res::invalid;
        }
    }
    const double t1 = now_s();
    auto * m = new mapping{ map, want.file_size };
    ggml_backend_buffer_t buf = fn((uint8_t *) map + want.data_offset, want.data_size, false, on_free, m);
    if (!buf) {
        on_free(m);
        MFD_LOG("cudaHostRegister des gespeicherten memfd fehlgeschlagen");
        return restore_res::no_pin;
    }
    if (mprotect(map, want.file_size, PROT_READ) != 0) {
        MFD_LOG("mprotect RO: %s (weiter)", strerror(errno));
    }
    if (!place(buf, es)) {
        ggml_backend_buffer_free(buf);
        return restore_res::invalid;
    }
    close(fd);
    g.stored_fd = -1;
    g.restored.push_back(buf);
    out = buf;
    MFD_LOG("wiederhergestellt: %.2f GB, %zu Tensoren, Pruefung %.3f s, register %.3f s, %s",
            want.data_size / 1e9, es.size(), t1 - t0, now_s() - t1, want.path0);
    return restore_res::ok;
}

ggml_backend_buffer_t create(const hdr & want, const std::vector<ent> & es, from_ptr_t fn) {
    const double t0 = now_s();
    const uint64_t need = want.file_size + (2ull << 30);
    uint64_t avail = mem_available();
    if (avail < need && g.dropped_size > 0) {
        // verified release (punch hole): the pages are gone, MemAvailable only has to catch up (short timeout);
        // otherwise systemd frees them when it closes its copy, which is not observable: wait up to 10 s
        const double limit = g.dropped_verified ? 2.0 : 10.0;
        const double tw = now_s();
        while (avail < need && now_s() - tw < limit) {
            usleep(20 * 1000);
            avail = mem_available();
        }
        MFD_LOG("auf MemAvailable gewartet (%s): %.2f s, jetzt %.2f GB", g.dropped_verified ? "Freigabe geprueft" : "Freigabe ungeprueft",
                now_s() - tw, avail / 1e9);
    }
    if (avail < need) {
        MFD_LOG("zu wenig RAM fuer den memfd (MemAvailable %.2f GB, gebraucht %.2f GB + 2 GiB) -> bisheriger Pfad",
                avail / 1e9, want.file_size / 1e9);
        return nullptr;
    }
    const int fd = memfd_create(FDNAME, MFD_CLOEXEC | MFD_ALLOW_SEALING);
    if (fd < 0) {
        MFD_LOG("memfd_create: %s -> bisheriger Pfad", strerror(errno));
        return nullptr;
    }
    if (ftruncate(fd, (off_t) want.file_size) != 0) {
        MFD_LOG("ftruncate: %s -> bisheriger Pfad", strerror(errno));
        close(fd);
        return nullptr;
    }
    if (fallocate(fd, 0, 0, (off_t) want.file_size) != 0) {
        MFD_LOG("fallocate %.2f GB: %s -> bisheriger Pfad", want.file_size / 1e9, strerror(errno));
        close(fd);
        return nullptr;
    }
    const double t1 = now_s();
    void * map = mmap(nullptr, want.file_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        MFD_LOG("mmap: %s -> bisheriger Pfad", strerror(errno));
        close(fd);
        return nullptr;
    }
    auto * m = new mapping{ map, want.file_size };
    ggml_backend_buffer_t buf = fn((uint8_t *) map + want.data_offset, want.data_size, false, on_free, m);
    if (!buf) {
        on_free(m);
        close(fd);
        MFD_LOG("cudaHostRegister des neuen memfd fehlgeschlagen -> bisheriger Pfad");
        return nullptr;
    }
    if (!place(buf, es)) {
        ggml_backend_buffer_free(buf);
        close(fd);
        return nullptr;
    }
    g.new_fd   = fd;
    g.new_map  = map;
    g.new_size = want.file_size;
    g.new_hdr  = want;
    MFD_LOG("neu angelegt: %.2f GB, fallocate %.3f s, register %.3f s, MemAvailable vorher %.2f GB; wird nach dem Laden veroeffentlicht",
            want.data_size / 1e9, t1 - t0, now_s() - t1, avail / 1e9);
    return buf;
}

} // namespace

namespace llama_memfd {

void begin(const llama_model_loader & ml) {
    init();
    if (g.stored_fd >= 0 && !enabled(ml)) {
        drop_stored("dieser Start nutzt keinen memfd (LLAMA_EXPERT_MEMFD/--load-mode dio)");
    }
}

ggml_backend_buffer_t alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft, const llama_model_loader & ml) {
    init();
    if (g.attempted || !enabled(ml)) {
        return nullptr;
    }
    if (strcmp(ggml_backend_buft_name(buft), "CUDA_Host") != 0) {
        return nullptr;
    }

    const size_t align = ggml_backend_buft_get_alignment(buft);
    std::vector<ent> es;
    size_t off = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const auto * w = ml.get_weight(ggml_get_name(t));
        ent e = { t, off, w ? (int) w->idx : -1, w ? w->offs : 0, ggml_nbytes(t) };
        es.push_back(e);
        off += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    if (off < (1ull << 30)) {
        return nullptr;
    }
    g.attempted = true;

    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (from_ptr_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_buffer_from_ptr") : nullptr;
    if (!fn) {
        MFD_LOG("CUDA-Backend ohne ggml_backend_cuda_host_buffer_from_ptr -> bisheriger Pfad");
        drop_stored("Backend kann nicht registrieren");
        return nullptr;
    }

    hdr want;
    if (!make_hdr(ml, buft, align, es, off, want)) {
        drop_stored("Modellidentitaet nicht bestimmbar");
        return nullptr;
    }

    if (g.stored_fd >= 0) {
        ggml_backend_buffer_t buf = nullptr;
        switch (try_restore(ml, want, es, fn, buf)) {
            case restore_res::ok:
                return buf;
            case restore_res::no_pin:
                // a second 20 GB memfd would fail the same way: drop the stored one, previous path
                drop_stored("Registrierung fehlgeschlagen");
                return nullptr;
            case restore_res::invalid:
                drop_stored("ungueltig, siehe oben");
                break;
        }
    }
    return create(want, es, fn);
}

bool restored(ggml_backend_buffer_t buf) {
    for (auto * b : g.restored) {
        if (b == buf) return true;
    }
    return false;
}

void publish() {
    if (g.new_fd < 0) {
        return;
    }
    const int fd = g.new_fd;
    g.new_fd = -1;
    hdr h = g.new_hdr;
    h.complete = 1;
    memcpy(g.new_map, &h, sizeof(h));
    if (mprotect(g.new_map, g.new_size, PROT_READ) != 0) {
        MFD_LOG("mprotect RO: %s (weiter)", strerror(errno));
    }
    if (fcntl(fd, F_ADD_SEALS, SEALS_REQ) != 0) {
        MFD_LOG("Seals setzen: %s -> nicht veroeffentlicht", strerror(errno));
        close(fd);
        return;
    }
    const int seals = fcntl(fd, F_GET_SEALS);
    if (seals < 0 || (unsigned(seals) & SEALS_REQ) != SEALS_REQ) {
        MFD_LOG("Seals 0x%x unvollstaendig -> nicht veroeffentlicht", seals);
        close(fd);
        return;
    }
    const bool ok = send_notify("FDSTORE=1\nFDNAME=llama-experten\nFDPOLL=0", fd);
    close(fd);
    MFD_LOG("%s: %.2f GB, Seals 0x%x, %s", ok ? "veroeffentlicht (FDSTORE=1)" : "FDSTORE fehlgeschlagen",
            h.data_size / 1e9, seals, h.path0);
}

void finish() {
    init();
    drop_stored("nicht verwendet (anderes Modell oder Layout ohne passenden Puffer)");
}

} // namespace llama_memfd

#endif
