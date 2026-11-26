// Negative tests for llama-memfd: runs as the main process of the test unit, changes exactly one thing in the
// stored memfd (LISTEN_FDS/LISTEN_FDNAMES "llama-experten") and then execs the server with the same PID, so
// LISTEN_PID still matches. The memfd keeps its size; only the one field / byte differs.
//   MFD_INJECT = version | complete | identity | layout | content-in | content-out | (empty: nothing)
// content-in:  byte 0 of the first tensor (first sample block of the 8-block check)
// content-out: byte 8192+123 of the first tensor (between sample 0 at 0 and sample 1 at (nbytes-4096)/7, which is
//              outside as long as the tensor is > 64 KiB; the expert tensors are hundreds of MB)
// Writing works because the memfd has no write seal (see SEALS_REQ in llama-memfd.cpp) - that is the point.
// build: g++ -O2 -std=c++17 -o memfd-inject memfd-inject.cpp
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>

// must match struct hdr in llama-memfd.cpp (FMT_VERSION 1)
struct hdr {
    char     magic[8];
    uint32_t version;
    uint32_t hdr_struct;
    uint32_t complete;
    uint32_t n_files;
    uint64_t data_offset;
    uint64_t data_size;
    uint64_t file_size;
    uint64_t n_tensors;
    uint64_t identity_hash;
    uint64_t layout_hash;
    char     buft[32];
    char     path0[1024];
};

static int stored_fd() {
    const char * pid = getenv("LISTEN_PID");
    const char * n = getenv("LISTEN_FDS");
    const char * names = getenv("LISTEN_FDNAMES");
    if (!pid || !n || atoi(pid) != getpid()) return -1;
    std::string s = names ? names : "";
    size_t a = 0;
    for (int i = 0; i < atoi(n); i++) {
        size_t b = s.find(':', a);
        if (s.substr(a, b == std::string::npos ? std::string::npos : b - a) == "llama-experten") return 3 + i;
        if (b == std::string::npos) break;
        a = b + 1;
    }
    return -1;
}

template <typename T> static bool patch(int fd, size_t off, T v, const char * what) {
    T old;
    if (pread(fd, &old, sizeof(T), (off_t) off) != (ssize_t) sizeof(T)) return false;
    if (pwrite(fd, &v, sizeof(T), (off_t) off) != (ssize_t) sizeof(T)) {
        fprintf(stderr, "memfd-inject: pwrite %s: %s\n", what, strerror(errno));
        return false;
    }
    fprintf(stderr, "memfd-inject: %s an Offset %zu: 0x%llx -> 0x%llx\n", what, off, (unsigned long long) old,
            (unsigned long long) v);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: memfd-inject <server> [args...]\n");
        return 2;
    }
    const char * c = getenv("MFD_INJECT");
    if (c && *c) {
        const int fd = stored_fd();
        hdr h;
        if (fd < 0) {
            fprintf(stderr, "memfd-inject: %s: kein gespeicherter memfd, nichts veraendert\n", c);
        } else if (pread(fd, &h, sizeof(h), 0) != (ssize_t) sizeof(h)) {
            fprintf(stderr, "memfd-inject: Kopf nicht lesbar\n");
        } else {
            const std::string k = c;
            bool ok = false;
            if (k == "version")          ok = patch<uint32_t>(fd, offsetof(hdr, version), h.version + 1, "version");
            else if (k == "complete")    ok = patch<uint32_t>(fd, offsetof(hdr, complete), 0, "complete");
            else if (k == "identity")    ok = patch<uint64_t>(fd, offsetof(hdr, identity_hash), h.identity_hash ^ 1, "identity_hash");
            else if (k == "layout")      ok = patch<uint64_t>(fd, offsetof(hdr, layout_hash), h.layout_hash ^ 1, "layout_hash");
            else if (k == "content-in" || k == "content-out") {
                const size_t off = h.data_offset + (k == "content-in" ? 0 : 8192 + 123);
                uint8_t b;
                if (pread(fd, &b, 1, (off_t) off) == 1) ok = patch<uint8_t>(fd, off, (uint8_t) (b ^ 0xff), k.c_str());
            } else {
                fprintf(stderr, "memfd-inject: unbekannter Fall %s\n", c);
            }
            if (!ok) fprintf(stderr, "memfd-inject: %s nicht angewendet\n", c);
        }
    }
    execv(argv[1], argv + 1);
    fprintf(stderr, "memfd-inject: exec %s: %s\n", argv[1], strerror(errno));
    return 127;
}
