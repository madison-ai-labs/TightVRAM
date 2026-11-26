#!/usr/bin/env python3
# Applies the memfd patch to a llama.cpp tree at 45b6604b2 (+ prefetch port). Run from the tree root.
# llama-memfd.{h,cpp} are copied into src/ separately.
import sys, re

def sub(path, old, new, count=1):
    s = open(path).read()
    if new in s:
        return
    n = s.count(old)
    if n != count:
        sys.exit(f"{path}: expected {count} match(es), found {n}: {old[:60]!r}")
    open(path, "w").write(s.replace(old, new))

# --- ggml-cuda: CUDA_Host buffer over caller memory -------------------------------------------------
cu = "ggml/src/ggml-cuda/ggml-cuda.cu"
sub(cu, "\n\n// backend device\n\nstruct ggml_backend_cuda_device_context {", r'''

// CUDA_Host buffer over memory the caller owns (llama-memfd): cudaHostRegister on [ptr, ptr+size),
// free unregisters and then calls on_free(ud) so the caller can unmap. read_only: the device only reads.
struct ggml_cuda_host_mapped_entry {
    void (*on_free)(void *);
    void * ud;
};
static std::mutex ggml_cuda_host_mapped_mutex;
static std::unordered_map<void *, ggml_cuda_host_mapped_entry> ggml_cuda_host_mapped;

static void ggml_backend_cuda_host_mapped_free_buffer(ggml_backend_buffer_t buffer) {
    void * ptr = buffer->context;
    cudaError_t err = cudaHostUnregister(ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
    }
    ggml_cuda_host_mapped_entry e = { nullptr, nullptr };
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_host_mapped_mutex);
        auto it = ggml_cuda_host_mapped.find(ptr);
        if (it != ggml_cuda_host_mapped.end()) {
            e = it->second;
            ggml_cuda_host_mapped.erase(it);
        }
    }
    if (e.on_free) {
        e.on_free(e.ud);
    }
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_from_ptr(void * ptr, size_t size, bool read_only, void (*on_free)(void *), void * ud) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }
    unsigned int flags = cudaHostRegisterPortable;
#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    if (read_only) {
        flags |= cudaHostRegisterReadOnly;
    }
#else
    GGML_UNUSED(read_only);
#endif
    cudaError_t err = cudaHostRegister(ptr, size, flags);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaHostRegister %.2f MiB: %s\n", __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        fprintf(stderr, "%s: cudaHostRegister %.2f MiB: %s\n", __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = ggml_backend_cuda_host_buffer_type();
    buffer->iface.free_buffer = ggml_backend_cuda_host_mapped_free_buffer;
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_host_mapped_mutex);
        ggml_cuda_host_mapped[ptr] = { on_free, ud };
    }
    return buffer;
}

// backend device

struct ggml_backend_cuda_device_context {''')
sub(cu, '''    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }''', '''    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_host_buffer_from_ptr") == 0) {
        return (void *)ggml_backend_cuda_host_buffer_from_ptr;
    }''')
s = open(cu).read()
for inc in ("#include <mutex>", "#include <unordered_map>"):
    if inc not in s:
        s = s.replace("#include <cstdint>", "#include <cstdint>\n" + inc, 1)
        assert inc in s, inc
open(cu, "w").write(s)

# --- llama: build ------------------------------------------------------------------------------------
sub("src/CMakeLists.txt", "    llama-mmap.cpp\n", "    llama-mmap.cpp\n    llama-memfd.cpp\n")

# --- llama-model.cpp ----------------------------------------------------------------------------------
mc = "src/llama-model.cpp"
sub(mc, '#include "llama-model-loader.h"\n', '#include "llama-model-loader.h"\n#include "llama-memfd.h"\n')
sub(mc, '''    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()
''', '''    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    llama_memfd::begin(ml);
''')
sub(mc, '''            } else {
                buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
            }''', '''            } else {
                buf = llama_memfd::alloc(ctx, buft, ml); // experts from/into the systemd fd store, nullptr -> previous path
                if (buf == nullptr) {
                    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft); // real buffer
                }
            }''')
sub(mc, '''    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    load_tensors_hadamard();
''', '''    if (use_mmap_buffer) {
        for (auto & mapping : ml.mappings) {
            pimpl->mappings.emplace_back(std::move(mapping));
        }
    }

    load_tensors_hadamard();

    // all data is in: seal the new memfd and hand it to systemd; drop a stored one nobody used
    llama_memfd::publish();
    llama_memfd::finish();
''')

# --- llama-model-loader.cpp: tensors of a restored buffer are not read -------------------------------
lc = "src/llama-model-loader.cpp"
sub(lc, '#include "llama-model-loader.h"\n', '#include "llama-model-loader.h"\n#include "llama-memfd.h"\n')
sub(lc, '''        size_t n_size = ggml_nbytes(cur);

        const bool from_mapping = use_mmap || lazy.has(cur);
''', '''        size_t n_size = ggml_nbytes(cur);

        if (cur->buffer && llama_memfd::restored(cur->buffer)) {
            size_done += n_size; // data came back with the memfd from the systemd fd store
            continue;
        }

        const bool from_mapping = use_mmap || lazy.has(cur);
''')
print("ok")
