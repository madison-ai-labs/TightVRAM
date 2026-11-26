#pragma once

// Expert buffer (CUDA_Host) in a memfd that survives a process restart via the systemd fd store.
//
// Active only when ALL of these hold:
//   LLAMA_EXPERT_MEMFD=1, --load-mode dio, NOTIFY_SOCKET set (running under systemd),
//   buffer type CUDA_Host, context >= 1 GiB, the CUDA backend exports ggml_backend_cuda_host_buffer_from_ptr.
// Otherwise, and on any error (ENOMEM, registration, invalid metadata), alloc() returns nullptr and the
// caller uses the previous path (cudaHostAlloc).
//
// Lifecycle:
//   start:   LISTEN_FDS/LISTEN_FDNAMES -> stored "llama-experten" fd (if any)
//   alloc(): stored fd valid (seals, header, identity, layout, sampled content) -> map, register, mprotect RO, no read
//            invalid -> FDSTOREREMOVE, then new memfd, filled by the normal dio read
//   publish(): after the complete load: header complete=1, mprotect RO, seals SHRINK/GROW/SEAL, FDSTORE=1
//   finish():  a stored fd nobody used (other model / other mode) -> FDSTOREREMOVE
//   systemd:   FileDescriptorStorePreserve=restart (default): restart keeps it, stop frees it.

#include "ggml-backend.h"

struct llama_model_loader;

namespace llama_memfd {

// call at the start of load_tensors: a stored fd this start cannot use (not dio, env off) is dropped
// before anything else takes RAM
void begin(const llama_model_loader & ml);

ggml_backend_buffer_t alloc(ggml_context * ctx, ggml_backend_buffer_type_t buft, const llama_model_loader & ml);

// the buffer came back from the fd store: its tensors already hold the data, do not read them
bool restored(ggml_backend_buffer_t buf);

// call after all tensor data is loaded
void publish();

// call at the end of every real (non no_alloc) load_tensors
void finish();

}
