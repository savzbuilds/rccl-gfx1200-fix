// Extra RCCL-2.27.7 compatibility stubs for torch 2.13 (ROCm 10.1 image).
// libtorch_hip.so links ncclCommSuspend/Resume/MemStats (added in RCCL >2.27.7).
// These log loudly (once each) so any real call on the inference path is visible
// in logs rather than silently swallowed. ncclCommDump (mangled) included here
// too per cadamcat/dual-radeon-vllm deploy/rccl_dumpstub.cpp (MIT).
#include <cstdio>
#include <cstdint>
#include <unordered_map>
#include <string>

struct ncclComm;
typedef int ncclResult_t;

__attribute__((visibility("default")))
ncclResult_t ncclCommDump(ncclComm *, std::unordered_map<std::string, std::string> &) {
    return 0; // ncclSuccess
}

extern "C" {

__attribute__((visibility("default")))
ncclResult_t ncclCommSuspend(ncclComm*, int) {
    static bool warned = false;
    if (!warned) { warned = true; std::fprintf(stderr, "rccl-extra-stub: ncclCommSuspend called (NO-OP stub, RCCL 2.27.7 lacks it)\n"); }
    return 0;
}

__attribute__((visibility("default")))
ncclResult_t ncclCommResume(ncclComm*) {
    static bool warned = false;
    if (!warned) { warned = true; std::fprintf(stderr, "rccl-extra-stub: ncclCommResume called (NO-OP stub)\n"); }
    return 0;
}

__attribute__((visibility("default")))
ncclResult_t ncclCommMemStats(ncclComm*, int, uint64_t *value) {
    static bool warned = false;
    if (!warned) { warned = true; std::fprintf(stderr, "rccl-extra-stub: ncclCommMemStats called (stub, reporting 0)\n"); }
    if (value) *value = 0;
    return 0;
}

} // extern "C"
