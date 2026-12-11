# Fix: dual-GPU RCCL collectives on 2× RX 9060 XT (gfx1200) — WORKING

**Status: RESOLVED (workaround) 2026-12-11.** vLLM-ROCm TP=2 boots, captures CUDA
graphs and serves on dual 9060 XT in `rocm/vllm:rocm10.1.0...vllm-0.29.0`.
Handoff doc: `../amd-omarchy-work/inference-opt/HANDOFF-rcccl-gfx1200-dual-9060xt.md`
(hypotheses there are superseded by §Root cause below).

## Root cause (verified, not `iommu=pt`)

1. Kernel journal: `amdgpu 0000:09:00.0: PCIE atomic ops is not supported` —
   GPU1 sits behind the 800-series chipset switch (PCIe atomics cannot route
   to the root complex); GPU0 is CPU-direct and unaffected.
2. Since ROCm 7.2.1, shipped RCCL (2.30.x in ROCm 10.1: 2.30.7) device kernels
   declare `hidden_hostcall_buffer` (device `assert()` → `__ockl_fprintf`).
   AMD removed `-DNDEBUG` from RelWithDebInfo in Jan 2026 (RCCL `0af77e5`),
   so asserts survive into release builds.
3. ROCr refuses to dispatch *any* kernel declaring a hostcall buffer when
   PCIe atomics are absent → `hipErrorIllegalState` = *"the operation cannot
   be performed in the present state"* at the first collective (rank1/GPU1).
   Reproduced standalone: `stock-repro.log` (`repro_rccl.py`, torchrun ×2).

This unifies all handoff controls: single-GPU OK, `NCCL_P2P_DISABLE=1` still
fails (transport is irrelevant — the *kernel launch* is refused), Vulkan OK.

## The fix (1 line, upstream source)

```cmake
project(rccl CXX)
add_compile_definitions(NDEBUG)   # must reach the DEVICE pass; Release flags don't
```

in RCCL `release/rocm-rel-7.1.1.1` @ `bf3ebf5` (2.27.7). Device asserts become
no-ops, kernels carry **0** `hidden_hostcall_buffer`, dispatch succeeds without
atomics. (For RCCL ≥2.30 the device linker re-adds the declaration even with
NDEBUG — cadamcat open-questions §0 — hence the 2.27.7 build.) Applied and
verified via cadamcat/dual-radeon-vllm's prebuilt multiarch lib (gfx1200
image: hostcall=0/0/0); rebuild recipe: `dual-radeon-vllm/build/build-rccl-nohostcall.sh`,
root-cause doc: `dual-radeon-vllm/docs/root-cause.md`.

## Deploy (this repo)

```bash
docker build -f Dockerfile.vllm-rccl-nobhostcall -t vllm-rocm10.1-rccl-nobhostcall-gfx1200 .
./run-vllm.sh /path/to/model        # TP=2, HIP_VISIBLE_DEVICES=0,1 pinned
./run-repro.sh vllm-rocm10.1-rccl-nobhostcall-gfx1200   # 30-second RCCL A/B
```

The Dockerfile swaps the no-hostcall `librccl.so.1` into both ROCm-SDK lib
dirs of the 10.1 vLLM image and builds two tiny stubs beside it:
`librsmi_stub.so.1` (weak no-op `rsmi_*`, avoids librocm_smi64 poisoning
amdsmi enumeration) and `librccl_dumpstub.so.1` (supplies `ncclCommDump`
plus no-op `ncclCommSuspend/Resume/MemStats` that torch 2.13 links but
2.27.7 lacks — they **log loudly once** if ever called; observed 0 calls).

## Evidence (2026-12-11, this machine)

| Test | Stock RCCL 2.30.7 | Patched 2.27.7-nobhostcall |
|---|---|---|
| `repro_rccl.py` torchrun×2 all_reduce | ❌ FATAL present-state (rank1) | ✅ `all_reduce OK: 3.0` both ranks, via P2P/IPC |
| vLLM TP=2 `Qwen/Qwen3-0.6B` | ❌ (handoff) | ✅ healthy, graphs captured, chat completion served |

`iommu=pt` A/B is moot: P2P/IPC channels work with translated IOMMU here.
Note HIP device order: 0,1 = the two 9060 XT, 2 = iGPU — pin
`HIP_VISIBLE_DEVICES=0,1` anyway.

## Caveats

- RCCL is downgraded 2.30.7 → 2.27.7 inside the image. You lose post-2.27.7
  RCCL features; the 3 stubbed APIs are no-ops (watch logs for
  `rccl-extra-stub:`). Tuning model 0 applies to gfx1200; LL is disabled on
  gfx12 upstream anyway.
- Upstream status: AMD decided PCIe atomics *remain* an RCCL dependency
  (ROCm#6074 closed 2026-10-02). The clean long-term fixes are (a) the CLR
  load-time refuse-by-name + opt-in (rocm-systems#11277, closed unmerged —
  worth resurrecting), or (b) not declaring `hidden_hostcall_buffer` in
  RCCL's device linker when no `__ockl_*` symbols remain. Neither is needed
  for this machine to work today.
- Your 35B AWQ model dir from the handoff trial no longer exists on disk;
  re-download and `./run-vllm.sh <path>` — the RCCL path is model-independent
  and proven above. Any remaining failures would be model/kernel-support
  issues in vLLM 0.29, not collectives.

## Layout

- `repro_rccl.py`, `run-repro.sh` — minimal RCCL A/B
- `Dockerfile.vllm-rccl-nobhostcall`, `stubs/` — the fix
- `run-vllm.sh` — TP=2 serve launcher
- `dual-radeon-vllm/` — upstream investigation this builds on (MIT, cadamcat)
- `rccl-7.1.1.1/` — RCCL source at the fix commit (for rebuilds)
- `lib/` — prebuilt no-hostcall lib + SHA256SUMS (see cadamcat releases v0.1.0)
