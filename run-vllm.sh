#!/bin/bash
# vLLM-ROCm TP=2 on dual RX 9060 XT (gfx1200), ROCm 10.1 image + no-hostcall RCCL.
# usage: ./run-vllm.sh <model-dir-or-hf-id> [extra vllm serve args...]
set -eu
MODEL="${1:?model path or HF id}"; shift || true
IMG="${IMG:-vllm-rocm10.1-rccl-nobhostcall-gfx1200}"
RENDER_GID=$(stat -c %g /dev/dri/renderD128)
VIDEO_GID=$(stat -c %g /dev/dri/card1)
exec docker run --rm -it --ipc=host --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$RENDER_GID" --group-add "$VIDEO_GID" \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -p 127.0.0.1:8000:8000 \
  "$IMG" \
  vllm serve "$MODEL" \
  --served-model-name qwen36-awq \
  --tensor-parallel-size 2 \
  --max-model-len 204800 \
  --gpu-memory-utilization 0.92 \
  --port 8000 --host 0.0.0.0 "$@"
