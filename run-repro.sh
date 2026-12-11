#!/bin/bash
# usage: ./run-repro.sh <image> [extra docker env...]
# Minimal RCCL A/B: stock lib -> expect hipErrorIllegalState; patched -> expect OK.
set -u
IMG="${1:?image}"
shift || true
# render/video gids on host (from ls -l /dev/dri): render=990ish, use --group-add by name is not
# accepted by docker for host groups in all versions; resolve numeric gids:
RENDER_GID=$(stat -c %g /dev/dri/renderD128)
VIDEO_GID=$(stat -c %g /dev/dri/card1)
docker run --rm --ipc=host --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$RENDER_GID" --group-add "$VIDEO_GID" \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,COLL,GRAPH,ENV \
  "$@" \
  -v /home/amd-omarchy/Work/rccl-gfx1200-fix/repro_rccl.py:/repro_rccl.py:ro \
  "$IMG" \
  python3 -c "import torch,time;print('torch',torch.__version__,'count',torch.cuda.device_count(),[torch.cuda.get_device_properties(i).name for i in range(torch.cuda.device_count())],flush=True)" \
  || true
timeout 240 docker run --rm --ipc=host --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri \
  --group-add "$RENDER_GID" --group-add "$VIDEO_GID" \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0,1 \
  -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,COLL,GRAPH,ENV \
  "$@" \
  -v /home/amd-omarchy/Work/rccl-gfx1200-fix/repro_rccl.py:/repro_rccl.py:ro \
  "$IMG" \
  torchrun --nproc_per_node=2 --master_port=29511 /repro_rccl.py
echo "repro exit=$?"
