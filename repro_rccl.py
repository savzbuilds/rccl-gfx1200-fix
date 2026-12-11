#!/usr/bin/env python3
"""Minimal dual-GPU RCCL reproducer: torchrun --nproc_per_node=2 repro_rccl.py"""
import os, torch, torch.distributed as dist

rank = int(os.environ.get("RANK", "0"))
local = int(os.environ.get("LOCAL_RANK", "0"))
print(f"[rank{rank}] torch={torch.__version__} devices={torch.cuda.device_count()} "
      f"dev{local}={torch.cuda.get_device_properties(local).name if torch.cuda.device_count()>local else '?'}", flush=True)
torch.cuda.set_device(local)
dist.init_process_group(backend="nccl", rank=rank, world_size=2,
                        init_method="env://", device_id=torch.device(f"cuda:{local}"))
t = torch.ones(1024, device=f"cuda:{local}") * (rank + 1)
dist.all_reduce(t)
torch.cuda.synchronize()
ok = t[0].item() == 3.0
print(f"[rank{rank}] all_reduce {'OK' if ok else 'WRONG'}: {t[0].item()}", flush=True)
dist.barrier(); dist.destroy_process_group()
print(f"[rank{rank}] DONE", flush=True)
