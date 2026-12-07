"""
dist_utils.py —— 单卡 / 多卡 (DDP 数据并行) 通用工具。

  python train_encoder.py                      # 机器上有 >=2 张 GPU 时, 自动用 torchrun 重启自己, 每张卡一个进程
  python train_encoder.py num_gpus=2           # 只用前两张
  python train_encoder.py multi_gpu=False      # 只用 1 张卡
  torchrun --nproc_per_node=2 train_encoder.py # 手动启动也可以 (此时不会再自动重启)
"""
import os
import sys
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist

from config import Config

cfg = Config()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return rank() == 0


def log(*args, **kwargs):
    """只有 rank 0 打印, 避免多卡时每行输出重复多遍。"""
    if is_main():
        print(*args, **kwargs, flush=True)


def barrier():
    if is_dist():
        dist.barrier()


@contextmanager
def main_first():
    """rank 0 先执行 (比如下载/缓存数据集), 其它进程等它做完再执行。"""
    if not is_main():
        barrier()
    yield
    if is_main():
        barrier()


def maybe_relaunch_with_torchrun():
    """直接 `python train_xxx.py` 且有多张可用 GPU 时, 用 torchrun 重新启动自己; 已经在 torchrun 里则什么都不做。"""
    if "WORLD_SIZE" in os.environ or not cfg.multi_gpu:
        return
    if not (str(cfg.device).startswith("cuda") and torch.cuda.is_available()):
        return
    n = torch.cuda.device_count() if cfg.num_gpus is None else min(int(cfg.num_gpus), torch.cuda.device_count())
    if n <= 1:
        return
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n}",
           sys.argv[0], *sys.argv[1:]]
    print(f"检测到 {torch.cuda.device_count()} 张 GPU, 使用其中 {n} 张: 用 torchrun 启动 {n} 个进程 (DDP 数据并行)...",
          flush=True)
    os.execv(sys.executable, [sys.executable, *cmd[1:]])


def setup():
    """返回 (device, local_rank)。torchrun 启动时初始化进程组; 单进程时什么都不初始化。"""
    use_cuda = str(cfg.device).startswith("cuda") and torch.cuda.is_available()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world > 1:
        local = int(os.environ["LOCAL_RANK"])
        if use_cuda:
            torch.cuda.set_device(local)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo", timeout=timedelta(minutes=60))
        device = torch.device("cuda", local) if use_cuda else torch.device("cpu")
    else:
        local = 0
        device = torch.device(cfg.device)
        if use_cuda:
            torch.cuda.set_device(device)
    return device, local


def cleanup():
    if is_dist():
        dist.barrier()
        dist.destroy_process_group()


def wrap_ddp(model, device, local_rank):
    """
    find_unused_parameters=True 是必须的:
      * MoE 里某个专家在某个 batch 里可能一个 token 都没分到, 它的参数就没有梯度
      * 阶段 2 前几个 epoch 冻结 DeepEncoder, 之后解冻
    """
    if not is_dist():
        return model
    from torch.nn.parallel import DistributedDataParallel as DDP

    if device.type == "cuda":
        return DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    return DDP(model, find_unused_parameters=True)


def all_reduce_sum(values, device):
    """对一组标量求和 (各进程的统计量合并)。"""
    t = torch.tensor(values, dtype=torch.float64, device=device)
    if is_dist():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t.tolist()
