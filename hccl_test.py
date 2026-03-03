import os
import torch
import torch.distributed as dist
import torch_npu

def setup():
    # torchrun 会自动注入 RANK、WORLD_SIZE、LOCAL_RANK 等环境变量
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch_npu.npu.set_device(local_rank)
    if dist.is_hccl_available():
        print("HCCL is available.")
    else:
        raise RuntimeError("HCCL is not available.")
    dist.init_process_group(backend="hccl")  # 关键：使用 HCCL 后端

    return rank, world_size, local_rank

def all2all_equal_sized(rank, world_size):
    # 示例1：等长切分（all_to_all_single 最简用法）
    # 每个 rank 发送 world_size 份等长分块，最终接收 world_size 份等长分块
    print(f"[rank {rank}] world_size={world_size}")
    chunk = 4
    send = torch.full((world_size * chunk,), rank, dtype=torch.float32, device="npu")
    print("send:", send.cpu().view(world_size, chunk))
    recv = torch.empty_like(send)
    if hasattr(dist, "all_to_all_single"):
        print("Using all_to_all_single ...")
    else:
        raise RuntimeError("torch.distributed.all_to_all_single is not available.")
    dist.all_to_all_single(recv, send)  # group 可省略=默认全局组
    print(f"[rank {rank}] recv:", recv.cpu().view(world_size, chunk))

def all2all_variable_sized(rank, world_size):
    # S[i][j] = j+1：每个发送方 i 给接收方 j 的块长
    in_splits  = [j + 1 for j in range(world_size)]          # 本 rank 作为发送方
    out_splits = [rank + 1 for _ in range(world_size)]        # 本 rank 作为接收方

    send = torch.arange(sum(in_splits), device="npu", dtype=torch.int32) + 100*rank
    recv = torch.empty(sum(out_splits), device="npu", dtype=torch.int32)

    dist.all_to_all_single(
        recv, send,
        output_split_sizes=out_splits,
        input_split_sizes=in_splits
    )
    print(f"[rank {rank}] recv shape={recv.numel()} splits={out_splits} data:", recv.cpu())


if __name__ == "__main__":
    print("Testing HCCL all_to_all ...")
    rank, world_size, local_rank = setup()
    dist.barrier()

    all2all_equal_sized(rank, world_size)
    dist.barrier()

    all2all_variable_sized(rank, world_size)
    dist.barrier()

    dist.destroy_process_group()
