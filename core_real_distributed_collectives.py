import os, time, torch
import torch.distributed as dist
import torch.multiprocessing as mp

def worker_benchmark(rank: int, world_size: int, results_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29507"
    # Init real multi-process distributed process group (same API as NCCL on multi-GPU nodes)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)

    # 1. Profile Small-Message Latency Bound vs. Large-Message Bandwidth Bound (ZeRO-3 All-Gather)
    metrics = {}
    for num_elems in (1024, 1_048_576):  # 4 KB (latency-bound) vs. 4 MB (bandwidth-bound)
        local_shard = torch.ones(num_elems // world_size, dtype=torch.float32) * (rank + 1)
        gathered = torch.empty(num_elems, dtype=torch.float32)
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(20):
            dist.all_gather_into_tensor(gathered, local_shard)
        dist.barrier()
        elapsed_ms = (time.perf_counter() - t0) / 20.0 * 1000.0
        bytes_moved = num_elems * 4
        gbps = (bytes_moved / 1e9) / max(elapsed_ms / 1000.0, 1e-9)
        metrics[num_elems] = (round(elapsed_ms, 3), round(gbps, 3))

    # 2. Verify Reduce-Scatter Gradient Synchronization Parity across Ranks
    grad_tensor = torch.full((world_size * 4,), float(rank + 1))
    out_shard = torch.zeros(4)
    dist.reduce_scatter_tensor(out_shard, grad_tensor, op=dist.ReduceOp.SUM)
    expected_sum = sum(r + 1 for r in range(world_size))
    parity_ok = bool(torch.allclose(out_shard, torch.full((4,), float(expected_sum))))

    if rank == 0:
        results_queue.put((metrics, parity_ok))
    dist.destroy_process_group()

if __name__ == "__main__":
    world_size = 2
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    mp.spawn(worker_benchmark, args=(world_size, q), nprocs=world_size, join=True)
    metrics, parity_ok = q.get()

    small_ms, small_gbps = metrics[1024]
    large_ms, large_gbps = metrics[1_048_576]
    print(f"[REAL MULTI-PROCESS TORCH.DISTRIBUTED | {world_size} RANKS]")
    print(f"  4 KB All-Gather (Latency-Bound)   : {small_ms:.3f} ms | Effective BW={small_gbps:.3f} GB/s")
    print(f"  4 MB All-Gather (Bandwidth-Bound) : {large_ms:.3f} ms | Effective BW={large_gbps:.3f} GB/s ({round(large_gbps / max(small_gbps, 1e-6), 1)}x higher throughput via gradient bucketing!)")
    print(f"[REDUCE-SCATTER COLLECTIVE PARITY] Cross-Rank Sum Verified={parity_ok}")
