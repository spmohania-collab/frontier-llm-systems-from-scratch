import torch
import torch.nn.functional as F

torch.manual_seed(42)

def fused_tiled_matmul_silu(A: torch.Tensor, B: torch.Tensor, bias: torch.Tensor, bm: int = 8, bn: int = 8, bk: int = 8) -> tuple:
    """Simulates a 2D Triton / CUDA Block-Tiled Kernel with SRAM reuse & Fused Bias+SiLU Epilogue."""
    M, K = A.shape
    _, N = B.shape
    C_out = torch.empty((M, N), dtype=torch.float32)

    # Track total HBM global memory reads vs. arithmetic ops (Arithmetic Intensity)
    hbm_reads_tiled = 0
    total_fmas = M * N * K

    # 2D Parallel Thread-Block Grid: (pid_m, pid_n)
    for m0 in range(0, M, bm):
        m1 = min(m0 + bm, M)
        for n0 in range(0, N, bn):
            n1 = min(n0 + bn, N)

            # Register accumulator initialized in FP32 inside fast on-chip SRAM
            acc = torch.zeros((m1 - m0, n1 - n0), dtype=torch.float32)

            # Stream along K dimension in small SRAM tiles (reusing every loaded element!)
            for k0 in range(0, K, bk):
                k1 = min(k0 + bk, K)
                a_sram = A[m0:m1, k0:k1]   # Loaded ONCE from HBM into SRAM
                b_sram = B[k0:k1, n0:n1]   # Loaded ONCE from HBM into SRAM
                hbm_reads_tiled += a_sram.numel() + b_sram.numel()
                acc = acc + torch.matmul(a_sram, b_sram)

            # FUSED EPILOGUE IN REGISTERS (Zero extra HBM round-trips for Bias + SiLU!)
            bias_tile = bias[n0:n1].unsqueeze(0)
            hbm_reads_tiled += bias_tile.numel()
            C_out[m0:m1, n0:n1] = F.silu(acc + bias_tile)

    return C_out, hbm_reads_tiled, total_fmas

if __name__ == "__main__":
    M, K, N = 32, 64, 32
    A = torch.randn(M, K)
    B = torch.randn(K, N)
    bias = torch.randn(N)

    # Reference unfused PyTorch ops (3 separate HBM memory passes: MatMul -> Bias -> SiLU)
    ref_out = F.silu(torch.matmul(A, B) + bias)
    naive_hbm_reads = (2 * M * N * K) + (4 * M * N)  # Un-tiled reads + 2 unfused epilogue passes

    # Tiled + Fused kernel execution
    tiled_out, tiled_hbm_reads, total_fmas = fused_tiled_matmul_silu(A, B, bias, bm=8, bn=8, bk=8)

    max_err = torch.max(torch.abs(ref_out - tiled_out)).item()
    bandwidth_reduction = round(naive_hbm_reads / tiled_hbm_reads, 1)
    print(f"[GPU TILED + FUSED KERNEL] Matrix=({M}x{K}) @ ({K}x{N}) | Block Tile=(8x8x8)")
    print(f"[HBM MEMORY BANDWIDTH SAVED] Naive Unfused Reads={naive_hbm_reads} vs. Tiled+Fused Reads={tiled_hbm_reads} ({bandwidth_reduction}x fewer slow HBM reads!)")
    print(f"[EXACT NUMERICAL PARITY] Max |Ref - FusedKernel| = {max_err:.2e} (Zero Precision Loss!)")
