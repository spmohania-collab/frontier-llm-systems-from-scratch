import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

FP8_E4M3_MAX = 448.0

def quantize_fp8_block_scaled(x: torch.Tensor, block_size: int = 16) -> tuple:
    """Simulates DeepSeek-V3 / H100 Fine-Grained Block-Scaled FP8 (E4M3) Quantization."""
    orig_shape = x.shape
    flat = x.reshape(-1, block_size)
    # Per-block dynamic scale factor mapping block absmax -> 448.0
    absmax = flat.abs().max(dim=-1, keepdim=True).values.clamp(min=1e-8)
    scale = FP8_E4M3_MAX / absmax
    scaled = (flat * scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)

    # Simulate 3-bit mantissa rounding precision of FP8 E4M3 (~8 discrete steps per power of 2)
    exp = torch.floor(torch.log2(scaled.abs().clamp(min=2**-9)))
    step = torch.pow(2.0, exp - 3.0)
    q_fp8 = torch.round(scaled / step) * step

    # Dequantize back to FP32 accumulator
    dequant = (q_fp8 / scale).reshape(orig_shape)
    return dequant, scale.mean().item()

class FP8QuantizedLinear(nn.Module):
    """FP8 Forward Pass with Straight-Through Estimator (STE) Gradients for Quantization-Aware Training."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_q, _ = quantize_fp8_block_scaled(x, block_size=16)
        w_q, _ = quantize_fp8_block_scaled(self.weight, block_size=16)
        # Straight-Through Estimator (STE): quantized in forward, smooth gradient in backward!
        x_ste = x + (x_q - x).detach()
        w_ste = self.weight + (w_q - self.weight).detach()
        return F.linear(x_ste, w_ste)

if __name__ == "__main__":
    # Create activation tensor with outliers up to 1200.0 (exceeds raw FP8 max 448.0!)
    A = torch.randn(16, 64) * 50.0
    A[0, 0] = 1200.0
    B = torch.randn(64, 32) * 0.5

    ref_matmul = torch.matmul(A, B)

    # 1. Naive unscaled FP8 clipping (clips outliers at 448.0 -> huge distortion!)
    naive_a = A.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
    naive_err = (ref_matmul - torch.matmul(naive_a, B)).abs().mean().item()

    # 2. Frontier Block-Scaled FP8 quantization
    a_deq, _ = quantize_fp8_block_scaled(A, block_size=16)
    b_deq, _ = quantize_fp8_block_scaled(B, block_size=16)
    scaled_err = (ref_matmul - torch.matmul(a_deq, b_deq)).abs().mean().item()

    # 3. Verify STE backward pass through FP8QuantizedLinear
    fp8_layer = FP8QuantizedLinear(64, 32)
    out = fp8_layer(A)
    out.pow(2).mean().backward()

    print(f"[FP8 E4M3 QUANTIZATION] VRAM & Bandwidth Cut = 2.0x (16-bit BF16 -> 8-bit FP8)")
    print(f"[DYNAMIC BLOCK SCALING] Naive Unscaled FP8 Error={naive_err:.4f} vs. Block-Scaled FP8 Error={scaled_err:.4f} ({round(naive_err / max(scaled_err, 1e-8), 1)}x lower error!)")
    print(f"[STE BACKPROP CHECK] Gradients Healthy={fp8_layer.weight.grad is not None and torch.isfinite(fp8_layer.weight.grad).all()}")
