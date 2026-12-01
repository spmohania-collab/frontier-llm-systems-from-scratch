# Frontier LLM Architectures, Distributed Systems & RLVR From Scratch

Clean-room, zero-wrapper PyTorch & formal verification implementations covering the complete modern frontier AI stack—from GPU SRAM block-tiling and ZeRO-3 sharding up to DeepSeek MLA/MoE, Tree Speculative Decoding, DPO/GRPO alignment, Sparse Autoencoders, and Z3 theorem proving.

## Verified Implementations & Benchmarks

| Module | Frontier Mechanism | Verified Output Metric |
| :--- | :--- | :--- |
| `core_gpu_tiled_kernel.py` | 2D Block-Tiled MatMul + Fused Bias/SiLU Epilogue | **8.2x** fewer slow HBM reads (`8.58e-6` parity) |
| `core_zero3_sharding.py` | FSDP / ZeRO-3 Parameter, Gradient & Adam State Sharding | **2.0x** per-rank VRAM cut (`8.94e-8` bit-exact parity) |
| `core_modern_transformer.py` | `RMSNorm` + `RoPE` + `Grouped-Query Attention` + `SwiGLU` | **4x** KV-cache reduction (`8 Q` / `2 KV` heads) |
| `core_deepseek_moe.py` | Shared + Top-2 Routed MoE with Auxiliary-Free Load Balancing | **42.7%** active params/token, balanced routing |
| `core_deepseek_mla.py` | Multi-Head Latent Attention (`c_kv` + decoupled `RoPE`) | **8.0x** KV-cache compression (`256 -> 32` floats/tok) |
| `core_deepseek_mtp.py` | Multi-Token Prediction (`t+1`, `t+2`) + Speculative Decoding | **2 tokens** verified in **1** parallel forward pass |
| `core_tree_speculative_decoding.py` | EAGLE/Medusa Branching Tree Topology Causal Mask | **6** draft branches verified with zero sibling leakage |
| `core_nano_deepseek_pretrain.py` | End-to-End Mini-DeepSeek LM (`Warmup + Cosine LR` + `Grad Clip`) | Loss converged `43.15 -> 0.0329` with coherent generation |
| `core_dpo_alignment.py` | Reference-Anchored Direct Preference Optimization (`DPO`) | Margin `+12.018` (`4.04e8x` safer preference ratio) |
| `frontier_z3_prover.py` | Symbolic SMT Theorem Proving (`Microsoft Z3`) | Algebraically proved invariants (`unsat` counterexample) |
| `frontier_sae_interpretability.py` | Sparse Autoencoder (`L1` Dictionary Feature Disentanglement) | Recovered 6 superposed concepts (`Cosine Sim > 0.95`) |

## Quickstart
```bash
pip install torch z3-solver
python core_nano_deepseek_pretrain.py
```
