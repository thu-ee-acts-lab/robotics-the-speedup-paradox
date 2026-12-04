# System, Memory, Tail-Latency & Serving Lossless Playbook

GPU kernel optimization alone fails when the real bottleneck lives in CPU preprocessing, PCIe/H2D copies, dynamic-shape allocator churn, P99 tail spikes, or multi-request scheduling. Audit these four system layers before (and alongside) writing custom kernels.

---

## 1. End-to-End Wall-Clock Waterfall & Host/I/O Overlap

Before touching any model layer, time one full request end-to-end on synchronized wall clock and break down every millisecond:

```text
Total Request Wall Time
 ├── CPU Preprocess (image decode / resize / normalize / tokenizer)
 ├── H2D Copy (host -> device)
 ├── GPU Compute (Stage 1: Vision/VAE -> Stage 2: LLM/DiT -> Stage 3: Head/Decode)
 ├── D2H Copy (device -> host)
 └── CPU Postprocess (detokenizer / action unscaling / image encode)
```

- **Rule of thumb**: If `GPU Compute < 80%` of Total Request Wall Time, fix Host/I/O **before** chasing small GPU kernel wins:
  1. **Pinned Memory + Async Overlap**: Allocate host staging buffers with `pin_memory=True` and run H2D/D2H (`non_blocking=True`) on a dedicated copy stream overlapped with compute on the main stream (double-buffered for streaming/video/control loops).
  2. **Move heavy preprocessing to GPU**: Image resize, color conversion, normalization, and patchification on CPU often take `5–30 ms` on edge ARM CPUs; moving them to GPU (Triton/DALI/fused PyTorch ops) typically cuts them to `< 0.5 ms`.
  3. **Eliminate mid-pipeline host syncs**: Never call `.item()`, `.cpu()`, `print(tensor)`, or `torch.cuda.synchronize()` between stages on the hot path.

---

## 2. Compiler-First Decision Boundary

Do not hand-write custom Triton/CUDA kernels for every op by default. Use compilers as a fast, low-maintenance probe first:

| Scenario | Recommended First Move | When to Hand-Write Triton / CUDA Instead |
| --- | --- | --- |
| Standard elementwise / activation / norm chains on static shapes | Test `torch.compile(mode="reduce-overhead")` or TensorRT/ONNX-RT | Compiler fails to fuse across custom boundaries, causes graph breaks, or misses exact layout (`NDHWC`) |
| Fixed-shape deployment on NVIDIA with standard ops | Benchmark TensorRT engine as a lossless reference | Model uses dynamic control flow, custom quantization formats (NVFP4/MXFP8/INT4 PreQuant), or research agility is needed |
| Cross-block algebraic fusions (`QKV-split + QKNorm + RoPE + joint cat`, `Residual + Norm + AdaLN`) | Hand-write 1-pass Triton kernel | Compilers rarely discover semantic cross-tensor layout/concat fusions or hardware PTX/TMA swizzles automatically |

---

## 3. Dynamic Shapes, Memory Governance & Tail Latency (P95 / P99)

Median latency hides production failures. For serving and real-time control, **P95/P99 tail latency** and **peak memory** are first-class metrics:

1. **Shape Bucketing + Shared CUDA Graph Memory Pool**:
   - Real LLMs (variable prompt/batch lengths) and Diffusion models (multiple resolutions) cannot rely on one hardcoded static shape.
   - Define discrete **shape buckets** (e.g. `batch ∈ {1, 2, 4, 8}`, `seq_len ∈ {128, 256, 512, 1024}`), pad inputs to the next bucket, and capture one CUDA Graph per bucket sharing a single **`torch.cuda.graph_pool_handle()`** so memory is reused instead of multiplied across buckets.
2. **Eliminate Allocator Churn & GC Spikes**:
   - Dynamic variable-size allocations trigger PyTorch CachingAllocator splits/`cudaMalloc` stalls (`5–50 ms` P99 spikes!).
   - Preallocate static KV caches, output buffers, and scratch workspaces once at initialization; avoid `torch.cuda.empty_cache()` in steady-state loops; disable or schedule Python `gc` outside latency-critical control ticks.
3. **Peak Memory & Unified-Memory Pressure**:
   - Track `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per stage.
   - On large-resolution Video DiT / 3D VAE or unified-memory edge SoCs (e.g. Jetson), watch for OS memory pressure / swap stalls; use exact causal prefix pruning, in-place residual ops, or spatial/temporal VAE tiling when activation peaks exceed budget.
4. **Burst vs Thermal Steady-State (Edge / Mobile Hardware)**:
   - Short 10-iteration benchmarks measure **cold burst clocks**, which can be 15–35% faster than **thermal steady-state** clocks after 3–5 minutes of continuous load.
   - Lock power/clock modes (`nvpmodel` / `jetson_clocks`) for deterministic A/B kernel comparisons, AND run a separate sustained 3–5 minute load test before claiming production real-time feasibility.

---

## 4. Serving, Multi-Request & Distributed Lossless Levers

When optimizing beyond single-request single-GPU latency:

- **LLM Prefill vs Decode Separation**:
  - Track **TTFT** (Time-To-First-Token, prefill, compute-bound) and **TPOT / ITL** (Time-Per-Output-Token, decode, memory-BW-bound) independently — an optimization that speeds up prefill may hurt decode or vice versa.
- **Cross-Request Prefix Caching (RadixAttention / System-Prompt & Vision-Prefix KV Cache)**:
  - Strictly lossless: reuse KV blocks across requests sharing the same system prompt, few-shot prefix, or static camera/scene context.
- **Continuous Batching & Chunked Prefill**:
  - Prevent long prefills from stalling active decode iterations (protecting TPOT P99 while raising Goodput).
- **Speculative Decoding (Mathematically Exact Lossless Acceleration)**:
  - Draft tokens with a small model / Medusa / EAGLE / n-gram head and verify in one batched target-model forward pass using exact rejection sampling — mathematically identical output distribution while converting memory-bound `M=1` decode into higher-arithmetic-intensity batched verification.
- **Multi-GPU Parallelism (TP / SP / CP) Communication-Computation Overlap**:
  - When models span multiple GPUs, profile NCCL `AllReduce` / `AllGather` / `AllToAll` as its own mandatory profiler bucket (`comm`). Overlap collective communication with GEMM/Attention tiles (e.g. Async-TP, Ring/Ulysses Sequence Parallelism) and treat `comm` as a first-class term in the Amdahl analysis.
