# Inference optimization experiments

The independent `profile_latency.py` scripts use [model-forward timing](latency.md) for cross-device comparisons. The separate `run.py` validation tool keeps its CPU-to-CPU policy interval. Keep those records out of forward tables.

## Directory layout

| Path | Role |
| --- | --- |
| [run.py](run.py) | Real-checkpoint end-to-end policy timing & action validation from captured `.npz` observations |
| [DOM latency](../dynamic/dynamicvla_dom/README.md#profile-latency) | Time native model sampling on prepared device inputs from a captured DOM window |
| [bench_synthetic.py](bench_synthetic.py) | Zero-checkpoint, zero-simulator cross-device 3-protocol (`original` / `lossless` / `lossy`) benchmark |
| [capture/capture_libero.py](capture/capture_libero.py), [capture/capture_robocasa.py](capture/capture_robocasa.py) | Capture real simulator observations (`.npz` + manifest) for offline policy replay |
| [microbench/bench_integer.py](microbench/bench_integer.py), [microbench/bench_convolution.py](microbench/bench_convolution.py) | Operator-level microbenchmarks for CUTLASS INT8/INT4 Linear and Conv tactics |

Use [run.py](run.py) to time a complete policy call, from a prepared CPU observation to a CPU action chunk. Loading, weight packing, compilation, graph capture and warmup are measured separately. The case runners record simulator and control time. Output labels are in English.

Start with the [hands-on timing example](../../docs/hands-on.en.md#hardware) or [Cosmos recipe](../../docs/cosmos-quantization.md). This page defines input, switch and measurement interfaces.

The model forward implementations live in `src/robotics_bench/models/`: PaliGemma/Gemma/SigLIP for PI0.5, policy/sampler/DiT for Cosmos and FastVLM/action expert for DynamicVLA. Install their loader, framework and VAE/attention dependencies in the model environment. The source directories list upstream files, adaptations and licenses.

Use the [shared launcher](../../docs/environment_setup.en.md). Set the case paths in `.local/repro.json` and use `./repro prepare` for missing static assets.

```bash
./repro policy pi05_libero \
  --input /path/to/prepared-observation.npz \
  --task 'pick up the alphabet soup and place it in the basket' \
  --gpu 0 --output-dir runs/optimization/pi05/trial-001 \
  --enable flow_loop --enable mask_cache --enable rope \
  --enable gated_residual --enable gelu_mul --enable norm --enable cuda_graph \
  --repeats 10 --profile
```

For PI0.5, supply an NPZ with prepared LeRobot CPU observation keys. For Cosmos, use the raw image/proprio keys of the selected case. Add `--validation-input` and `--validation-seed` to compare more observations and random seeds. Use the task instruction saved with the input.

Each optimization run first measures original BF16. Integer runs also measure BF16 with the same shared optimizations, so you can separate the benefit of quantization from the other switches:

```bash
export CUDA_HOME=/path/to/compatible-cuda
# Add to the PI0.5 command above:
# --precision int8 --quant-scope text --enable shared_quant --enable activation_quant_fusion
```

Integer formats use signed INT8/packed INT4, dynamic per-row activation scale, per-output-channel weight scale, S32 accumulation and BF16 output. Preparation, packing and conversion are timed. Tactics 0–7 select CUTLASS tiles through `--integer-tactic`; headers come from `src/robotics_kernels/ampere_ada/third_party/cutlass/`. FP4/FP8 have separate encodings and sources under `blackwell/`, with `tools/build_blackwell.py` for target-device validation. Record action differences for every precision.

<a id="dynamicvla-dom"></a>
## DynamicVLA + DOM

Complete a [DOM episode](../dynamic/dynamicvla_dom/README.md) and use the same checkpoint and model environment. This command measures the loaded policy at its native precision.

```bash
OMP_NUM_THREADS=1 ./repro policy dynamicvla_dom \
  --input runs/dynamic/dynamicvla_dom/demo/observations/000000-window.npz \
  --gpu 0 --dom-native --sampling-steps 10 --profile-id gpu_native \
  --warmup 5 --repeats 21 --output-dir runs/inference/dom-native
```

The loader reads the instruction and frame indices from the JSON file next to each NPZ. `--metadata` selects a different JSON for the primary input. `--task` overrides the instruction for every input. For an older single frame, the loader repeats it to fill the checkpoint window and records `repeat_initial_frame` in `manifest.json`. Use `--rotation` to match the DOM run if it used a representation other than Euler angles.

Timing starts with raw CPU images and end-effector state in memory. It includes preprocessing, transfers, tokenization, generation, delta conversion and CPU quaternion poses for the whole chunk. Each call generates a fresh chunk. File I/O, simulator steps, transport, pacing and injected delays stay outside the interval. `measurements.json` reports synchronized samples, median and P95. A per-action mean that includes cached selections cannot serve as whole-chunk latency.

For cross-device latency comparisons, use the [DOM model-forward profiler](../dynamic/dynamicvla_dom/README.md#profile-latency). The `latency.csv` from `run.py` covers the full CPU-to-CPU policy interval. Its original row uses `--profile-id` (default GPU name). Other rows append `-<configuration-id>`. Keep the two timing scopes in separate directories.

Omit `--dom-native` for the BF16 optimization benchmark. The VLM, expert and prefix projections use BF16. Action input and output projections stay FP32. The default quantization scopes are `text` and `expert`. Use `--validation-input` and `--validation-seed` for action comparisons, and `--profile` for a separate trace.

## Cosmos options

Cosmos uses `./repro policy cosmos_libero` or `./repro policy cosmos_robocasa` with the corresponding resource report and `--quant-scope dit`. Shared switches include `modulation`, `gated_residual`, `cuda_graph`; integer preparation adds `shared_quant`/`activation_quant_fusion`.

`norm_modulation_quant` requires `modulation`, `modulation_quant`, INT4/INT8 and `dit`. It fuses non-affine LayerNorm, AdaLN and packing where all consumers are integer projections; other boundaries retain native normalization. BF16 intermediate rounding is retained, but FP32 reduction order can change actions. The shared LIBERO/RoboCasa adapter records same-precision drift. Remove this default-off switch to restore native LayerNorm.

`residual_norm_modulation_quant` requires `norm_modulation_quant` and `gated_residual`. It adds the preceding residual at cross-attention/MLP input boundaries, writes BF16 for the skip path and normalizes inside the kernel. Mixed-format/unquantized boundaries and the final MLP residual stay separate. It shares the normalization rounding tradeoff and defaults off.

Add the following to an existing Cosmos INT4/INT8 command that already enables
`modulation` and `gated_residual` to evaluate the complete fusion:

```bash
--enable modulation_quant --enable norm_modulation_quant --enable residual_norm_modulation_quant
```

Each output includes a manifest, repeated timings, numerical checks, checkpoint audit and `measurements.json`. `--profile` adds separate CUDA traces, tables and `profile-breakdown.json`.

Report same-precision equality, quantization drift and paired task success separately. Compute speedups directly from the same cohort's BF16 anchor.

You can apply a selected configuration to a rollout with the case launcher's `--model-runtime owned`, `--enable`, `--precision`, `--quant-scope` and `--integer-tactic` options. Switches default off; PI0.5 `cuda_graph` also needs `flow_loop`.

Use one model instance for serialized calls and keep its weights fixed while a graph or cache is active. Reinstall the optimization context after changing weights. Select `native` for the reference runtime; it rejects local optimization switches.

Capture several real initial observations using the matching case environment:

```bash
./repro capture pi05_libero --suite libero_object --task-id 0 \
  --initial-states 0,1,2 --gpu 0 \
  --output-dir runs/optimization/inputs/pi05-object
```

Use `observation-000.npz` as `--input`, others as repeatable `--validation-input`. Capture records actual task text and initial states. It runs the simulator; timing replays only the saved observations.

PI0.5 `empty_image_cache` requires `cuda_graph` and caches fixed missing-camera placeholder encodings. Real images are re-encoded. Camera-role changes invalidate the graph; embedding storage lasts as long as the graph.

## Integer fusion and tuning

The implementation is under `src/robotics_kernels/ampere_ada/`; portable fusion
and graph helpers are under `common/`, while Blackwell keeps its own sources.

Add independent switches to the complete policy benchmark or case launcher:

```bash
# INT8 or INT4 uses actual integer Tensor Core GEMM:
# --precision int4 --integer-tactic 1 --quant-scope text
# --enable shared_quant --enable activation_quant_fusion
# --enable integer_pack_reuse
# Optional ablations:
# --enable integer_qkv
# --enable integer_gate_up       # PI0.5 gated MLP only
# --enable integer_group_views   # requires projection grouping
```

`integer_grouped` enables both QKV and Gate-Up grouping, partitioned by compatible integer format. `integer_group_views` removes explicit slice copies; consumers determine further layout work. Buffers belong to one serialized model call.

To compare several configurations with one loaded model, pass `--variants FILE`. The JSON list accepts `id`, `precision`, `switches`, `scopes` and `tactic`; omitted values come from the CLI. Give each entry a unique filename-safe ID. Shared switches must match the CLI unless you add `--ablate-shared`; quantization switches may differ. The output includes action arrays and comparisons with the first row at the same precision. Timing continues for finite outputs, with the observed action differences recorded.

Measure individual shapes separately from complete policy latency:

```bash
./repro python cosmos_libero benchmarks/inference/microbench/bench_integer.py --case both --gpu 0 \
  --pack-reuse --output-dir runs/optimization/integer/round-001
```

Shapes come from recorded PI0.5 text/Cosmos DiT calls and projection concatenations. `prepared_gemm` excludes activation preparation; `complete_linear` includes it. Both use CUDA events around repeated graph nodes. JSON retains every tactic/sample; CSV selects the fastest observed complete Linear per shape/precision. Apply a tactic explicitly and validate it in the complete policy on that GPU.

Charts separate matrix, reduction, copy/cast, normalization, quantization and pointwise work. GPU sums and synchronized policy medians remain distinct; more than four profiles are paginated with the original anchor repeated.

`integer_biasless` explicitly selects a specialized no-bias epilogue; biased modules retain their normal epilogue.

PI0.5 `condition_projection_cache` requires `condition_cache` and `flow_loop`. It caches projections of registered immutable timestep embeddings, while observation-dependent states are recomputed. Keep weights/timestep settings fixed or reinstall the context; graphs retain their projection buffers.

`--ablate-shared` permits shared-switch changes and inserts matched BF16 measurements for each distinct set.

[Progressive quantization](../../docs/protocols/progressive-quantization.md) defines Cosmos `--progressive-sweep`, `--quant-tier` and the matched [Cosmos LIBERO quantization pilot](../static/cosmos_libero/evaluate_pilot.py), using this repository's measured BF16 reference.

Use Cosmos DiT or PI0.5 `--quant-scope text` for the documented recipes; action-expert/diffusion scope measurements remain exploratory.

Cosmos `modulation_quant` requires integer precision and `modulation`. It keeps native LayerNorm, fuses BF16 modulation with dynamic quantization and prepares only the formats each mixed-tier consumer needs. Packed data stays inside the model; CPU action output is unchanged. Check same-format actions and complete-policy latency.

## RoboCasa and remaining Cosmos hotspots

RoboCasa uses its own Python environment, the `cases.cosmos_robocasa` bindings, three cameras and H=32; LIBERO uses H=16.

Capture a real reset observation and read its actual instruction from the
generated manifest before starting replay:

```bash
./repro capture cosmos_robocasa \
  --task TurnOffMicrowave --layout-id 1 --style-id 1 --env-seeds 0 1 2 \
  --gpu 0 --output-dir runs/optimization/inputs/robocasa-001
```

```bash
./repro policy cosmos_robocasa \
  --input runs/optimization/inputs/robocasa-001/observation-000.npz \
  --task 'press the stop button on the microwave' --gpu 0 --steps 5 \
  --precision int4 --quant-scope dit --integer-tactic 1 \
  --enable modulation --enable gated_residual --enable cuda_graph \
  --enable shared_quant --enable activation_quant_fusion --enable integer_pack_reuse \
  --output-dir runs/optimization/robocasa/int4-001 --profile
```

Capture selects RoboCasa EGL with a physical numeric GPU index and saves post-settling images, actual language, scene state and fingerprints. Use that language for replay, whose timing excludes simulation.

These shared switches default off; compare quantized variants with matched BF16 controls:

| Switch | Scope and boundary |
| --- | --- |
| `vae_norm_fusion` | Wan VAE native channel-norm reduction, followed by fused division, scale, affine and bias. BF16 rounding boundaries are retained. |
| `vae_silu_fusion` | Requires `vae_norm_fusion`; also fuses adjacent SiLU using a table generated by the installed Torch implementation. |
| `vae_spatial_padding` | Encoder-only experiment inspired by worldmodel/Wan: retain explicit causal time padding, move symmetric spatial padding into the convolution descriptor, and skip zero-padding copies. No cache survives between requests. |
| `vae_condition_prefix` | Shared LIBERO/RoboCasa action-only path: execute only complete causal encoder chunks needed by each case's conditioning prefix. Retain the full raw input, final latent projection, normalization and diffusion/noise shapes. Auxiliary clean-latent suffixes are not preserved. |
| `cross_kv_cache` | Cache native text K/V projections and norms within each policy request. Refresh fixed-address buffers outside the DiT graph; retain their storage in the graph and invalidate on layout changes. Query-dependent attention still runs. |
| `attention_sdpa_flash` / `attention_sdpa_efficient` / `attention_sdpa_math` / `attention_flash_attn` | Select exactly one dense DiT attention backend. QKV, RoPE and output projections remain unchanged; unsupported kernels raise rather than falling back. VAE attention keeps its native backend. |
| `conv_cutlass_c96_0` ... `conv_cutlass_c96_7` | Explicit VAE 96-to-96, 3x3x3, stride-one family ablation on channels-last 3D inputs. Other modules/layouts remain native with recorded reasons. `conv_cutlass_c96` is an alias for tactic 0. |
| `conv_cutlass_0` ... `conv_cutlass_7` | Experimental broader dispatch for supported BF16 Conv2d/3d modules. These are explicit tactics, not automatic fastest-kernel selection. |

CUTLASS preserves causal padding/cache handling; complete-call timing includes activation/output layout conversion, while weight packing is initialization work. Convolution/attention reduction changes can affect actions, so compare both output and full-policy latency.

Set `--cudnn-benchmark` before loading the model in a fresh process; changing it later preserves cached plans. The manifest records benchmark/benchmark_limit, deterministic and TF32 settings. Keep each cuDNN mode in its own cohort.

`src/robotics_kernels/ampere_ada/convolution.py` defines the 8 explicit tactics (tile/warp/stages) and layout handling.

```bash
./repro python cosmos_robocasa benchmarks/inference/microbench/bench_convolution.py \
  --trace runs/optimization/robocasa/int4-001/candidate-trace.json \
  --gpu 0 --limit 12 --warmup-ms 500 \
  --output-dir runs/optimization/robocasa/conv-tactics-001
```

Integer GEMM fuses scale, bias and BF16 conversion in its epilogue. Activation quantization/packing still writes GPU buffers. QKV grouping is an independent switch; CUDA Graph replays kernels rather than fusing GEMM, residual and row-quantization boundaries.

`src/robotics_bench/optimizations/cosmos/vae_memory.py` owns spatial padding; its method reference is worldmodel revision `51529dc48047c61c17bd25fc088c8569c005ddd1`, `wan/modules/vae2_1.py`. The context changes symmetric spatial padding before convolution planning and restores it/methods on exit; asymmetric downsample padding stays native. Check descriptor-induced rounding and complete-policy latency.

Cosmos action inference encodes VAE inputs with future-image decoding disabled. Preserve its temporal window, tail handling and request cache lifecycle. Decoder batching, upsample folding, FP32 encoder kernels and SM110-specific C96 epilogues require separate applicability checks.

`vae_condition_prefix` uses one adapter and encoder gate for the supported cases:

| Case | Raw / latent frames | Fixed conditioning frames | Action horizon | Camera keys |
| --- | --- | --- | --- | --- |
| LIBERO | 33 / 9 | 4 | 16 | `primary_image`, `wrist_image` |
| RoboCasa | 41 / 11 | 5 | 32 | `primary_image`, `secondary_image`, `wrist_image` |

With the 16-frame encoder window, both cases execute the first 1+16 frames. LIBERO skips 16 trailing frames; RoboCasa skips 16+8. Finite feature tensors fill omitted chunks before the unchanged full projection (9/11 latent frames). The model geometry selects the case; normalization/SiLU share an implementation. Enable independently with `--enable vae_norm_fusion --enable vae_silu_fusion --enable vae_condition_prefix`. Native RNG seeding/cache clearing remain, and every denoise validates the unconditioned suffix. This action-only path omits `orig_clean_latent_frames`; consumers of that suffix must leave `vae_condition_prefix` off. Direct VAE calls outside engine action requests retain native encoding.

`cross_kv_cache` prepares K/V once per request, even when the prompt repeats. Queries and attention outputs are recomputed. If the context changes during a request, the call fails; tensors without version counters are checked against a saved copy. Complete-policy timing includes these checks, copies and refreshes.

Use the cache for serialized inference with identity text projection and fixed weights/precision. Image cross-attention, training and context parallelism are unsupported. Give concurrent requests separate model instances.

## Cross-device zero-checkpoint end-to-end timing (`bench_synthetic.py`)

To measure end-to-end model latency and speedup across arbitrary CUDA GPUs (e.g. RTX 6000 Ada, RTX 3090/4090, A100, Jetson AGX Orin `SM87`, AGX Thor) **without downloading checkpoints, tokenizers, external repos, or simulators**, run `bench_synthetic.py` with the three explicit protocols:

1. **`original`**: unmodified BF16 model, 0 optimizations.
2. **`lossless`**: lossless optimizations only (BF16 fusions + CUDA Graph).
3. **`lossy`**: tiered quantization (`INT8`, Cosmos progressive mixed `W4-T3/T6/T8`, `INT4`; or PI0.5 `INT8 text`, `INT8 text+expert`, `INT4 text`).

Bind the [inference runtime](../../docs/environment_setup.en.md#additional-scripts) and check the [target build settings](../../docs/cross-device-inference-benchmarks.md). The [YAML recipe](../../configs/studies/cross_device_inference.yaml) holds the protocols and measurement parameters for each model.

```bash
./repro study plan cross_device_inference
```

```bash
./repro study run cross_device_inference --select model=cosmos_dit_robocasa \
  --profile-id agx_orin --gpu 0
```

```bash
./repro study report cross_device_inference --profile-id agx_orin
```

### Choosing a workload for a new device

| Model | Timing without trained weights | Scope and requirements |
| --- | --- | --- |
| DynamicVLA + DOM | [profile_latency.py](../dynamic/dynamicvla_dom/README.md#profile-latency) | Device-ready inputs through the last denoising step. Two cameras, two frames, SmolLM2, 20 actions. Bring the window, sidecar, tokenizer and language model config. |
| DynamicVLA architecture preset | `--model dynamicvla` | Single 512×512 image, Qwen2 text config and 50 actions. This preset measures the model forward and cannot calibrate DOM replay. |
| Cosmos | [LIBERO](../static/cosmos_libero/profile_latency.py) and [RoboCasa](../static/cosmos_robocasa/profile_latency.py) | Full action paths include the VAE and the conditioned DiT. The separate `cosmos_dit_*` presets only time the DiT. |
| π0.5 | [profile_latency.py](../static/pi05_libero/profile_latency.py) | Model forward with prepared image tensors, token IDs, masks and noise. |
| Ψ₀ | [profile_latency.py](psi0/profile_latency.py) | Vision, language and action forward for the 36-D or 78-D preset. |
| πR² | [profile_latency.py](pir2/profile_latency.py) | Full forward with one streaming update. The three-protocol tool also supports cached VLM features. |
| KINETIX | [profile_latency.py](../dynamic/kinetix/profile_latency.py) | Native JAX FP32. The [historical PyTorch FP16 archive](../../docs/kinetix-hardware-latencies.md) is separate. |
| LingBot-VA + RoboTwin | [profile_latency.py](../static/lingbot_robotwin/profile_latency.py) | Uses local LingBot-VA source with cached prompt embeddings. Times third-chunk video and action sampling after the cache update. |

Use model-forward measurements for architecture comparisons. For task quality, always run the trained policy with the case-specific input and control protocol.

For the three-protocol `bench_synthetic.py`, `cosmos_libero` and `cosmos_robocasa` select the full action models. Passing `--profile` additionally emits per-tier Chrome traces (`<variant>-trace.json`), top-40 kernel tables (`<variant>-profile.txt`), and aggregated operator-category breakdowns (`profile_breakdown.json` and `profile_breakdown.md`). Outputs (`summary.json` and `summary.csv`) record both synchronized wall time and `torch.cuda.Event` GPU time, and explicitly tag `weights: "random_init_timing_only"` so timing measurements are never conflated with trained-model accuracy or closed-loop task success. Recorded cross-device results are tracked in [docs/cross-device-inference-benchmarks.md](../../docs/cross-device-inference-benchmarks.md).
