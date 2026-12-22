# 独立模型计时 / Per-case latency profiling

在仓库根目录选择对应的 `profile_latency.py`，用该模型的 Python 环境运行。每个脚本只负责一个 case，可独立运行。计时默认随机初始化，只用于速度研究。评估动作质量或任务成功率仍需训练权重。

Choose the script for your case and use its Python environment. All scripts accept `measure` and `merge`. Random initialization is for timing only. No simulator or trained weights are required for these measurements.

**统一计时范围为模型前向**（`workload.scope = model_forward`）。计时前准备设备端输入并同步。每次样本覆盖一次完整采样调用，包含该次调用内的全部去噪迭代。设备端模型输出就绪即停表。单位为同步墙钟毫秒。加载、输入传输、外部预处理、单独的历史缓存更新、动作后处理及回传均在计时外。

Each sample covers one model forward including the requested sampling loop, from ready device inputs to ready device outputs. PyTorch uses CUDA fences and JAX blocks on the result. Times are synchronized wall durations. This interval excludes preprocessing, host transfers, action decoding and separate history updates.

| Case | 独立脚本 / Script | 默认步数 / Default steps | 模型前向 / Model forward |
| --- | --- | ---: | --- |
| Cosmos + LIBERO | [profile_latency.py](../static/cosmos_libero/profile_latency.py) | 5 | 双相机，Wan 编码、状态注入及 DiT 去噪，输出 9 潜帧 |
| Cosmos + RoboCasa | [profile_latency.py](../static/cosmos_robocasa/profile_latency.py) | 5 | 三相机，Wan 编码、状态注入及 DiT 去噪，输出 11 潜帧 |
| LingBot-VA + RoboTwin | [profile_latency.py](../static/lingbot_robotwin/profile_latency.py) | 动作 50，视频 25 | 固定历史深度的第三块视频与动作生成 |
| KINETIX | [profile_latency.py](../dynamic/kinetix/profile_latency.py) | 1、2、3、4、5 | JAX FP32 `FlowPolicy.action`，输出 8 × 6 |
| DynamicVLA + DOM | [profile_latency.py](../dynamic/dynamicvla_dom/profile_latency.py) | 1、2、5、10 | [双帧输入](../dynamic/dynamicvla_dom/README.md#profile-latency)的 `VLAFlowMatching.sample_actions` |
| π0.5 + LIBERO | [profile_latency.py](../static/pi05_libero/profile_latency.py) | 10 | PaliGemma 与动作专家，输出 50 × 32 |
| Ψ₀ | [profile_latency.py](psi0/profile_latency.py) | 10 | 视觉、语言和动作预测，WBC 为 30 × 36，SONIC 为 30 × 78 |
| πR² | [profile_latency.py](pir2/profile_latency.py) | 1 | 视觉语言编码和一次流式 DiT 更新，输出 40 × 132 |

## 测量 / Measure

以下示例共用参数名。先选择空闲设备，将 `--profile-id` 换成区分硬件和功耗设置的标签。`--power-mode` 只记录设置。`--gpu` 选择设备，不指定时使用第一张可见 GPU。`--dry-run` 打印计划，不加载模型、不写文件。

Use a new output directory for each run. Supply the same step counts, seed, warmup and repeat counts on the devices you want to compare. Add `--dry-run` to check the plan first.

```bash
python benchmarks/static/cosmos_libero/profile_latency.py measure \
  --profile-id device_a --gpu 0 --sampling-steps 1 5 \
  --warmup 5 --repeats 21 --output-dir runs/latency/cosmos_libero/device_a

python benchmarks/static/cosmos_robocasa/profile_latency.py measure \
  --profile-id device_a --gpu 0 --sampling-steps 1 5 \
  --warmup 5 --repeats 21 --output-dir runs/latency/cosmos_robocasa/device_a

python benchmarks/static/lingbot_robotwin/profile_latency.py measure \
  --lingbot-source /path/to/lingbot-va --profile-id device_a --gpu 0 \
  --sampling-steps 50 --video-steps 25 --warmup 5 --repeats 21 \
  --output-dir runs/latency/lingbot_robotwin/device_a

python benchmarks/dynamic/kinetix/profile_latency.py measure \
  --profile-id device_a --gpu 0 --sampling-steps 1 2 3 4 5 \
  --warmup 5 --repeats 21 --output-dir runs/latency/kinetix/device_a
python benchmarks/static/pi05_libero/profile_latency.py measure \
  --profile-id device_a --gpu 0 --sampling-steps 1 10 \
  --warmup 5 --repeats 21 --output-dir runs/latency/pi05/device_a

python benchmarks/inference/psi0/profile_latency.py measure \
  --profile-id device_a --gpu 0 --variant wbc --sampling-steps 1 10 \
  --warmup 5 --repeats 21 --output-dir runs/latency/psi0/device_a

python benchmarks/inference/pir2/profile_latency.py measure \
  --profile-id device_a --gpu 0 --sampling-steps 1 \
  --warmup 5 --repeats 21 --output-dir runs/latency/pir2/device_a
```

### π0.5、Ψ₀、πR²

π0.5 的独立入口验证过 Transformers 4.53.3，使用 2 个有效图像视角、1 个掩蔽视角和 200 个文本 token。Ψ₀ 可用 `--variant sonic` 切换动作空间，结果单独存放。πR² 固定单步，指定其他步数会报错。缓存命中消融保留在原三协议工具中。

Use Transformers 4.53.3 for π0.5. Run the WBC and SONIC variants separately. The πR² entry always includes the VLM and supports one streaming update per forward.

### Cosmos

使用支持 BF16 的 CUDA 环境，安装 PyTorch、torchvision、NumPy、einops 和 packaging。输入为预先准备的设备端图像、机器人状态、文本嵌入和噪声。视频帧在计时前排好。计时覆盖 Wan2.1 3D VAE 编码、状态注入和带条件掩码的 28 层 DiT 去噪。停表后验证 LIBERO 的 16 × 7 和 RoboCasa 的 32 × 7 动作读取。默认 `--attn-backend torch`，也可指定 `auto` 或 `transformer_engine`。

The full action benchmark includes the causal VAE encoder and conditioned DiT through the final denoised latents. The legacy DiT-only benchmark excludes the VAE and has a separate scope.

### LingBot-VA

使用 [LingBot-VA](https://github.com/Robbyant/lingbot-va) 模型环境和显式传入的本地源码（已验证版本 `7c6ffa9`），无需 RoboTwin。随机构建视频动作 Transformer 和两套流式 VAE，使用预先准备的正负文本嵌入。默认模型驻留 GPU，添加 `--cpu-offload` 将 VAE 放到 CPU。`--sampling-steps` 控制动作去噪，`--video-steps` 单独控制视频去噪。

每次重置后生成首块，再按 16 和 32 条指令所对应的时间点提供 4 和 8 个合成关键帧。每次缓存更新都收到前一块完整预测。计时从第三块首次视频网络调用到最后一次动作网络输出就绪。视频和动作各自包含一次末尾预测缓存写入，实际调用次数见 `transformer_calls`。单独的历史缓存更新与动作解码不计入。

Timing starts at the first video transformer call of chunk three and ends at its last action transformer output. Each branch includes its final prediction-cache pass.

### KINETIX

使用 [case 运行环境](../dynamic/kinetix/requirements-runtime.txt) 中的 JAX、Flax、NumPy 和 einops。脚本直接构造仓内 FlowPolicy，不加载关卡或策略文件。每档采样步数单独 JIT，输入和参数在计时前准备，噪声由原生 `action` 生成，用 `jax.block_until_ready` 同步，停表后再将结果拷回主机。用 `--cpu` 替换 `--gpu 0` 可在 CPU 验证。单设备 CSV 可传给对应 case 的 `run.py --latency-profile`。

This is a native JAX measurement. Keep it separate from the [historical PyTorch FP16 profiles](../../docs/kinetix-hardware-latencies.md). The default hardware archive is unchanged.

## 结果与合并 / Results and merge

- `manifest.json` 记录 case、设备、计时范围、输入描述和权重来源。
- `measurements.json` 按 `sampling_steps` 保存预热阶段首个主样本 `first_call_ms`、正式调用 `samples_ms`、中位数 `median_ms` 和 `p95_ms`。预热至少一次，每档至少测三次。首次调用不混入稳态统计。
- `latency.csv` 使用 `profile_id,sampling_steps,latency_ms`，最后一列是正式样本的中位数。`--profile-id` 应区分硬件和运行设置，跨 case 使用独立目录。

使用同一 case 的脚本合并完整结果目录。`merge` 拒绝旧计时范围。已有 CSV 只有三列，使用前请核对配套清单中 `workload.scope` 和 `forward_path`。将前向时延用于虚拟回放时，只模拟模型计算这一段。合并检查工作量、步数、样本数量和设备标签，重新计算中位数。不同模型的时间边界和输出尺寸不同，不能直接据此计算跨模型加速比。

Merge only model-forward runs from the same case and workload. Re-measure historical end-to-end profiles before comparing them. The script recomputes medians from raw samples, writes source manifests to `sources.json` and groups the measurements by device label.

```bash
python benchmarks/dynamic/kinetix/profile_latency.py merge \
  --runs runs/latency/kinetix/device_a runs/latency/kinetix/device_b \
  --output-dir runs/latency/kinetix/combined
```
