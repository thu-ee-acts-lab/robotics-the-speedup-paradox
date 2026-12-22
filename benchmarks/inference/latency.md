# 独立模型计时 / Per-case latency profiling

在仓库根目录选择对应的 `profile_latency.py`，用该模型的 Python 环境运行。每个脚本只负责一个 case，可独立运行。计时默认随机初始化，只用于速度研究。评估动作质量或任务成功率仍需训练权重。

Choose the script for your case and use its Python environment. All scripts accept `measure` and `merge`. Random initialization is for timing only. No simulator or trained weights are required for these measurements.

| Case | 脚本 / Script | 默认步数 / Default steps | 同步墙钟范围 / Timed interval |
| --- | --- | ---: | --- |
| Cosmos + LIBERO | [profile_latency.py](../static/cosmos_libero/profile_latency.py) | 5 | 双相机，33 像素帧 → 9 潜帧 → 16 × 7 CPU 动作 |
| Cosmos + RoboCasa | [profile_latency.py](../static/cosmos_robocasa/profile_latency.py) | 5 | 三相机，41 像素帧 → 11 潜帧 → 32 × 7 CPU 动作 |
| LingBot-VA + RoboTwin | [profile_latency.py](../static/lingbot_robotwin/profile_latency.py) | 动作 50，视频 25 | 8 关键帧缓存更新开始至下一块 CPU 动作就绪 |
| KINETIX | [profile_latency.py](../dynamic/kinetix/profile_latency.py) | 1、2、3、4、5 | 679 维 CPU 观测 → JAX FP32 → 8 × 6 CPU 动作 |
| DynamicVLA + DOM | [profile_latency.py](../dynamic/dynamicvla_dom/profile_latency.py) | 1、2、5、10 | [录制的 CPU 观测窗口至 CPU 绝对动作块](../dynamic/dynamicvla_dom/README.md#profile-latency) |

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
```

### Cosmos

使用支持 BF16 的 CUDA 环境，安装 PyTorch、torchvision、NumPy、einops 和 packaging。输入为预先准备的设备端图像、机器人状态、文本嵌入和噪声。计时覆盖视频帧排列、Wan2.1 3D VAE 编码、状态注入、带条件掩码的 28 层 DiT 去噪、动作提取及 CPU 回传。排除文本编码、相机采集、环境执行、未来图像解码和数据集动作尺度还原。默认 `--attn-backend torch`，也可指定 `auto` 或 `transformer_engine`。

The full action benchmark includes the causal VAE encoder and conditioned DiT through normalized CPU actions. The legacy DiT-only benchmark excludes the VAE and has a separate scope.

### LingBot-VA

使用 [LingBot-VA](https://github.com/Robbyant/lingbot-va) 模型环境和显式传入的本地源码（已验证版本 `7c6ffa9`），无需 RoboTwin。随机构建视频动作 Transformer 和两套流式 VAE，使用预先准备的正负文本嵌入。默认模型驻留 GPU，添加 `--cpu-offload` 将 VAE 放到 CPU。`--sampling-steps` 控制动作去噪，`--video-steps` 单独控制视频去噪。

每次重置后生成首块，再按 16 和 32 条指令所对应的时间点提供 4 和 8 个合成关键帧。每次缓存更新都收到前一块完整预测。主样本直接计量最后一次更新开始至第三块动作返回，阶段明细见 `phases`。排除文本编码、WebSocket、仿真、调试写盘和重置。

The measured interval spans the eight-keyframe cache update and the following action generation at a fixed history depth. The first chunk, both cache updates and the next two generations also have separate samples.

### KINETIX

使用 [case 运行环境](../dynamic/kinetix/requirements-runtime.txt) 中的 JAX、Flax、NumPy 和 einops。脚本直接构造仓内 FlowPolicy，不加载关卡或策略文件。每档采样步数单独 JIT，输入和参数在计时前准备，噪声由原生 `action` 生成，返回前用 `jax.device_get` 同步。用 `--cpu` 替换 `--gpu 0` 可在 CPU 验证。单设备 CSV 可传给对应 case 的 `run.py --latency-profile`。

This is a native JAX measurement. Keep it separate from the [historical PyTorch FP16 profiles](../../docs/kinetix-hardware-latencies.md). The default hardware archive is unchanged.

## 结果与合并 / Results and merge

- `manifest.json` 记录 case、设备、计时范围、输入描述和权重来源。
- `measurements.json` 按 `sampling_steps` 保存预热阶段首个主样本 `first_call_ms`、正式调用 `samples_ms`、中位数 `median_ms` 和 `p95_ms`。预热至少一次，每档至少测三次。首次调用不混入稳态统计。
- `latency.csv` 使用 `profile_id,sampling_steps,latency_ms`，最后一列是正式样本的中位数。`--profile-id` 应区分硬件和运行设置，跨 case 使用独立目录。

使用同一 case 的脚本合并完整结果目录。合并检查工作量、步数、样本数量和设备标签，重新计算中位数。不同模型的时间边界和输出尺寸不同，不能直接据此计算跨模型加速比。

Merge only runs from the same case and workload. The script recomputes medians from raw samples, writes source manifests to `sources.json` and groups the measurements by device label.

```bash
python benchmarks/dynamic/kinetix/profile_latency.py merge \
  --runs runs/latency/kinetix/device_a runs/latency/kinetix/device_b \
  --output-dir runs/latency/kinetix/combined
```
