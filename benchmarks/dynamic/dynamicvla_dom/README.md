# DynamicVLA + DOM

通过独立的 PyTorch 客户端和 Isaac Sim 服务端评估运动物体任务。可分别改变物体初速度、动作专家采样步数和推理时延。

<a id="environments-and-resources"></a>
## 运行

按[环境指南](../../../docs/environment_setup.md)准备模型、仿真环境和 DOM 场景 JSON。在仓库根目录用 Bash 指定路径。

```bash
dom=(
  --model-python /path/to/dynamicvla-env/bin/python
  --sim-python /path/to/isaacsim/python.sh
  --checkpoint /path/to/dynamicvla_checkpoint
  --scene-dir /path/to/dom_scenes --object-dir /path/to/dom_objects
  --env-cfg /path/to/scene.json --franka-usd /path/to/franka.usd
  --model-gpu 0 --sim-gpu 1 --seed 42 --episode-seed-mode
)
bash benchmarks/dynamic/dynamicvla_dom/run.sh "${dom[@]}" \
  --streaming --sampling-steps 10 --object-speed-scale 1.25 --episodes 2 \
  --latency-profile benchmarks/dynamic/dynamicvla_dom/latency.synthetic.csv \
  --hardware synthetic_slow --output-dir runs/dynamic/dynamicvla_dom/demo --dry-run
```

`--dry-run` 打印解析后的速度、时延和启动命令。正式执行时去掉该参数，使用新的输出目录。`--no-record-video` 关闭录像。

- `--object-speed-scale` 默认为 1。只缩放 `scene.object.init_state.lin_vel` 的三个分量，保持方向、初始角速度和其他物体不变。0 表示零初速度。后续运动由物理引擎决定。
- `--sampling-steps`（兼容 `--num-steps`）对应 s，默认沿用 checkpoint。`--episode-seed-mode` 使模型与仿真在每回合使用 `seed + episode_id`，默认模型沿用连续随机流。
- `--streaming` 启用[按动作时间索引执行](https://arxiv.org/pdf/2601.22153#page=4)。服务端在每次控制时按 `control_index - chunk_observation_index` 选择完整预测块的有效后缀。新预测覆盖同一时刻的旧动作，没有有效动作就保持上一目标。默认顺序模式从每块的第一个动作开始执行。

## 预热与回合边界

每次启动在正式计时前预热一次。服务端单独重置场景，采集相机与末端状态，经 ZMQ 发送给策略。预热用首帧补齐历史，沿所选推理路径生成动作，服务端执行一次 `env.step`，跳过注入延迟。客户端清空历史、动作、worker 队列和事件，模型与仿真重新设置正式回合的随机种子，服务端重置环境。预热不计入回合、视频或动作统计。正式回合前三帧仍用于积累历史。

服务端与客户端需使用同一版本。观测和事件暂存在内存，回合结束后写盘。异常中断时当前回合可能没有完整记录。

## 时延选项

四个参数互斥。默认使用本机实际速度和原生节奏。改变时延时固定物体速度、采样步数、seed 和计时开关。

| 选项 | 生效方式 |
| --- | --- |
| `--extra-delay-ms 100` | 每次生成完成、动作传回 CPU 后再等 100 ms，保留原生节奏补偿。 |
| `--target-latency-ms 200` | 关闭节奏补偿，在墙钟上补足本次生成至 200 ms，实际耗时超出时直接释放并记录 `overshoot_ms`。 |
| `--virtual-latency-ms 95` | 在仿真时间回放固定时延，0 可作零延迟基线。 |
| `--latency-profile FILE --hardware ID` | 从 CSV 按 `profile_id,sampling_steps` 选取唯一的 `latency_ms`，走虚拟回放。仅有一个档位时可省略 `--hardware`。 |

[示例时延表](latency.synthetic.csv)只含合成值。研究硬件时可用[真实输入 benchmark](../../inference/README.md#dynamicvla-dom)生成 `latency.csv`。虚拟回放逐步交换观测，实际计算耗时只影响宿主耗时。流式每次释放后在首个可用控制边界重新预测，顺序模式等当前动作块耗尽再请求。

原生控制周期保持 40 ms。虚拟释放时刻精确记录，执行取首个不早于释放的控制步。例如 95 ms 在第 3 步生效，流式丢弃 3 条动作。所有 0 到 40 ms 之间的正时延均落到下一步。20 条动作的流式预测延迟达到 800 ms 时整块过期。

## 读结果

- `observations/000000.npz` 保存首帧，`000000-window.npz` 保存首次提交推理的观测窗口。同名 JSON 给出任务指令和帧索引。回合从 0 编号。
- `client-actions.jsonl` 的实时顺序模式用 `phase` 标记整块生成（`refill`）和取缓存动作（`cache_pop`）。只用整块生成时延标定虚拟回放。
- `case-manifest.json`、`effective-config.json` 和 `episodes.jsonl` 记录配置、实际 reset 速度与回合结果。`client.log`、`server.log` 分别记录两个进程。
- `requests.jsonl` 区分生成、接收和过期，按 `episode_id,chunk_id` 关联。`--measure-inference` 额外同步设备，记录 `model_compute_ms`。`effective_service_ms` 包含生成、原生节奏与注入等待，不含客户端图像预处理和 ZMQ 传输。流式 worker 包括输入传输，顺序客户端从准备好输入后开始计时。
- `episode-*-controls.jsonl` 记录实际应用的目标。`summary.json` 和 `summary.md` 中 `action_delay_sim_ms` 统计每个应用块的首次执行延迟，`observation_age_sim_ms` 还包含之后的动作和保持步。两者另有墙钟指标。没有模型来源的初始保持步不计入年龄。
- 有生成记录但未应用任何动作的回合记作 `policy_starved`。缺失模型生成证据的空回合会使评估报错。
