# DynamicVLA + DOM

通过独立的 PyTorch 客户端和 Isaac Sim 服务端评估运动物体任务。可分别改变物体初速度、动作专家采样步数和推理时延。

<a id="environments-and-resources"></a>
## 运行

[Runtime setup](../../../docs/environment_setup.en.md) · [DOM-CR walkthrough](../../../docs/reproduce.md#dom)

```bash
./repro doctor dynamicvla_dom
```

```bash
./repro run dynamicvla_dom --env-cfg /path/to/scene.json --seed 42 --episode-seed-mode \
  --streaming --sampling-steps 10 --object-speed-scale 1.25 --episodes 2 \
  --latency-profile benchmarks/dynamic/dynamicvla_dom/latency.synthetic.csv \
  --hardware synthetic_slow --output-dir runs/dynamic/dynamicvla_dom/demo --dry-run
```

`--dry-run` 打印解析后的速度、时延和启动命令。正式执行时去掉该参数，使用新的输出目录。默认关闭录像。加 `--record-video` 保存每回合的 MP4，也可以用 `--no-record-video` 显式关闭录像。

- `--object-speed-scale` 默认为 1。只缩放 `scene.object.init_state.lin_vel` 的三个分量，保持方向、初始角速度和其他物体不变。0 表示零初速度。后续运动由物理引擎决定。
- `--sampling-steps`（兼容 `--num-steps`）对应 s，默认沿用 checkpoint。`--episode-seed-mode` 使模型与仿真在每回合使用 `seed + episode_id`，默认模型沿用连续随机流。
- `--streaming` 启用[按动作时间索引执行](https://arxiv.org/pdf/2601.22153#page=4)。服务端在每次控制时按 `control_index - chunk_observation_index` 选择完整预测块的有效后缀。新预测覆盖同一时刻的旧动作，没有有效动作就保持上一目标。默认顺序模式从每块的第一个动作开始执行。

## 预热与回合边界

每组条件在首个正式回合前预热一次。服务端重置场景，采集相机与末端状态，经 ZMQ 发送给策略。客户端用首帧补齐历史，沿所选推理路径生成动作。服务端执行一次 `env.step`，预热期间跳过注入延迟。正式回合开始前，客户端清空历史、动作队列和事件，模型与仿真重新设置随机种子，服务端再次重置环境。预热不计入回合、视频或动作统计。

服务端与客户端需使用同一版本。观测和事件暂存在内存，回合结束后写盘。异常中断时当前回合可能没有完整记录。

<a id="delay-options"></a>
## 时延选项

四个参数互斥。默认使用本机实际速度和原生节奏。改变时延时固定物体速度、采样步数、seed 和计时开关。

| 选项 | 生效方式 |
| --- | --- |
| `--extra-delay-ms 100` | 每次生成完成、动作传回 CPU 后再等 100 ms，保留原生节奏补偿。 |
| `--target-latency-ms 200` | 关闭节奏补偿，在墙钟上补足本次生成至 200 ms，实际耗时超出时直接释放并记录 `overshoot_ms`。 |
| `--virtual-latency-ms 95` | 在仿真时间回放固定时延，0 可作零延迟基线。 |
| `--latency-profile FILE --hardware ID` | 从 CSV 按 `profile_id,sampling_steps` 选取唯一的 `latency_ms`，走虚拟回放。仅有一个档位时可省略 `--hardware`。 |

[示例时延表](latency.synthetic.csv)只含合成值。研究硬件时请换用对应 DOM 模型、精度和输入的[模型前向计时](#profile-latency)。虚拟回放逐步交换观测，实际计算耗时只影响宿主耗时。头三帧用于历史观测，流式每次释放后在首个可用控制边界重新预测，顺序模式等当前动作块耗尽再请求。

原生控制周期保持 40 ms。虚拟释放时刻精确记录，执行取首个不早于释放的控制步。例如 95 ms 在第 3 步生效，流式丢弃 3 条动作。所有 0 到 40 ms 之间的正时延均落到下一步。20 条动作的流式预测延迟达到 800 ms 时整块过期。

## 读结果

- `observations/000000.npz` 保存首帧，`000000-window.npz` 保存首次提交推理的观测窗口。同名 JSON 给出任务指令和帧索引。回合从 0 编号。
- `client-actions.jsonl` 的实时顺序模式用 `phase` 区分整块生成（`refill`）和取缓存动作（`cache_pop`）。这两类操作的加权均值用于分析每条动作的开销。跨设备比较请使用[模型前向计时](#profile-latency)，核对从 CPU 观测到动作可用的耗时请使用[完整策略计时](../../inference/README.md#dynamicvla-dom)。
- `case-manifest.json`、`effective-config.json` 和 `episodes.jsonl` 记录配置、实际 reset 速度与回合结果。`client.log`、`server.log` 分别记录两个进程。
- `requests.jsonl` 区分生成、接收和过期，按 `episode_id,chunk_id` 关联。`--measure-inference` 额外同步设备，记录 `model_compute_ms`。`effective_service_ms` 包含生成、原生节奏与注入等待，不含客户端图像预处理和 ZMQ 传输。流式 worker 包括输入传输，顺序客户端从准备好输入后开始计时。
- `episode-*-controls.jsonl` 记录实际应用的目标。`summary.json` 和 `summary.md` 中 `action_delay_sim_ms` 统计每个应用块的首次执行延迟，`observation_age_sim_ms` 还包含之后的动作和保持步。两者另有墙钟指标。没有模型来源的初始保持步不计入年龄。
- 有生成记录但未应用任何动作的回合记作 `policy_starved`。缺失模型生成证据的空回合会使评估报错。

## 在同一场景批量运行

同一个场景可以复用 Isaac Sim、模型和通信连接。以下命令使用同一场景和配置，在两档初速度下各跑 4 种采样步数。每组一个回合，默认顺序控制，等待期间保持上一条指令。保持 40 ms 物理步长。

```bash
./repro run dynamicvla_dom --env-cfg /path/to/scene.json --seed 42 --episode-seed-mode \
  --sampling-steps 1 2 5 10 --object-speed-scale 1 1.25 \
  --parallel-start --rgb-only --fast-cache --episodes 1 \
  --output-dir runs/dynamic/dynamicvla_dom/dom-cr-batch
```

任一参数有多个值时，按步数和物速的所有组合依次运行。`--episodes` 指每组回合数。切换条件时按原始场景速度重新设置物体默认线速度，执行一次独立预热，清空历史和动作队列。重置后在计时前刷新相机，不推进物理步。批量模式自动启用 `--episode-seed-mode`，每组从同一 seed 重新编号。渲染和实时调度仍可能改变观测与任务结果。单组沿用原有输出结构和种子选项。

三个开关可单独使用，默认关闭。隐藏地面统一使用包内的碰撞平面，保持原高度和碰撞材质，建场无需访问远程地面资产。

| 开关 | 生效范围 |
| --- | --- |
| `--parallel-start` | 模型加载期间创建场景，双方就绪后开始预热。 |
| `--rgb-only` | 创建相机时关闭语义分割，只传输和保存 checkpoint 要求的 RGB 视角。默认只创建策略相机。启用录像时保留全部场景相机。 |
| `--fast-cache` | 仅实时顺序控制。保留原始观测历史，缓存命中时跳过图像预处理，生成新块时按原时间索引组装输入。流式及虚拟回放请省略。 |

批量根目录的 `sweep-manifest.json` 记录整批起止时间。各组目录如 `s2-v125/` 独立保存配置、回合、观测、日志和汇总。子目录的时间不含共享启动和退出，`effective-config.json` 中的 `scene_setup_s` 和 `model_wait_s` 是整批共享的建场与等候模型时间。每组首回合在 `episodes.jsonl` 中单列 `warmup_s`。比较整批墙钟耗时请使用根目录记录，比较每步耗时请使用 `wall_duration_s / primitive_steps`。

需要配对视频时，在上方批量命令中加 `--record-video`。录像完成后可用[配对回放](../../../frontend/README.md#dom-cr)检查两档物速下的动作和时间轴。

```bash
./repro python core frontend/build_dom_cr.py runs/dynamic/dynamicvla_dom/dom-cr-batch
```

<a id="profile-latency"></a>
## 跨设备模型前向计时 / Cross-device forward timing

[profile_latency.py](profile_latency.py) 默认从 [DOM 网络配置](architecture/config.json) 随机初始化，保留 2 台相机、2 帧历史、时序注意力和 20 条动作。用已经录制的同一份 `*-window.npz` 和同名 JSON 在各设备上计时。每台设备需模型环境及本地 SmolLM2-360M 的配置与分词器，计时无需复制训练权重、Isaac Sim 或场景资产。需要测训练权重时显式添加 `--checkpoint DIR`。

Run on each CUDA device with the same recorded window, sidecar and cached SmolLM2-360M configuration and tokenizer. Random initialization is the timing default. To time trained weights, use the standalone `./repro profile dynamicvla_dom measure` command with `--checkpoint DIR`. Simulation and task success evaluation continue to require the checkpoint.

```bash
./repro study run hardware_latency --select case=dynamicvla_dom \
  --input /path/to/observations/000000-window.npz \
  --profile-id agx_orin_maxn_random --gpu 0 --power-mode MAXN
```

Study `--dry-run` prints the generated command. Use the standalone profiler’s `measure --dry-run` to validate camera names and frame indices.

- 没有完整历史的单帧录制不能用于该入口。`--input` 可列出多个窗口，每一轮按输入顺序各计一次。选择实际空闲的 GPU，按设备和功耗模式分别命名。`--power-mode` 记录操作者提供的设置，不切换设备功耗。
- 每档先预热，再按轮次和窗口配对噪声种子。图像处理、状态归一化、分词和噪声生成在计时前完成。同步墙钟覆盖 `VLAFlowMatching.sample_actions` 的视觉语言编码和全部去噪步，停在设备端输出就绪。动作裁剪、反归一化、绝对位姿转换和 CPU 回传均在计时外。
- 本地目录保留 `inputs/`、`manifest.json`、`measurements.json` 和 `latency.csv`。逐次样本、P95 和中位数均以毫秒为单位。随机初始化结果只用于速度比较。采集场景质量时始终使用训练权重。

将各设备的完整结果目录放在同一台机器上合并。下面两个名称仅作示例，需与实际生成的目录一致。

```bash
./repro profile dynamicvla_dom merge \
  --runs runs/studies/hardware_latency/agx_orin_maxn_random/dynamicvla_dom/attempt-001 \
         runs/studies/hardware_latency/agx_thor_maxn_random/dynamicvla_dom/attempt-001 \
  --output-dir runs/dom-latency/combined
```

合并仅接受 `model_forward`，核对计时配置、窗口和原始样本数，从样本重新计算每档中位数。在下方实验的 `plan` 命令中加 `--latency-profile runs/dom-latency/combined/latency.csv` 即可回放。实际控制按 40 ms 边界取用，详见[时延选项](#delay-options)。

Time the complete model forward on prepared device inputs. Preprocessing, output conversion and host transfers are excluded. Replaying this median models only forward latency. Each timed pass visits every input once. Merge complete run directories with matching settings. Replay uses the median of the recorded samples for each device and step count. Store random and trained results separately.

<a id="dom-study"></a>
## DOM-CR 跨场景实验 / Multi-scene studies

[实验入口](studies/dom_cr.py)使用 `.local/repro.json` 中的 DOM 资源。默认按顺序控制评估 `--tests-dir` 下的 `1-1_*.json`。每个场景从其 JSON 的 seed 起取 5 个连续种子，交叉 1、2、5、10 步与 1×、1.25× 初速度。完整 10 场景共 400 回合，默认使用本机实时时钟。

在 `plan` 时加 `--record-video` 可为整批开启录像。恢复实验时沿用 `study.json` 中的录像设置。

Recording defaults to off. Add `--record-video` to `plan` to enable it. Resumed studies keep the setting saved in `study.json`.

Use the same local DOM bindings. With 10 scenes, the default sequential study runs 400 trials across five seeds per scene, four step counts and two speeds.

```bash
./repro dom-study plan --tests-dir /path/to/dom_tests \
  --sampling-steps 1 2 5 10 --object-speed-scale 1 1.25 --episodes 5 \
  --output-dir runs/dynamic/dynamicvla_dom/dom-cr-study
```

```bash
./repro dom-study run --study-dir runs/dynamic/dynamicvla_dom/dom-cr-study --dry-run
./repro dom-study run --study-dir runs/dynamic/dynamicvla_dom/dom-cr-study
./repro dom-study status --study-dir runs/dynamic/dynamicvla_dom/dom-cr-study
./repro dom-study report --study-dir runs/dynamic/dynamicvla_dom/dom-cr-study
```

- `plan` 向新目录写入 `study.json`。可用 `--env-cfg a.json b.json` 代替目录，或用 `--seeds 42 47 53` 代替 `--episodes` 和 `--seed`。加 `--dry-run` 只打印计划。
- 硬件时延回放在 `plan` 时加 `--latency-profile benchmarks/dynamic/dynamicvla_dom/latency.synthetic.csv`。默认遍历表中全部档位，可用 `--hardware synthetic_fast synthetic_slow` 选取。示例数值为合成时延，两个档位共 800 回合。
- `run` 在相同场景、相同待跑条件的连续种子间共享进程。中断后重复同一命令，已确认回合按场景、种子、硬件档位、步数和物速跳过。每次启动独立写入 `runs/<场景>/attempt-*/`，保留失败记录。`status` 可在运行中查看进度。
- `run` 结束时自动汇总。`report` 可离线重建 `report.html`、`episodes.csv`、`per_scene.csv`、`summary.csv` 和 `summary.json`。按回合等权汇总成功率与 Wilson 95% 区间。未完成回合不计入分母。生成和执行的动作块、仿真时间与墙钟时间分别列出。`_success` 只统计成功回合，零成功时留空。`mean_penalized_sim_s` 对失败使用场景完整预算。`paired_` 列只比较相同场景、种子、物速与档位下和 10 步共同成功的回合。

[正式实验页](../../../frontend/README.md#dom-study)可跟踪进度，按硬件档位和场景筛选结果，回放相同种子的两个条件。虚拟时钟和中断前已确认的回合也可查看。

Repeat `run` to resume. Use `status` or the [study dashboard](../../../frontend/README.md#dom-study) to inspect progress. Each hardware profile adds another set of trials in virtual time. `report` rebuilds the offline plot and CSV files from confirmed episodes. It separates simulation and wall time, with paired metrics for trials that also succeeded at 10 steps.

## 对比渲染预设与虚拟时钟

`--rendering-mode` 选择 Isaac Lab 的 `balanced`（默认）或 `performance`。预设在建场时生效，每个预设单独启动。显式指定时，服务端在 `effective-config.json` 中记录运行时的 `rendering_mode` 和 `rtx_settings`，可核对 DLSS、采样光照及反射降噪。更换预设可能改变策略输入和动作。

固定双相机 RGB、场景和种子，分别比较原生实时控制和 95 ms 虚拟回放。每条命令运行两种采样步数与两档物速的组合。

```bash
for mode in balanced performance; do
  common=(--env-cfg /path/to/scene.json --seed 42 --episode-seed-mode --rendering-mode "$mode" --parallel-start --rgb-only
          --no-record-video --sampling-steps 2 10 --object-speed-scale 1 1.25)
  ./repro run dynamicvla_dom "${common[@]}" \
    --fast-cache --output-dir "runs/dynamic/dynamicvla_dom/real-$mode"
  ./repro run dynamicvla_dom "${common[@]}" \
    --virtual-latency-ms 95 --output-dir "runs/dynamic/dynamicvla_dom/virtual-$mode"
done
```

顺序虚拟回放在每步收发观测和回复，等待主机计算时暂停推进仿真。以 20 条动作的 checkpoint 为例，任务未终止时，第 3 步请求，连续释放时刻为 215 ms。第 6 步（240 ms）开始执行第一个动作，第 25 步执行最后一个动作，第 26 步再次请求。此例的 `action_delay_sim_ms` 是 120 ms。用 `requests.jsonl` 中的 `release_sim_seconds` 与 `receive_observation_index` 对照连续时间和实际控制边界。

比较渲染性能时，分别在同一时钟内按总控制步数加权计算墙钟均值。两种时钟的请求节奏不同，报告时分开列出任务结果、终止原因和实际动作延迟。

## 虚拟顺序控制下按需渲染

`--on-demand-render` 默认关闭。启用时需要关闭录像并使用虚拟延迟（固定值或时延表），仅用于顺序控制。实时控制、流式控制和完整录像仍使用逐帧路径。

以下两次运行使用同一场景、种子和预设。每个采样步数与物速组合各跑两个回合。

```bash
paired=(--env-cfg /path/to/scene.json --seed 42 --episode-seed-mode --rendering-mode balanced --parallel-start --rgb-only
        --virtual-latency-ms 95 --no-record-video --episodes 2
        --sampling-steps 2 10 --object-speed-scale 1 1.25)
./repro run dynamicvla_dom "${paired[@]}" \
  --output-dir runs/dynamic/dynamicvla_dom/full
./repro run dynamicvla_dom "${paired[@]}" --on-demand-render \
  --output-dir runs/dynamic/dynamicvla_dom/demand
```

首次请求及之前的相机观测全部保留。后续请求间隔等于等待释放的控制步数加上完整动作块的执行步数。上例中每块执行 20 步，请求间隔为 23 步。若 checkpoint 要求 `[-2, 0]`，第 26 步的请求使用第 24、26 步的图像。其余步跳过相机渲染和读回，仍推进物理、更新状态、收发控制消息和检查终止。

- `case-manifest.json` 中的 `options.on_demand_render` 标识开关，`effective-config.json` 的 `render_offsets` 给出所需历史偏移。
- `episode-*-controls.jsonl` 中的 `camera_sampled` 标识该步是否取图。`episodes.jsonl` 与 `summary.json` 的 `camera_samples` 按采样时间点计数，多视角只计一次。
- `requests.jsonl` 中虚拟模式的 `chunk_generated.observation_indices` 记录策略实际使用的帧号。对照实验应按场景、种子、采样步数和物速配对，核对帧号、释放时刻、首次应用步与任务结果。

渲染频率会影响时域降噪历史。即使帧号一致，图像、动作及任务结果也可能有差异。省略 `--on-demand-render` 可恢复逐帧渲染。
