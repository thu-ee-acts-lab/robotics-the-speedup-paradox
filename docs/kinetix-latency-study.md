# Predictive TISED：从校准数据预测最佳采样步数

[English](kinetix-latency-study.en.md) · [实验操作总览](hands-on.md) · [环境配置](environment_setup.md) · [KINETIX 单次运行](../benchmarks/dynamic/kinetix/README.md)

这份教程回答一个问题：换一张 GPU 后，应该用多少个采样步？按照论文 [§4.5 Predictive TISED](https://arxiv.org/html/2606.28529v3#S4.SS5) 的方法，我们先测量策略质量、延迟带来的影响和硬件推理时间，再预测每个平台上表现最好的采样步数，最后运行实验检查预测。

准备好 JAX 环境和 RTC 权重后，按下文运行 Grasp、Half-cheetah、Walker。每个条件使用相同的 **1,024 个配对 seed（0–1023）**，默认按论文 §4.5 使用 `fine` 延迟映射。

[实验配方](../configs/studies/predictive_tised.yaml)统一定义任务、配对种子和两组校准网格。执行 `./repro study plan predictive_tised` 查看各阶段的延迟与回合数。可按[复现手册](reproduce.md#predictor)一次运行，也可按下文分阶段执行。

## 预测器如何工作

采样步数记为 **s**，对应 `--sampling-steps`；它与一回合生成的动作块数量是两个指标。每个任务分别构建以下三份输入：

| 输入 | 怎么获得 | 回答的问题 |
| --- | --- | --- |
| `G(s)`：零延迟成功率 | 保持延迟为0，运行s=1～5 | 计算量改变后，策略本身有多大机会完成任务？ |
| `H_mode(D)`：相对延迟响应 | 固定s=5，扫描延迟，以零延迟成功率归一化 | 等待结果会损失多少任务成功率？ |
| `L_hardware(s)`：硬件时延 | 每个平台测量s=1～5的完整动作生成时间 | 该平台会给这个配置引入多长等待？ |

组合预测为：

$$
\widehat P_{h,m}(s)=\operatorname{clip}\!\left(G(s)\,H_m\!\left(d_m(L_h(s))\right),0,1\right).
$$

`d_m` 是延迟映射：fine保持输入毫秒数，coarse取整到控制周期。例如，某配置的零延迟成功率为0.8，硬件时延对应的相对延迟因子为0.75，则组合预测为0.6；这是说明公式的示例，不是实测结果。对s=1～5逐个计算后，选择预测成功率最大的整数s，并列时选择较小s。

论文把质量项写成 `acc_5 × g(alpha_Ada(s))`，其中 `alpha_Ada(s)=Tinf,Ada(s)/Tinf,Ada(5)`。**同一s在所有硬件上使用同一个质量项**；更换硬件时只替换送入延迟响应的 `L_hardware(s)`。[论文附录B.2](https://arxiv.org/html/2606.28529v3#A2.SS2)

```mermaid
flowchart LR
    accTitle: Predictive TISED 实验流程
    accDescr: 独立测量质量、延迟响应和硬件时延，组合并冻结预测，再进行硬件映射验证与选点比较。
    quality["零延迟质量 G(s)"] --> freeze["组合并冻结预测"]
    delay["延迟响应 H(D)"] --> freeze
    hardware["硬件时延 L_h(s)"] --> freeze
    freeze --> validation["运行硬件映射条件"]
    validation --> report["比较预测与选点结果"]
```

下面通过现有命令运行预测器。想了解拟合方法，可以查看[实现代码](../benchmarks/dynamic/kinetix/studies/analyze_latency_study.py)。

[拟合程序](../benchmarks/dynamic/kinetix/studies/fitting.py)按任务固定曲线类型，用成功次数和回合数做二项最大似然估计。先拟合零延迟质量，再把拟合得到的 `G(5)` 固定为 fine 延迟曲线的零点，保证 `H(0)=1`。

| 任务 | 零延迟质量 G | fine 延迟响应 H |
| --- | --- | --- |
| Grasp | 合并五档成功次数估计常数 | 带下限的递减 Logistic |
| Half-cheetah、Walker | 在 Ada 归一化时延上拟合三参数 Logistic | 线性 |

`coarse` 按控制周期查表，以实测零延迟成功率归一化。要沿用原四任务研究，将第 2 步的 `--levels` 和第 3 步的 `--tasks` 改为 `catapult,trampoline,mjc_half_cheetah,mjc_walker`。Catapult 和 Trampoline 同样采用 Logistic 质量曲线与线性延迟响应。已冻结的研究沿用原预测，新配置请使用新的输出目录。

[记录读取模块](../benchmarks/dynamic/kinetix/studies/records.py) 支持当前的嵌套 `options` 和旧版平铺清单。旧回合的 `flow_steps` 和 `inference_calls` 读入时映射为 `sampling_steps` 和 `chunk_count`。硬件 CSV 也接受旧列名 `flow_steps`。新版研究计划使用可读编号，旧实验可复用零延迟回合，需重新生成计划。复用按 checkpoint 路径、任务设置、实际延迟和 seed 覆盖核对。

## 时间与实验条件

两种模式都保持 `physics_dt=1/60 s`、`frame_skip=2`，每条控制指令33.333 ms；预测8条动作、执行4条后刷新。fine按原生物理槽混合新旧执行器指令，coarse按控制周期nearest-even取整。`native-blend`、`legacy-round`分别是兼容别名。完整公式见 [KINETIX延迟模式](../benchmarks/dynamic/kinetix/README.md#delay-mapping)。

本工作流使用9个fine校准延迟：0～66.667 ms，间隔8.333 ms；coarse使用0、33.333和66.667 ms。固定s=5进行延迟校准。新旧指令共用控制噪声，初始旧队列为零动作，碰撞、关节求解和终止检查保留原生物理网格。

默认硬件输入是 [四档延迟CSV](data/kinetix-hardware-latencies-20260811.csv)，包含 `local_ada`、`rtx3090`、`agx15`、`agx30`，每档必须完整包含s=1～5。该档案来自历史PyTorch eager FP16、同架构随机权重计时；在本页JAX FP32 policy上作为**硬件延迟场景重放**使用。若测量自己的平台，按相同CSV结构提供 `--hardware-profiles`，并记录模型、dtype、计时边界与硬件身份。分析器要求映射延迟落在本轮校准范围内。

<a id="环境与输入"></a>
## 1. 准备运行与分析环境

按 [KINETIX 环境说明](environment_setup.md#kinetix动态实验环境)准备三个任务的 RTC 权重，在 `.local/repro.json` 填写 `cases.kinetix.policy-dir`。启动器分别选择 JAX 运行环境和 CPU 分析环境。

```bash
./repro setup kinetix
./repro doctor kinetix
```

<a id="运行工作流"></a>
## 2. 测量零延迟质量 G(s)

先打印任务、关卡和时延计划。预检阶段无需启动 JAX 或模拟器。

```bash
./repro quality --levels grasp_easy,mjc_half_cheetah,mjc_walker \
  --sampling-steps 1,2,3,4,5 --episodes 1024 --seed 0 --gpus 0 \
  --output-dir runs/repro/quality --dry-run
```

随后执行质量扫描。每个任务独占一个子目录，保存完整s=1～5结果；这正是规划器读取的布局：

```bash
./repro quality --levels grasp_easy,mjc_half_cheetah,mjc_walker \
  --sampling-steps 1,2,3,4,5 --episodes 1024 --seed 0 --gpus 0 \
  --output-dir runs/repro/quality
```

三个任务共 3 × 5 × 1,024 = 15,360 个零延迟回合。检查每个任务目录中的 `case-manifest.json`、`episodes.jsonl` 和 `summary.md`。若 s=5 全部失败，先核对权重与任务绑定，再做延迟校准。

## 3. 生成固定实验计划

```bash
./repro predictor plan --quality-run runs/repro/quality \
  --tasks grasp_easy,mjc_half_cheetah,mjc_walker --episodes 1024 --start-seed 0 \
  --output-dir runs/repro/predictor
```

命令会生成 `study.json`，并打印计划执行的任务和回合数。确认设置后再继续；下一步开始运行时才会生成 `status.json`。

默认计划覆盖 15,360 个零延迟回合、24,576 个新增校准回合和 61,440 个硬件映射验证回合，共 101,376 个回合。校准复用 s=5 的零延迟结果，第 4 步的一致性复查另计。需要额外对比 `coarse` 时，在 `plan` 命令中加 `--include-coarse`。已有计划沿用创建时的模式和 seed 数。

## 4. 核对零延迟运行一致性

```bash
./repro predictor run --study-dir runs/repro/predictor --phase verification --gpus 0
```

该阶段在计划选定的延迟模式下，对 s=1～5 各复查两个已有 seed，核对原生配置、初态和执行结果。通过后，`status.json` 中verification阶段标为completed，质量数据可以用于后续校准。

## 5. 固定s=5，校准延迟响应

```bash
./repro predictor run --study-dir runs/repro/predictor --phase calibration --gpus 0
```

这个阶段扫描计划中的延迟网格，保留与质量扫描相同的seed集合。零延迟锚点直接复用质量数据。等待calibration标为completed后执行冻结；先完成校准、再拟合，便于区分数据采集问题和模型拟合问题。

## 6. 冻结预测，先看推荐的采样步数

```bash
./repro python core benchmarks/dynamic/kinetix/studies/analyze_latency_study.py freeze \
  --study-dir runs/repro/predictor
```

冻结会保存 `calibration/frozen-model.json`、`predictions.csv`、`cells.csv` 和 `report.md`。其中包含G/H模型、每个硬件条件的预测、绘图曲线以及校准数据的文件路径。此时尚未使用硬件映射验证结果。

下面的只读命令把 `predictions.csv` 的条件编号与计划关联，显示每个任务、模式和硬件的推荐s：

```bash
./repro python core - <<'PY'
import csv, json
from pathlib import Path
root = Path("runs/repro/predictor")
study = json.loads((root / "study.json").read_text())
conditions = {c["id"]: c for c in study["conditions"]}
groups = {}
with (root / "calibration/predictions.csv").open() as stream:
    for row in csv.DictReader(stream):
        c = conditions[row["condition_id"]]
        key = (c["task"], c["mode"], c["hardware"])
        groups.setdefault(key, []).append((float(row["predicted_success"]), c["sampling_steps"]))
print("task,mode,hardware,recommended_steps,predicted_success")
for key, rows in sorted(groups.items()):
    best = max(r[0] for r in rows)
    probability, steps = min((r for r in rows if abs(r[0] - best) < 1e-12), key=lambda r: r[1])
    print(",".join(map(str, (*key, steps, probability))))
PY
```

打开 `calibration/report.md` 查看拟合结果，再用上面的命令查看推荐步数。如果需要修改任务或校准数据，请使用新的输出目录重新运行。

## 7. 运行硬件映射验证

```bash
./repro predictor run --study-dir runs/repro/predictor --phase validation --gpus 0
```

这一步会按 CSV 中各硬件的延迟运行仿真，保存实际结果，稍后与已经保存的预测进行比较。

验证会尝试新的“采样步数＋延迟”组合，随机 seed 保持不变。报告会自动区分新结果和复用的校准结果。

## 8. 生成报告并解读四联图

```bash
./repro python core benchmarks/dynamic/kinetix/studies/analyze_latency_study.py report \
  --study-dir runs/repro/predictor --plots
```

先读 `analysis/report.md`，再看每个任务/模式的 `*-four-panel.png` 或PDF：

| 面板 | 横轴与内容 | 如何解读 |
| --- | --- | --- |
| 硬件时延 | s与各平台完整推理时延 | 计算预算如何变成等待时间 |
| 零延迟质量 | s与G(s) | 增加计算是否改善这个任务 |
| 固定policy延迟响应 | 延迟与s=5成功率/拟合曲线 | 这个任务对过时动作有多敏感 |
| 组合预测与实测 | s与各平台的预测曲线、实测点 | 预测是否选中了高成功率的工作点 |

`analysis/validation.csv` 提供可直接比较的结果：

| 字段 | 含义 |
| --- | --- |
| `predicted_best_integer` | 验证前预测选定的s |
| `observed_best_integers` | 实测成功率最高的整数s集合，保留并列 |
| `heldout_rmse` / `heldout_cells` | 排除校准重叠点后的预测误差与条件数 |
| `empirical_selection_gap` | 实测最优成功率减去预测选点的实测成功率；越小越好 |
| `calibration_overlap_cells` | 复用质量/校准结果的验证条件数 |

<a id="实验范围与任务选择"></a>
## 扩大规模与换用自己的硬件数据

要调整任务或样本量，在 `quality` 与 `predictor plan` 中配对修改 `--levels` 和 `--tasks`，保持 `--episodes` 和起始 seed 相同，并使用新输出目录。

自定义硬件档案通过plan的 `--hardware-profiles /path/to/profiles.csv` 指定。规划器读取 `profile_id,sampling_steps,latency_ms` 三列，并要求上述四个profile ID各包含s=1～5；额外来源列可保留。延迟单位为毫秒。更新档案后重新plan，使硬件数据进入固定来源记录。

<a id="输出与版本管理"></a>
## 输出、恢复与自动执行

| 路径 | 用途 |
| --- | --- |
| `study.json` / `profiles/` | 固定计划与硬件输入 |
| `status.json` | 阶段、job、GPU、PID与产物路径 |
| `executions/<task>/<job>/attempt-*/` | 每次执行的manifest、日志、回合与请求记录 |
| `calibration/frozen-model.json` | 验证前冻结的模型与预测 |
| `analysis/` | 误差、选点、成功率、图表与来源记录 |

```bash
./repro predictor status --study-dir runs/repro/predictor
```

中断后，重新执行原来的 `run --phase ...` 命令即可。已完成的 job 会跳过，未完成的 job 会从头重跑，并把新结果放到新的 attempt 目录中，保留之前的文件。需要复用另一组实验时，加上 `--reuse-study /path/to/previous-study`，并保留那个目录。

熟悉分阶段操作后，可让控制器按顺序完成verification、calibration、freeze、validation和report：

```bash
./repro predictor finish --study-dir runs/repro/predictor --gpus 0
```

`--gpus 0,1,2` 可分配多个空闲GPU，默认每个worker绑定16个CPU核，使用 `--cpus-per-worker` 调整。控制器等待指定GPU空闲后启动；长实验可在tmux中运行。每个job保持单环境步进。所有日志、模型、图表和报告保存在忽略的 `runs/`，稳定代码与操作文档由Git管理。
