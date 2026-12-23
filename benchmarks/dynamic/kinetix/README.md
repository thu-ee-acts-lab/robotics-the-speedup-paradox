# KINETIX 动态延迟评估

在仓内维护的 JAX Flow Policy 与 KINETIX / Jax2D 物理引擎上评估虚拟延迟与质量权衡（固定原生物理网格：`dt = 1/60 s`、`frame_skip = 2`、控制周期 `33.333 ms`、`H = 8`、`execute_horizon = 4`）。

只测时延时，使用本 case 的 [profile_latency.py](profile_latency.py)。[免权重计时指南](../../inference/latency.md)列出输入、命令和结果格式。

<a id="delay-mapping"></a>

## 粗/细粒度控制协议切换（`--mapping`）

协议核心实现位于 [protocol.py](../../../src/robotics_bench/dynamic/kinetix/protocol.py)，通过 `--mapping {coarse,fine}` 直接切换：

- **`fine`（默认，原名 `native-blend`）**：保留精确连续延迟 `effective_ms = latency_ms`，按 `1/60 s` 物理 slot 计算旧动作占比并在已处理执行器命令空间混合 `old + (new - old) * (1 - w)`。
- **`coarse`（原名 `legacy-round`）**：将延迟取整到最近控制步，恰好居中时取偶数。公式为 `round(latency_ms / 33.333) * 33.333 ms`，每控制步权重恒为全旧 `[1, 1]` 或全新 `[0, 0]`，全程走原生 `step_env` 不混合。

## 运行

[Runtime setup](../../../docs/environment_setup.en.md) · [Reproduction guide](../../../docs/reproduce.md)

```bash
./repro doctor kinetix
```

```bash
./repro run kinetix \
  --levels car_launch \
  --sampling-steps 1,2,3,4,5 \
  --latencies-ms 0,20,40 \
  --mapping fine \
  --episodes 16 \
  --seed 0 \
  --gpu 0 \
  --output-dir runs/dynamic/kinetix/demo
```

- 仅查看计划：`--dry-run`（可省略 `--gpu` / `--cpu`）。
- 切换粗粒度协议：`--mapping coarse`。
- 使用硬件延迟档案 CSV 替代固定延迟：`--latency-profile <csv>`（历史硬件延迟档案见 [kinetix-hardware-latencies.md](../../../docs/kinetix-hardware-latencies.md)）。
- 论文 §4.5 批处理扫描与校准/留出验证脚本位于 `studies/`（详见 [kinetix-latency-study.md](../../../docs/kinetix-latency-study.md)）。

## 输出

`case-manifest.json`、`episodes.jsonl`、`requests.jsonl`、`summary.json`、`summary.md`、`run.log`（及可选 `videos/`）。

## 研究脚本

采样步数 s 对应 `--sampling-steps`，旧参数 `--flow-steps` 仍可用。每回合的 `chunk_count` 表示论文的动作块数量 N。硬件档案用于延迟重放，单次运行的 CSV 只包含一个硬件档位，每个 s 一行。

| 职责 | 模块 |
| --- | --- |
| 零延迟扫描和配对统计 | [flow_quality.py](studies/flow_quality.py)、[quality.py](studies/quality.py)、[analyze_flow_quality.py](studies/analyze_flow_quality.py) |
| 计划、执行与恢复 | [latency_study.py](studies/latency_study.py)、[design.py](studies/design.py)、[orchestration.py](studies/orchestration.py) |
| 读取回合、配对 seed 和复用等价条件 | [records.py](studies/records.py) |
| 冻结预测、拟合与验证 | [analyze_latency_study.py](studies/analyze_latency_study.py)、[fitting.py](studies/fitting.py)、[validation.py](studies/validation.py) |
| 表格与图 | [reporting.py](studies/reporting.py)、[plotting.py](studies/plotting.py) |
