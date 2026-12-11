# KINETIX 动态延迟评估

在仓内维护的 JAX Flow Policy 与 KINETIX / Jax2D 物理引擎上评估虚拟延迟与质量权衡（固定原生物理网格：`dt = 1/60 s`、`frame_skip = 2`、控制周期 `33.333 ms`、`H = 8`、`execute_horizon = 4`）。

## 粗/细粒度控制协议切换（`--mapping`）

协议核心实现位于 [protocol.py](../../../src/robotics_bench/kinetix/protocol.py)，通过 `--mapping {coarse,fine}` 直接切换：

- **`fine`（默认，原名 `native-blend`）**：保留精确连续延迟 `effective_ms = latency_ms`，按 `1/60 s` 物理 slot 计算旧动作占比并在已处理执行器命令空间混合 `old + (new - old) * (1 - w)`。
- **`coarse`（原名 `legacy-round`）**：将延迟四舍五入到整控制步 `round(latency_ms / 33.333) * 33.333 ms`，每控制步权重恒为全旧 `[1, 1]` 或全新 `[0, 0]`，全程走原生 `step_env` 不混合。

## 运行

在激活 KINETIX JAX Python 环境（Python 3.11+）后，通过纯命令行运行：

```bash
bash benchmarks/dynamic/kinetix/run.sh \
  --policy-dir /path/to/kinetix_policies \
  --levels car_launch \
  --flow-steps 1,2,3,4,5 \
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
