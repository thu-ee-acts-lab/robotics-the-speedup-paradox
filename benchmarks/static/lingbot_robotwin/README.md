# LingBot-VA + RoboTwin

在 RoboTwin（aloha-agilex）任务上运行 LingBot-VA（支持 `sync` 与完整 KV/VAE 观测历史延迟的 `paper_async`）。

只测时延时，使用本 case 的 [profile_latency.py](profile_latency.py)。[免权重计时指南](../../inference/latency.md)列出输入、命令和结果格式。

## 运行

在激活 RoboTwin 仿真环境后，通过命令行传入本地源码、checkpoint 和独立模型 Python 路径：

```bash
bash benchmarks/static/lingbot_robotwin/run.sh \
  --lingbot-source /path/to/lingbot-va \
  --robotwin-source /path/to/RoboTwin \
  --checkpoint /path/to/lingbot_checkpoint \
  --model-python /path/to/lingbot-env/bin/python \
  --task adjust_bottle \
  --task-config demo_clean \
  --episodes 1 \
  --gpu 0 \
  --output-dir runs/static/lingbot_robotwin/demo
```

- 仅查看运行计划：加 `--dry-run`（可省略 `--gpu`）。
- 论文异步调度：加 `--overlap-actions 4`（范围 `0..16`，自动切换为 `--schedule paper_async`）。
- 常用参数：`--seed`（模型种子，默认 `0`）、`--env-seed`（RoboTwin 起始种子，默认 `10000`）、`--no-cpu-offload`、`--startup-timeout`。
- 辅助工具：KV 读窗口选择器见 [KV_READ_WINDOW.md](KV_READ_WINDOW.md)，报告汇总脚本见 `score_reports.py`。

## 输出

`case-manifest.json`、`paper-async.json`、`episodes.jsonl`、`requests.jsonl`、`eval_results.json`、`coverage.json`、`episode-summary.{json,md}`、`run.log`、`server.log`。
