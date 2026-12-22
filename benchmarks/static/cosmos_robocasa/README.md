# Cosmos-Policy + RoboCasa

在 RoboCasa 厨房任务上运行 Cosmos-Policy（`H=32`，三相机，支持 `sync`、`paper_async` 和 `--reference-run` 初态核对）。

只测时延时，使用本 case 的 [profile_latency.py](profile_latency.py)。[免权重计时指南](../../inference/latency.md)列出输入、命令和结果格式。

## 运行

在激活 Cosmos/RoboCasa（robosuite 1.5.1）环境后，通过命令行传入资源路径：

```bash
bash benchmarks/static/cosmos_robocasa/run.sh \
  --cosmos-source /path/to/cosmos-policy \
  --robocasa-source /path/to/robocasa \
  --checkpoint /path/to/Cosmos-Policy-RoboCasa-Predict2-2B \
  --vae-checkpoint /path/to/tokenizer.pth \
  --controller-config /path/to/controller_config.pkl \
  --task TurnOffMicrowave \
  --episodes 1 \
  --gpu 0 \
  --output-dir runs/static/cosmos_robocasa/demo
```

- `--checkpoint` 可直接传模型目录（自动解析 `*.pt`、`*dataset_statistics.json`、`*t5_embeddings.pkl`），也可通过 `--dataset-stats` / `--text-embeddings` 单独覆盖。

- 仅查看运行计划：加 `--dry-run`（可省略 `--gpu`）。
- 论文异步调度：加 `--overlap-actions 8`（自动切换为 `--schedule paper_async`）。
- 加 `--reference-run <completed_run_dir>` 后，首次推理前核对任务、初态编号、种子、布局、风格和语言，并直接比较 `state.npy` 中的物理状态和 `model.xml` 场景。
- 场景参数：`--layout-id`（默认 `1`）、`--style-id`（默认 `1`）。

## 输出

`case-manifest.json`、`paper-async.json`、`initializations/`、`episodes.jsonl`、`requests.jsonl`、`eval_results.json`、`coverage.json`、`episode-summary.{json,md}`、`run.log`。
