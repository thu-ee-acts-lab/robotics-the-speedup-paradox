# Cosmos-Policy + LIBERO

在 LIBERO 套件上运行 Cosmos-Policy（`H=16`，支持 `sync`、`paper_async` 及 BF16/整数优化）。

## 运行

在激活 Cosmos/LIBERO Python 环境后，通过命令行传入资源路径：

```bash
bash benchmarks/static/cosmos_libero/run.sh \
  --cosmos-source /path/to/cosmos-policy \
  --checkpoint /path/to/cosmos_libero.pt \
  --dataset-stats /path/to/dataset_statistics.json \
  --text-embeddings /path/to/text_embeddings.pkl \
  --vae-checkpoint /path/to/wan_vae.pt \
  --libero-config-dir /path/to/libero_config \
  --suite libero_object \
  --episodes 1 \
  --gpu 0 \
  --output-dir runs/static/cosmos_libero/demo
```

- 仅查看运行计划：加 `--dry-run`（可省略 `--gpu`）。
- 论文异步调度：加 `--overlap-actions 8`（自动切换为 `--schedule paper_async`）。
- 优化与量化选项：支持 `--model-runtime {owned,native}`、`--precision`、`--enable` 等（见 [量化指南](../../../docs/cosmos-quantization.md)）。
- 同步量化对比 pilot：见 `evaluate_pilot.py`。

## 输出

`case-manifest.json`、`paper-async.json`、`episodes.jsonl`、`requests.jsonl`、`eval_results.json`、`coverage.json`、`episode-summary.{json,md}`、`run.log`。
