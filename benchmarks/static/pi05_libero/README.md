# π0.5 + LIBERO

在 LIBERO 套件上通过外部 evaluator 桥接运行 LeRobot π0.5（支持 `sync`、`paper_async` 及仓内 `owned` / `native` 运行时）。

[独立前向计时](profile_latency.py)使用已准备好的设备端输入和随机权重。参数及示例见[计时指南](../../inference/latency.md)。

## 运行

[Runtime setup](../../../docs/environment_setup.en.md) · [Reproduction guide](../../../docs/reproduce.md)

```bash
./repro doctor pi05_libero
```

```bash
./repro run pi05_libero \
  --suite libero_object \
  --episodes 1 \
  --gpu 0 \
  --output-dir runs/static/pi05_libero/demo
```

- `--libero-config-dir` 默认 `~/.libero`，可按需覆盖。

- 仅查看运行计划：加 `--dry-run`（可省略 `--gpu`）。
- 论文异步调度：加 `--overlap-actions 2`（自动切换为 `--schedule paper_async`）。
- 运行时与优化：`--model-runtime {owned,native}`、`--precision`、`--enable`、`--compile-model` / `--no-compile-model`。

## 输出

`case-manifest.json`、`paper-async.json` 以及外部 evaluator 写入的 `eval_results.json` 等产物。
