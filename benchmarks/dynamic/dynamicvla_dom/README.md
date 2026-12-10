# DynamicVLA + DOM

在 Isaac Sim / DOM 动态物体操作任务上以双进程离线运行 DynamicVLA（支持 `--streaming` 原生流式模式）。

## 运行

通过纯命令行显式传入模型 Python、仿真 Python（Isaac Sim `python.sh`）及本地资产路径：

```bash
bash benchmarks/dynamic/dynamicvla_dom/run.sh \
  --model-python /path/to/dynamicvla-env/bin/python \
  --sim-python /path/to/isaacsim/python.sh \
  --checkpoint /path/to/dynamicvla_checkpoint \
  --scene-dir /path/to/dom_scenes \
  --object-dir /path/to/dom_objects \
  --env-cfg /path/to/env_cfg.yaml \
  --franka-usd /path/to/franka.usd \
  --episodes 1 \
  --seed 42 \
  --model-gpu 0 \
  --sim-gpu 1 \
  --output-dir runs/dynamic/dynamicvla_dom/demo
```

- 仅检查路径并打印启动命令：`--dry-run`。
- 启用流式推理：`--streaming`。
- 常用参数：`--num-steps`、`--rotation {euler,rotvec,quat}`、`--no-record-video`、`--timeout`。

## 输出

`case-manifest.json`、`episodes.jsonl`、`summary.json`、`summary.md`、`model.log`、`sim.log`。
