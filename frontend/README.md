# Frontend Execution Animation

零依赖中英双语前端（HTML + CSS + ES Module），直接由仓内真实实验日志（`requests.jsonl`、`episodes.jsonl`、`paper-async.json`、`client-actions.jsonl`、`measurements.json`）与真实 H.264 录屏重建并同步播放：

- **静态（Static）**：
  - `Cosmos 量化`（`TurnOffSinkFaucet` / `CloseDrawer`：`BF16` vs `W8A8 T0` / `W4/W8 T3, T4` / `W4A4 T10`）
  - `Cosmos 异步跨度`（`OpenDrawer` / `TurnOffMicrowave`：`n' = 0..5`）
  - `Cosmos 跨硬件`（`TurnOffMicrowave`：`RTX 6000 Ada` / `AGX Thor` / `AGX Orin` × `BF16 / INT4 / NVFP4`）
  - `LingBot-VA 异步`（`adjust_bottle`：`Sync` vs `paper_async`）
- **动态（Dynamic）**：
  - `DynamicVLA＋DOM`（`place_avocado`：2 步 vs 10 步扩散，以及多档实测延迟扫描）
  - `KINETIX`（`Walker` / `Trampoline` / `Grasp` / `Car Launch`：多步数与 `Ada` / `AGX 15W` / `AGX 30W` 对照）

## 生成本地数据并预览

`frontend/data/` 为可重建产物（已在 `.gitignore` 忽略），首次预览前从本地 `runs/` 生成即可：

```bash
python3 frontend/build_real_cases.py
python3 frontend/serve.py --port 8080
```

浏览器打开 `http://127.0.0.1:8080/`（右上角支持 **EN / 中文** 切换）。
