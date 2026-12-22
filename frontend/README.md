# Frontend Execution Animation

零依赖中英双语前端（HTML + CSS + ES Module），直接由仓内真实实验日志（`requests.jsonl`、`episodes.jsonl`、`paper-async.json`、`client-actions.jsonl`、`measurements.json`）与真实 H.264 录屏重建并同步播放：

- **静态（Static）**：
  - `Cosmos 量化`（`TurnOffSinkFaucet` / `CloseDrawer`：`BF16` vs `W8A8 T0` / `W4/W8 T3, T4` / `W4A4 T10`）
  - `Cosmos 异步跨度`（`OpenDrawer` / `TurnOffMicrowave`：`n' = 0..5`）
  - `Cosmos 跨硬件`（`TurnOffMicrowave`：`RTX 6000 Ada` / `AGX Thor` / `AGX Orin` × `BF16 / INT4 / NVFP4`）
  - `LingBot-VA 异步`（`adjust_bottle`：`Sync` vs `paper_async`）
- **动态（Dynamic）**：
  - [DynamicVLA＋DOM 正式实验](#dom-study)（跨场景进度、硬件时延档位、配对回放）
  - [DynamicVLA＋DOM-CR 顺序控制](#dom-cr)（A-last，1、2、5、10 步，1× 和 1.25× 初速度）
  - DynamicVLA＋DOM 流式控制（牛油果任务的 2 步与 10 步扩散、额外时延扫描）
  - `KINETIX`（`Walker` / `Trampoline` / `Grasp` / `Car Launch`：多步数与 `Ada` / `AGX 15W` / `AGX 30W` 对照）

## 生成本地数据并预览

`frontend/data/` 为可重建产物（已在 `.gitignore` 忽略），首次预览前从本地 `runs/` 生成即可：

```bash
python3 frontend/build_real_cases.py
python3 frontend/serve.py --port 8080
```

浏览器打开 `http://127.0.0.1:8080/`（右上角支持 **EN / 中文** 切换）。

<a id="dom-study"></a>
## DOM 正式实验 / DOM study dashboard

将[实验管理脚本](../benchmarks/dynamic/dynamicvla_dom/README.md#dom-study)创建的目录传给导入器。目录中应有 `study.json`。可以单独生成，也可以在 `build_real_cases.py` 之后追加。再次导入会替换“正式实验”标签，保留其他案例。

```bash
out=runs/dynamic/dynamicvla_dom/dom-cr-study
python3 frontend/build_dom_cr.py "$out"
python3 frontend/serve.py --port 8080
```

打开[正式实验页](http://127.0.0.1:8080/#dom-study)。实验进行中，可在另一个终端运行下方命令。导入器和页面各自每 10 秒检查更新。全部回合确认后导入器退出。中途按 Ctrl+C 会停止跟踪，仿真仍按原计划运行。

```bash
python3 frontend/build_dom_cr.py runs/dynamic/dynamicvla_dom/dom-cr-study --watch
```

- 总进度覆盖整个计划。用硬件档位和场景筛选表格。档位表示虚拟时钟重放的时延配置。异常批次单列，成功率按已确认回合计算。横线表示暂无样本。
- 点选两行的 A、B，再选配对回合。种子后的分数表示所选条件中有多少已确认。没有录像时仍能查看控制时间轴。浏览器缺少 H.264 解码器时，导入命令加 `--webm`，需要本地 FFmpeg。
- 两侧按仿真时间同步。虚拟模式的蓝条从请求观测延伸到计划释放时刻，实时模式按采样点映射生成至释放的墙钟区间。连线指向首次实际执行该动作块的控制步。斜线表示保持上一条指令。

Pass the directory containing `study.json` to the importer and open the [study tab](http://127.0.0.1:8080/#dom-study). Use `--watch` in a separate terminal to follow newly confirmed trials. Filter by hardware latency profile and scene, then select A and B for a shared scene and seed. The virtual timeline separates scheduled release from first use. Replay also works without video.

<a id="dom-cr"></a>
## DOM-CR 顺序控制

把同一批 [DOM 运行目录](../benchmarks/dynamic/dynamicvla_dom/README.md)放在一个目录下。在仓库根目录运行以下命令。只看 DOM-CR 时可以单独生成。也可以在 `build_real_cases.py` 之后执行，保留已有案例。

```bash
python3 frontend/build_dom_cr.py runs/dynamic/dynamicvla_dom/my-dom-cr
python3 frontend/serve.py --port 8080
```

打开 [DOM-CR 对照页](http://127.0.0.1:8080/#dom-cr)。若浏览器缺少 H.264 解码器，给生成命令加 `--webm`，由本地 FFmpeg 转为 VP9。

- 每组取原生顺序控制的已完成回合，采用 `1-1` 场景、每块 20 条动作和 40 ms 控制步。请在同一批中固定 checkpoint、设备和计时选项。流式、注入延迟与未完成回合不参与统计。
- “对比物速”按行对照两档初速度。“对照 10 步”以同一物速的 10 步为 A，点选 1、2、5 步作为 B。两段录像使用同一场景和种子，按仿真时间同步。没有配对录像时显示缺失状态。
- 矩阵统计该批全部回合。每格分数是成功数 / 完成数，缺失数据用横线表示。完整矩阵要求 10 个场景、每场景 5 个配对种子、每个种子覆盖 8 组，其余标为试跑。
- 整块生成和缓存取动作分别使用客户端 `refill` 和 `cache_pop` 的墙钟均值。单动作摊销按两类调用次数加权。名义块周期为整块生成均值加 20 × 40 ms。时间轴按相邻观测的墙钟采样点将生成区间映射到仿真时间，斜线表示保持上一条指令，场景仍在运动。
