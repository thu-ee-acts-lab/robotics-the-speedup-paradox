# 环境配置与首次运行

[English](environment_setup.en.md) · [实验上手指南](hands-on.md) · [§4.5 预测器](kinetix-latency-study.md) · [项目首页](../README.zh-CN.md)

从仓库根目录使用[统一复现入口](../environments/README.md)。本页说明各 case 的模拟器依赖与资源准备。先选一个 case 完成预检，再扩大实验。

<a id="1-cpu工具环境"></a>
## 1. CPU工具与分析环境

先安装 [Python 与 uv](../environments/README.md#1-bootstrap-on-linux-x86-64)。公共 CPU 环境包含统计、绘图和资源准备工具。以下检查使用合成数据。

```bash
./repro setup
./repro doctor
./repro smoke
```

首次使用时创建[本地配置](../environments/local.example.json)，在 `.local/repro.json` 填写所选 case 的路径。命令行传入的路径优先。容器内运行时填写容器可见的路径。

```bash
./repro init
```

<a id="2-为每个case配置独立gpu环境"></a>
## 2. 选择运行环境

| 实验 | 运行环境 | 本地配置 |
| --- | --- | --- |
| KINETIX | JAX / Flax | `cases.kinetix.policy-dir` |
| Cosmos + LIBERO | Cosmos + robosuite 1.4.0 | `cases.cosmos_libero` |
| Cosmos + RoboCasa | Cosmos + robosuite 1.5.1 | `cases.cosmos_robocasa` |
| π0.5 + LIBERO | VLASH / LeRobot | `python.pi05_libero`, `cases.pi05_libero` |
| LingBot + RoboTwin | LingBot + SAPIEN / cuRobo | `python.lingbot`, `python.robotwin`, `cases.lingbot_robotwin` |
| DynamicVLA + DOM | PyTorch + Isaac Sim | `python.isaac`, `cases.dynamicvla_dom` |

下表为已有静态实验使用的组合；安装时结合上游配方，并检查当前机器实际解析出的版本。

| 依赖 | π0.5＋LIBERO | Cosmos＋LIBERO | Cosmos＋RoboCasa |
| --- | --- | --- | --- |
| Python | 3.10 | 3.10 | 3.10 |
| PyTorch | 2.7.1+cu126 | 2.7.0+cu128 | 2.7.0+cu128 |
| NumPy | 1.26.4 | 2.2.6 | 2.2.6 |
| MuJoCo | 3.8.0 | 3.2.6 | 3.2.6 |
| robosuite | 1.4.0 | 1.4.0 | 1.5.1 |
| 其他依赖 | LeRobot 0.4.1、Transformers 4.53.3 | LIBERO 0.1.1、Transformer Engine、NATTEN | RoboCasa fork、Transformer Engine、NATTEN |

已有Cosmos环境在RTX 6000 Ada上使用Transformer Engine `2.2+cu128.torch27` 和NATTEN `0.21.0+cu128.torch27`。编译扩展需匹配Torch/CUDA；整数算子另需CUDA开发工具链，目标架构配置见 [算子说明](../src/robotics_kernels/README.md)。LIBERO与RoboCasa分别安装。

复用已有 Conda 或 venv 时，在 [`python` 配置](../environments/README.md#reuse-a-conda-or-venv-interpreter)填写解释器路径。启动器保留原环境。

<a id="kinetix动态实验环境"></a>
## 3. KINETIX：安装、绑定与验证

GPU 运行栈使用 JAX 0.4.35、jaxlib 0.4.34、Flax 0.10.2 和 CUDA 12 插件。纯 CPU 运行见[示例](../environments/README.md#2-try-a-model-on-cpu)。

```bash
./repro setup kinetix
./repro doctor kinetix
```

### 准备checkpoint

把可信的 [RTC 权重](https://github.com/Physical-Intelligence/real-time-chunking-kinetix)目录填入 `cases.kinetix.policy-dir`。如需使用 Google Cloud CLI 下载到默认目录，前三个关卡供 §4.5 使用，完整列表覆盖 §4.3 与 §4.5。

```bash
mkdir -p ~/.cache/robotics/rtc-policies
for task in grasp_easy mjc_half_cheetah mjc_walker car_launch catapult catcher_v3 hard_lunar_lander; do
  gcloud storage cp "gs://rtc-assets/bc/24/policies/worlds_l_${task}.pkl" \
    ~/.cache/robotics/rtc-policies/
done
```

### 单回合预检

正式执行时把 `--dry-run` 替换为 `--gpu 0 --validate-native`。先检查 `summary.md` 和 `episodes.jsonl`，再运行[预测器研究](kinetix-latency-study.md)。

```bash
./repro run kinetix --levels grasp_easy --sampling-steps 5 --latencies-ms 0 \
  --episodes 1 --seed 0 --output-dir runs/setup/kinetix --dry-run
```

## 4. Cosmos：模型栈与模拟器资产

### 构建上游容器

下面采用NVIDIA的 [Docker配置](https://github.com/NVlabs/cosmos-policy/blob/main/SETUP.md)、[LIBERO安装](https://github.com/NVlabs/cosmos-policy/blob/main/LIBERO.md) 与 [RoboCasa安装](https://github.com/NVlabs/cosmos-policy/blob/main/ROBOCASA.md)。宿主机先安装Docker和NVIDIA Container Toolkit；镜像包含CUDA开发工具、EGL库、FFmpeg和 `uv`。

```bash
mkdir -p .local/external
git clone https://github.com/NVlabs/cosmos-policy.git .local/external/cosmos-policy
docker build -t robotics-cosmos .local/external/cosmos-policy/docker
```

选择一张空闲 GPU。容器内使用编号 0，独立卷将容器解释器与宿主环境分开。其余 Cosmos 步骤在容器内执行。

```bash
docker run --rm -it --gpus device=0 --ipc=host \
  -v "$PWD:/workspace/robotics" -v "$HOME/.cache:/root/.cache" \
  -v robotics-cosmos-envs:/workspace/robotics/.local/repro \
  -w /workspace/robotics --entrypoint bash robotics-cosmos
```

### LIBERO资源与首次运行

核对 `cases.cosmos_libero.cosmos-source` 指向的源码。找到 LIBERO 安装目录中同时包含 `bddl_files/` 和 `init_files/` 的路径。

```bash
./repro setup cosmos_libero
./repro doctor cosmos_libero
./repro python cosmos_libero -c 'from importlib.util import find_spec; print(find_spec("libero").origin)'
```

根据上一步返回的路径准备资源。在 `cases.cosmos_libero.resources` 保留生成的报告路径。

```bash
./repro prepare --case cosmos_libero --libero-root /path/to/libero/libero
```

```bash
./repro run cosmos_libero --suite libero_object --task-ids 0 --episodes 1 \
  --output-dir runs/setup/cosmos-libero --dry-run
```

### RoboCasa资源与首次运行

先准备对应版本的厨房模拟器。启动器为该 case 使用独立的 Cosmos 环境和 robosuite 1.5.1。

```bash
git clone https://github.com/moojink/robocasa-cosmos-policy.git .local/external/robocasa-cosmos-policy
git -C .local/external/robocasa-cosmos-policy checkout edd9a328b3ec98050f42d194c1419307a79c4d87
./repro setup cosmos_robocasa
```

厨房资产和模型资源需要分别准备。在 `cases.cosmos_robocasa.controller-config` 指定 Cosmos 控制器文件。训练轨迹按需下载。

```bash
./repro python cosmos_robocasa .local/external/robocasa-cosmos-policy/robocasa/scripts/download_kitchen_assets.py
./repro python cosmos_robocasa .local/external/robocasa-cosmos-policy/robocasa/scripts/setup_macros.py
./repro prepare --case cosmos_robocasa
```

```bash
./repro doctor cosmos_robocasa
./repro run cosmos_robocasa --task TurnOffMicrowave --episodes 1 \
  --output-dir runs/setup/cosmos-robocasa --dry-run
```

两种 Cosmos 配置均可将 `--dry-run` 换成 `--gpu 0` 运行一回合。核对 `coverage.json` 后开始[配对实验](reproduce.md#robocasa)。

<a id="4-绑定运行路径"></a>
## 5. 绑定其他模型／模拟器栈

### π0.5＋LIBERO

先按 [case兼容性要求](../benchmarks/static/pi05_libero/README.md) 准备 [VLASH模拟评测器](https://github.com/mit-han-lab/vlash/tree/sim/libero) 及其LIBERO/LeRobot环境。该入口使用原生LeRobot π0.5 LIBERO checkpoint；evaluator需要提供 `runtime_stack=lerobot`、历史观测延迟及预检检查的参数，迁移机器时保留对应兼容改动。

在本地配置中填写 `python.pi05_libero` 和 `cases.pi05_libero.sim-source`。

```bash
./repro doctor pi05_libero
./repro prepare --case pi05_libero --libero-root /path/to/libero/libero
```

```bash
./repro run pi05_libero --suite libero_object --episodes 1 --batch-size 1 \
  --output-dir runs/setup/pi05 --dry-run
```

### LingBot＋RoboTwin

按 [LingBot模型安装](https://github.com/Robbyant/lingbot-va#installation) 和 [RoboTwin安装](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) 配置两个环境。已检查的模型栈为Python 3.10.16、Torch 2.9.0+cu126、Diffusers 0.36.0、Transformers 5.0.0和FlashAttention 2.8.3；仿真栈为SAPIEN 3.0.0b1、mplib 0.2.1、cuRobo与Vulkan。准备 [RoboTwin posttrain checkpoint](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin) 的 `transformer/`、`text_encoder/`、`vae/`、`tokenizer/`，以及RoboTwin的objects、aloha-agilex和background-texture资产。

在配置中填写 `python.lingbot`、`python.robotwin` 和 `cases.lingbot_robotwin` 下的三个路径。

```bash
./repro doctor lingbot_robotwin
./repro run lingbot_robotwin --task adjust_bottle --episodes 1 --env-seed 10000 \
  --output-dir runs/setup/lingbot --dry-run
```

<a id="dynamicvladom"></a>
### DynamicVLA＋DOM

依据 [仓内DOM接入版本](../benchmarks/dynamic/dynamicvla_dom/README.md#environments-and-resources)，按 [Isaac Sim安装指南](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/index.html) 安装兼容Isaac Sim 4.5的环境。通过 [上游资源列表](https://github.com/hzxie/DynamicVLA) 准备 [DynamicVLA DOM checkpoint](https://huggingface.co/hzxie/dynamic-vla-DOM)、tokenizer/backbone缓存、DOM测试JSON、场景、物体与Franka USD依赖。主线adapter采用已记录的4.5运行栈；上游安装说明升级时，按本仓adapter选择SDK版本。

在 Isaac 环境中安装模拟器附加依赖。将启动脚本填入 `python.isaac`，并配置 `cases.dynamicvla_dom`。

```bash
./repro setup dynamicvla_dom
/path/to/isaacsim/python.sh -m pip install -r benchmarks/dynamic/dynamicvla_dom/requirements-simulator.txt
./repro doctor dynamicvla_dom
```

```bash
./repro run dynamicvla_dom --env-cfg /path/to/scene.json --streaming \
  --episodes 1 --seed 42 --output-dir runs/setup/dom --dry-run
```

<a id="3-准备模型任务与资产"></a>
## 6. 资源位置与输出文件

| 内容 | 位置／准备方式 |
| --- | --- |
| π0.5/Cosmos policy、tokenizer、VAE、统计量与T5 | 资源工具，默认 `~/.cache/robotics/hub/` |
| 可选训练／校准轨迹 | 资源工具添加 `--with-dataset` |
| LIBERO任务定义／初态 | 兼容安装包，通过 `--libero-root` 指定 |
| LIBERO网格与纹理 | `~/.cache/libero/assets/` |
| RoboCasa厨房资产 | 兼容fork的 `robocasa/models/assets/` |
| 资源参数 | `~/.cache/robotics/reports/<case>.resources.json` |
| 实验结果 | 显式的新 `--output-dir`，通常放在 `runs/` 下 |

使用 `./repro prepare --root` 指定缓存，或用 `--reuse` 复用已有资源。移动[资源报告](../tools/RESOURCE_PREPARATION.md)后更新对应 case 的 `resources` 路径。

<a id="6-日志视频与结果"></a>
### 日志、视频与汇总

默认关闭录像。[录像示例](reproduce.md#video)使用独立目录。静态任务查看 `episode-summary.md`，动态任务查看 `summary.md`。

<a id="5-预检并启动"></a>
## 7. 检查点与常见问题

1. **导入：** 选定解释器能加载框架和模拟器依赖。
2. **预检：** `--dry-run` 解析模型、源码、任务和资产路径。
3. **单回合：** 同一命令去掉 `--dry-run`，选择空闲GPU运行。检查完成状态、初始观测、请求与汇总后再扩大规模。

| 现象 | 下一步 |
| --- | --- |
| JAX只列出CPU | 检查KINETIX环境中的NVIDIA驱动和CUDA 12 JAX插件 |
| `SingleArmEnv` 导入错误 | 使用LIBERO的robosuite 1.4.0环境，而非RoboCasa环境 |
| checkpoint／T5／tokenizer缺失 | 准备或显式复用与case匹配的资源 |
| 新机器拒绝evaluator／源码接口 | 安装兼容版本及改动，再执行预检 |
| RoboCasa资产缺失或采样失败 | 检查所选fork的厨房设施、纹理及Objaverse解压内容 |
| reference初态不同 | 核对任务、layout/style、seed和资产，查看 `initializations/` |
| CUDA扩展编译失败 | 匹配CUDA工具链、Torch与目标GPU架构，参照算子指南 |
| EGL／视频失败 | 检查case环境的设备选择、EGL库、imageio和FFmpeg |
| `XML_SetReparseDeferralEnabled` 导入错误 | 在分析环境安装匹配的Python/libexpat |
| 输出目录已存在 | 选新目录；预测器托管实验按study命令恢复 |
