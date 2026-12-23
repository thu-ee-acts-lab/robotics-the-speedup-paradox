# Environment setup and first run

[中文](environment_setup.md) · [Hands-on experiments](hands-on.en.md) · [§4.5 predictor](kinetix-latency-study.en.md) · [Project overview](../README.md)

Run `./repro` from the repository root. It selects the interpreter for each case, so you can work in one shell. Complete the setup for the case you want to run, then follow the [reproduction guide](reproduce.md).

<a id="1-cpu-environment"></a>
## 1. CPU tools and analysis environment

### Bootstrap on Linux x86-64

If Python 3.10+ and `uv` are already on your path, go straight to `./repro setup`. Otherwise, create the [Conda environment](../environment.yml).

```bash
conda env create --solver libmamba -f environment.yml
conda activate robotics-repro
```

With an existing Python installation you can also install uv directly.

```bash
python3 -m pip install uv==0.9.30
```

Install and check the shared CPU tools. The smoke test uses synthetic data and needs no GPU or checkpoint. Managed runtimes live in `.local/repro/`. Use `./repro setup --offline` to reuse cached packages.

```bash
./repro setup
./repro doctor
./repro smoke
```

Run `init` once to copy the [settings template](../environments/local.example.json) to `.local/repro.json`. The file stays local. Existing settings are preserved.

```bash
./repro init
```

<a id="2-separate-gpu-environments"></a>
## 2. Choose a runtime

Edit only the entries for your case. The `python` section maps runtime names to executables. The `cases` section holds local resource paths. Relative paths start at the repository root. Use paths visible to the process, including inside containers. Explicit CLI paths take precedence. To select another file, put `--config path/to/file.json` before the command.

| Case | Runtime | Local bindings |
| --- | --- | --- |
| KINETIX | JAX / Flax | `cases.kinetix.policy-dir` |
| Cosmos + LIBERO | Cosmos + robosuite 1.4.0 | `cases.cosmos_libero` |
| Cosmos + RoboCasa | Cosmos + robosuite 1.5.1 | `cases.cosmos_robocasa` |
| π0.5 + LIBERO | VLASH / LeRobot | `python.pi05_libero`, `cases.pi05_libero` |
| LingBot + RoboTwin | LingBot + SAPIEN / cuRobo | `python.lingbot`, `python.robotwin`, `cases.lingbot_robotwin` |
| DynamicVLA + DOM | PyTorch + Isaac Sim | `python.isaac`, `cases.dynamicvla_dom` |

The following combinations were used for existing static runs; use the upstream install recipe and verify its resolved versions on your machine.

| Dependency | PI0.5 + LIBERO | Cosmos + LIBERO | Cosmos + RoboCasa |
| --- | --- | --- | --- |
| Python | 3.10 | 3.10 | 3.10 |
| PyTorch | 2.7.1+cu126 | 2.7.0+cu128 | 2.7.0+cu128 |
| NumPy | 1.26.4 | 2.2.6 | 2.2.6 |
| MuJoCo | 3.8.0 | 3.2.6 | 3.2.6 |
| robosuite | 1.4.0 | 1.4.0 | 1.5.1 |
| Additional dependencies | LeRobot 0.4.1, Transformers 4.53.3 | LIBERO 0.1.1, Transformer Engine, NATTEN | RoboCasa fork, Transformer Engine, NATTEN |

The validated Cosmos extensions were Transformer Engine `2.2+cu128.torch27` and NATTEN `0.21.0+cu128.torch27` on RTX 6000 Ada. Match compiled extensions to Torch/CUDA. Integer operators additionally need a CUDA development toolkit; [operator setup](../src/robotics_kernels/README.md) describes architecture selection. Keep LIBERO and RoboCasa environments separate.

### Reuse a Conda or venv interpreter

Set the executable under `python` to reuse an existing environment. Setup leaves explicitly bound interpreters unchanged. For example, add this entry to the `python` object for a local KINETIX installation.

```json
{"kinetix": "/path/to/conda/envs/kinetix/bin/python"}
```

Other interpreter keys include `core`, `kinetix-cpu`, `cosmos_libero`, `cosmos_robocasa`, `pi05_libero`, `dynamicvla`, `isaac`, `lingbot`, `robotwin` and [`inference`](#additional-scripts).

Package pins cover [CPU tools](../environments/core.lock), [KINETIX CPU](../environments/kinetix-cpu.lock), [KINETIX CUDA](../environments/kinetix.lock) and [DynamicVLA](../environments/dynamicvla.lock). The CUDA lock extends the CPU lock. Record the driver, SDK and external source revisions separately.

<a id="kinetix-dynamic-case"></a>
## 3. KINETIX: install, bind and validate

The GPU runtime uses JAX 0.4.35, jaxlib 0.4.34, Flax 0.10.2 and the CUDA 12 plugin. For a CPU check, skip the GPU setup and use the [CPU example](#try-kinetix-on-cpu).

```bash
./repro setup kinetix
./repro doctor kinetix
```

### Try KINETIX on CPU

Check the JAX forward pass with random weights before downloading a trained policy.

```bash
./repro setup kinetix-cpu
./repro doctor kinetix-cpu
```

```bash
./repro study run hardware_latency --select case=kinetix --cpu --profile-id cpu_check
```

### Prepare checkpoints

Set `cases.kinetix.policy-dir` to your trusted [RTC policies](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) directory. To populate the default directory with Google Cloud CLI, fetch the first three levels for §4.5 or the full list for both §4.3 and §4.5.

```bash
mkdir -p ~/.cache/robotics/rtc-policies
for task in grasp_easy mjc_half_cheetah mjc_walker car_launch catapult catcher_v3 hard_lunar_lander; do
  gcloud storage cp "gs://rtc-assets/bc/24/policies/worlds_l_${task}.pkl" \
    ~/.cache/robotics/rtc-policies/
done
```

### Check one episode

Replace `--dry-run` with `--gpu 0 --validate-native` or `--cpu` to execute with the trained policy. Read `summary.md` and `episodes.jsonl` before the [predictor study](kinetix-latency-study.en.md).

```bash
./repro run kinetix --levels grasp_easy --sampling-steps 5 --latencies-ms 0 \
  --episodes 1 --seed 0 --output-dir runs/setup/kinetix --dry-run
```

## 4. Cosmos: model stack and simulator assets

### Build the upstream container

The commands follow NVIDIA's [Docker setup](https://github.com/NVlabs/cosmos-policy/blob/main/SETUP.md), [LIBERO setup](https://github.com/NVlabs/cosmos-policy/blob/main/LIBERO.md) and [RoboCasa setup](https://github.com/NVlabs/cosmos-policy/blob/main/ROBOCASA.md). Install Docker and the NVIDIA Container Toolkit on the host first. The image includes CUDA development tools, EGL libraries, FFmpeg and `uv`.

```bash
mkdir -p .local/external
git clone https://github.com/NVlabs/cosmos-policy.git .local/external/cosmos-policy
docker build -t robotics-cosmos .local/external/cosmos-policy/docker
```

Select an idle host GPU. The container sees it as GPU 0. A named volume keeps container interpreters separate from host environments. Run the remaining Cosmos steps inside the container.

```bash
docker run --rm -it --gpus device=0 --ipc=host \
  -v "$PWD:/workspace/robotics" -v "$HOME/.cache:/root/.cache" \
  -v robotics-cosmos-envs:/workspace/robotics/.local/repro \
  -w /workspace/robotics --entrypoint bash robotics-cosmos
```

### LIBERO resources and first run

Keep `cases.cosmos_libero.cosmos-source` pointed at the checkout. Locate the installed LIBERO root containing `bddl_files/` and `init_files/`.

```bash
./repro setup cosmos_libero
./repro doctor cosmos_libero
./repro python cosmos_libero -c 'from importlib.util import find_spec; print(find_spec("libero").origin)'
```

Use the path above to prepare the LIBERO assets. Keep the generated report path in `cases.cosmos_libero.resources`.

```bash
./repro prepare --case cosmos_libero --libero-root /path/to/libero/libero
```

```bash
./repro run cosmos_libero --suite libero_object --task-ids 0 --episodes 1 \
  --output-dir runs/setup/cosmos-libero --dry-run
```

### RoboCasa resources and first run

Prepare the compatible kitchen simulator fork before setup. The launcher uses its own Cosmos environment with robosuite 1.5.1.

```bash
git clone https://github.com/moojink/robocasa-cosmos-policy.git .local/external/robocasa-cosmos-policy
git -C .local/external/robocasa-cosmos-policy checkout edd9a328b3ec98050f42d194c1419307a79c4d87
./repro setup cosmos_robocasa
```

Download kitchen assets separately from model resources. Set `cases.cosmos_robocasa.controller-config` to the controller file from Cosmos. Training trajectories are optional.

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

For either Cosmos case, replace `--dry-run` with `--gpu 0` for one episode. Verify `coverage.json` before starting the [paired experiments](reproduce.md#robocasa).

<a id="4-bind-runtime-paths"></a>
## 5. Bind the other model/simulator stacks

### PI0.5 + LIBERO

Prepare the [VLASH simulation evaluator](https://github.com/mit-han-lab/vlash/tree/sim/libero) and its LIBERO/LeRobot environment first, using the compatibility requirements in the [case guide](../benchmarks/static/pi05_libero/README.md). The integration uses the native LeRobot PI0.5 LIBERO checkpoint. Its evaluator must expose `runtime_stack=lerobot`, historical-observation delay and the arguments checked by preflight; retain the matching compatibility changes when moving machines.

Set `python.pi05_libero` and `cases.pi05_libero.sim-source` in the local settings file.

```bash
./repro doctor pi05_libero
./repro prepare --case pi05_libero --libero-root /path/to/libero/libero
```

```bash
./repro run pi05_libero --suite libero_object --episodes 1 --batch-size 1 \
  --output-dir runs/setup/pi05 --dry-run
```

### LingBot + RoboTwin

Use the [LingBot model installation](https://github.com/Robbyant/lingbot-va#installation) and [RoboTwin installation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html) in two environments. The checked model stack uses Python 3.10.16, Torch 2.9.0+cu126, Diffusers 0.36.0, Transformers 5.0.0 and FlashAttention 2.8.3; the simulator uses SAPIEN 3.0.0b1, mplib 0.2.1, cuRobo and Vulkan. Prepare the [RoboTwin posttrain checkpoint](https://huggingface.co/robbyant/lingbot-va-posttrain-robotwin), including `transformer/`, `text_encoder/`, `vae/` and `tokenizer/`, and RoboTwin's objects, aloha-agilex and background-texture assets.

Set `python.lingbot`, `python.robotwin` and the three paths under `cases.lingbot_robotwin`.

```bash
./repro doctor lingbot_robotwin
./repro run lingbot_robotwin --task adjust_bottle --episodes 1 --env-seed 10000 \
  --output-dir runs/setup/lingbot --dry-run
```

<a id="dynamicvla--dom"></a>
### DynamicVLA + DOM

Install an Isaac Sim 4.5-compatible runtime matching the [owned DOM integration](../benchmarks/dynamic/dynamicvla_dom/README.md#environments-and-resources), following the [Isaac Sim installation guide](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/index.html). Prepare the [DynamicVLA DOM checkpoint](https://huggingface.co/hzxie/dynamic-vla-DOM), tokenizer/backbone cache, DOM test JSON, scenes, objects and Franka USD dependencies using the [upstream resource list](https://github.com/hzxie/DynamicVLA). The main branch's adapter uses its recorded 4.5 runtime; choose SDK versions against that adapter when upstream installation instructions change.

Install the simulator add-ons in the Isaac environment. Set `python.isaac` to its launcher and fill in `cases.dynamicvla_dom`.

```bash
./repro setup dynamicvla_dom
/path/to/isaacsim/python.sh -m pip install -r benchmarks/dynamic/dynamicvla_dom/requirements-simulator.txt
./repro doctor dynamicvla_dom
```

```bash
./repro run dynamicvla_dom --env-cfg /path/to/scene.json --streaming \
  --episodes 1 --seed 42 --output-dir runs/setup/dom --dry-run
```

<a id="3-models-tasks-and-simulator-assets"></a>
## 6. Resource locations and output files

| Content | Location / preparation |
| --- | --- |
| PI0.5/Cosmos policy, tokenizer, VAE, statistics and T5 | Resource helper; default `~/.cache/robotics/hub/` |
| Optional training/calibration trajectories | Add `--with-dataset` to the helper |
| LIBERO task definitions / initial states | Installed compatible package, selected by `--libero-root` |
| LIBERO meshes and textures | `~/.cache/libero/assets/` |
| RoboCasa kitchen assets | Compatible fork's `robocasa/models/assets/` |
| Prepared CLI flags | `~/.cache/robotics/reports/<case>.resources.json` |
| Experiment results | Explicit new `--output-dir`, normally under `runs/` |

Use `./repro prepare --root` for a custom cache or `--reuse` for existing files. Update the case’s `resources` path when moving its [resource report](../tools/RESOURCE_PREPARATION.md). To supply files directly, replace `resources` with explicit paths such as `checkpoint` and `vae-checkpoint`. Preview downloads with `./repro prepare --case cosmos_robocasa --dry-run`.

<a id="6-logs-and-results"></a>
### Logs, video and summaries

Recording is off by default. The [video example](reproduce.md#video) uses a separate output directory. Check `episode-summary.md` for static runs and `summary.md` for dynamic cases.

<a id="5-preflight-and-launch"></a>
## 7. Readiness checks and troubleshooting

1. Run `./repro doctor CASE` to check executables and package versions. Check framework and simulator imports in the selected runtime.
2. Use `./repro run CASE --dry-run` with the case arguments to check model, source, task and asset paths.
3. Run one episode on idle devices. Inspect the first observation, requests and summary before starting a sweep.

To preview the resolved command without launching the worker, put `--show` first.

```bash
./repro --show run kinetix --levels grasp_easy --gpu 0 --output-dir runs/repro/grasp
```

| Symptom | Next action |
| --- | --- |
| JAX only lists CPU devices | Check the NVIDIA driver and CUDA 12 JAX plugin in the KINETIX environment |
| `SingleArmEnv` import error | Use LIBERO's robosuite 1.4.0 environment rather than the RoboCasa environment |
| Missing checkpoint/T5/tokenizer | Prepare or explicitly reuse the matching case resources |
| New machine rejects evaluator/source interface | Install the compatible source revision/changes and repeat preflight |
| RoboCasa assets missing or sampling fails | Check kitchen fixtures, textures and Objaverse extraction in the selected fork |
| Reference initialization differs | Compare task, layout/style, seed and assets; inspect `initializations/` |
| CUDA extension fails to build | Match CUDA toolkit, Torch and target GPU architecture; see the operator guide |
| EGL/video failure | Check selected device, EGL libraries, imageio and FFmpeg in the case environment |
| `XML_SetReparseDeferralEnabled` import failure | Install matching Python/libexpat in the analysis environment |
| Output directory already exists | Choose a new directory; resume managed predictor studies with their study commands |

### Additional scripts

Use `./repro python RUNTIME` to run helpers with the selected interpreter and the repository’s `src/` on the import path. Pass script arguments explicitly.

```bash
./repro python core tools/compare_speedups.py --input examples/speedups/synthetic.json
```

Use `core` for analysis and `dynamicvla` for the DOM model. Set `python.inference` to a compatible external PyTorch interpreter for standalone Ψ₀, πR² and kernel experiments.

Use `./repro capture CASE` for initial observations, `./repro policy CASE` for a checkpoint-backed policy call and `./repro profile CASE measure` for model forward timing. The [benchmark guide](../benchmarks/inference/README.md) explains each timing scope.
