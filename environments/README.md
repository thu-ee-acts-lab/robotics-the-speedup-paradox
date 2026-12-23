# Reproduction environment

[Experiment commands](../docs/reproduce.md) · [Simulator and asset setup](../docs/environment_setup.en.md) · [Local settings template](local.example.json)

Use one shell for all six cases. `./repro` selects the interpreter for each command. The model and simulator keep their own dependencies, including separate robosuite versions for LIBERO and RoboCasa.

## 1. Bootstrap on Linux x86-64

With Python 3.10+ and `uv` on your path, skip directly to **Install the CPU tools**. Otherwise choose one of the following.

**Conda**

```bash
conda env create --solver libmamba -f environment.yml
conda activate robotics-repro
```

**pip**

```bash
python3 -m pip install uv==0.9.30
```

**Install the CPU tools** from the repository root. This step needs no simulator, CUDA, GPU or checkpoint.

```bash
./repro setup
./repro doctor
./repro smoke
```

The smoke command prints a speedup table marked `synthetic=true`. Managed environments live under `.local/repro/`. Run `./repro setup --offline` to reuse cached Python and packages.

## 2. Try a model on CPU

This optional check runs KINETIX with random weights. It checks the JAX forward path without downloading a trained policy.

```bash
./repro setup kinetix-cpu
./repro doctor kinetix-cpu
```

```bash
./repro study run hardware_latency --select case=kinetix --cpu --profile-id cpu_check
```

For a closed-loop CPU check, provide a [trained RTC checkpoint](../docs/environment_setup.en.md#prepare-checkpoints).

```bash
./repro run kinetix --cpu --policy-dir ~/.cache/robotics/rtc-policies \
  --levels grasp_easy --sampling-steps 1 --episodes 1 --seed 0 \
  --output-dir runs/repro/cpu-grasp
```

## 3. Choose a case

Create the local configuration once. Edit only the entries you use. The file is ignored by Git and `init` preserves existing settings.

```bash
./repro init
```

In [the template](local.example.json), `python` maps runtime names to executables and `cases` maps case names to local asset paths. Relative paths start at the repository root. Use `--config path/to/file.json` before the command to select another configuration.

| Case | Setup command | Additional requirements |
| --- | --- | --- |
| KINETIX | `./repro setup kinetix` | CUDA 12 driver and [RTC policies](../docs/environment_setup.en.md#prepare-checkpoints) |
| Cosmos + LIBERO | `./repro setup cosmos_libero` | [Cosmos container and checkout](../docs/environment_setup.en.md#build-the-upstream-container), LIBERO assets |
| Cosmos + RoboCasa | `./repro setup cosmos_robocasa` | Same container, [RoboCasa checkout, kitchen assets and controller](../docs/environment_setup.en.md#robocasa-resources-and-first-run) |
| DynamicVLA + DOM | `./repro setup dynamicvla_dom` | [Isaac Sim launcher and scene assets](../docs/environment_setup.en.md#dynamicvla--dom), Linux build tools for source packages |
| π0.5 + LIBERO | `./repro doctor pi05_libero` | Bind a [compatible VLASH/LeRobot environment](../docs/environment_setup.en.md#4-bind-runtime-paths) as `python.pi05_libero` |
| LingBot + RoboTwin | `./repro doctor lingbot_robotwin` | Bind [both environments](../docs/environment_setup.en.md#lingbot--robotwin) as `python.lingbot` and `python.robotwin` |

Run Cosmos setup inside the container after preparing the source checkouts. It uses the upstream `uv.lock` and separate Python 3.10 environments for robosuite 1.4.0 and 1.5.1. DynamicVLA setup installs the model runtime. Point `python.isaac` at the separately installed Isaac launcher. The vendor SDKs, drivers, simulators and assets remain separate installation steps.

### Reuse a Conda or venv interpreter

Add its executable under `python` in `.local/repro.json`. Setup leaves explicitly bound interpreters unchanged. For example, to use a preinstalled KINETIX environment, add this entry to the `python` object.

```json
{"kinetix": "/path/to/conda/envs/kinetix/bin/python"}
```

Other interpreter keys are `core`, `kinetix-cpu`, `cosmos_libero`, `cosmos_robocasa`, `dynamicvla`, `isaac`, `pi05_libero`, `lingbot` and `robotwin`.

### Prepare static assets

For Cosmos and π0.5, the `resources` field points to a [resource report](../tools/RESOURCE_PREPARATION.md). Preview the planned downloads first.

```bash
./repro prepare --case cosmos_robocasa --dry-run
```

Remove `--dry-run` to prepare the assets. LIBERO cases also need `--libero-root /path/to/libero/libero`. To use your own files instead, replace `resources` with explicit path keys such as `checkpoint` and `vae-checkpoint`. Command-line paths take precedence over local settings and report values.

## 4. Check before running

`doctor` checks executables and key package metadata. Use the case's `--dry-run` for input checks. A successful check does not establish CUDA or simulator compatibility.

```bash
./repro doctor cosmos_robocasa
./repro run cosmos_robocasa --task TurnOffMicrowave --episodes 1 \
  --output-dir runs/repro/check --dry-run
```

To inspect the exact command without starting a worker, put `--show` first.

```bash
./repro --show run kinetix --levels grasp_easy --gpu 0 --output-dir runs/repro/grasp
```

List [YAML studies](../configs/README.md) with `./repro study list` and all available tasks with `./repro study tasks`. Continue with the [reproduction commands](../docs/reproduce.md). Evaluation uses local assets.

### Additional scripts

Use `./repro python RUNTIME` for a helper script or a Python module. It selects the same interpreter as the matching runtime and makes the repository's `src/` available. Pass script-specific arguments explicitly.

```bash
./repro python core tools/compare_speedups.py --input examples/speedups/synthetic.json
```

Use `core` for analysis and `dynamicvla` for the DOM model. For standalone Ψ₀, πR² and device-specific kernel experiments, set `python.inference` to a compatible external PyTorch interpreter. This optional binding is separate from the six simulation cases.

### Capture and replay

Use `./repro capture CASE` for initial simulator observations and `./repro policy CASE` for complete checkpoint-backed policy calls. The [benchmark guide](../benchmarks/inference/README.md) explains how these differ from `./repro profile CASE measure`, which times model forward passes.

## Dependency versions

The Linux Python 3.11.14 package pins cover the [CPU tools and analysis stack](core.lock), [KINETIX CPU](kinetix-cpu.lock), [KINETIX CUDA additions](kinetix.lock) and [DynamicVLA model](dynamicvla.lock). The CUDA profile includes the CPU requirements. These files pin package versions. Drivers, system libraries and external source revisions also affect results.
