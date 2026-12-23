"""Set up isolated runtimes and dispatch the repository's reproduction commands."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENTS = ROOT / "environments"
MANAGED = ROOT / ".local/repro"
LOCAL = ROOT / ".local/repro.json"
STATIC = ("cosmos_libero", "cosmos_robocasa", "pi05_libero", "lingbot_robotwin")
CASES = (*STATIC, "kinetix", "dynamicvla_dom")
STANDALONE = ("psi0", "pir2")
ROLES = {
    "core": ("core",),
    "inference": ("inference",),
    "kinetix": ("core", "kinetix"),
    "kinetix-cpu": ("core", "kinetix-cpu"),
    "cosmos_libero": ("core", "cosmos_libero"),
    "cosmos_robocasa": ("core", "cosmos_robocasa"),
    "pi05_libero": ("core", "pi05_libero"),
    "lingbot_robotwin": ("core", "lingbot", "robotwin"),
    "dynamicvla_dom": ("core", "dynamicvla", "isaac"),
}
# Distribution metadata checks only. No GPU initialization or simulator imports.
PACKAGES = {
    "core": "numpy scipy matplotlib jsonschema huggingface-hub pyyaml",
    "inference": "torch",
    "kinetix": "jax==0.4.35 jaxlib==0.4.34 flax==0.10.2 gymnax jaxued jax-cuda12-plugin",
    "kinetix-cpu": "jax==0.4.35 jaxlib==0.4.34 flax==0.10.2 gymnax jaxued",
    "cosmos_libero": "torch mujoco==3.2.6 robosuite==1.4.0 libero",
    "cosmos_robocasa": "torch mujoco==3.2.6 robosuite==1.5.1 robocasa",
    "pi05_libero": "torch lerobot transformers libero robosuite==1.4.0",
    "lingbot": "torch diffusers transformers",
    "robotwin": "sapien mplib",
    "dynamicvla": "torch==2.7.1 lerobot==0.3.3 transformers==5.2.0 pyzmq",
    "isaac": "shapely pyzmq h5py imageio",
}
LOCKED = ("core", "kinetix", "kinetix-cpu", "dynamicvla")
COSMOS = ("cosmos_libero", "cosmos_robocasa")
COSMOS_ASSETS = {"checkpoint", "vae-checkpoint", "dataset-stats", "text-embeddings"}
REPORT_PATHS = {
    "cosmos_libero": COSMOS_ASSETS | {"libero-config-dir"},
    "cosmos_robocasa": COSMOS_ASSETS,
    "pi05_libero": {"checkpoint", "tokenizer", "libero-config-dir"},
}
CASE_PATHS = {
    "cosmos_libero": REPORT_PATHS["cosmos_libero"] | {"resources", "cosmos-source"},
    "cosmos_robocasa": COSMOS_ASSETS
    | {"resources", "cosmos-source", "robocasa-source", "controller-config"},
    "pi05_libero": REPORT_PATHS["pi05_libero"] | {"resources", "sim-source"},
    "lingbot_robotwin": {"lingbot-source", "robotwin-source", "checkpoint"},
    "kinetix": {"policy-dir"},
    "dynamicvla_dom": {"checkpoint", "scene-dir", "object-dir", "franka-usd"},
}


def local_path(value):
    # Resolving a venv's python symlink loses the environment.
    return (ROOT / Path(value).expanduser()).absolute()


def load_config(path):
    config = json.loads(path.read_text())
    if not isinstance(config, dict) or config.keys() - {"python", "cases"}:
        raise ValueError(f"Expected python and cases sections in {path}")
    for key, names in (("python", PACKAGES), ("cases", CASES)):
        section = config.get(key, {})
        if not isinstance(section, dict) or set(section) - set(names):
            raise ValueError(f"Invalid {key} bindings in {path}")
    if not all(
        isinstance(value, str) and value.strip()
        for value in config.get("python", {}).values()
    ):
        raise ValueError(f"Expected interpreter paths in {path}")
    for case, paths in config.get("cases", {}).items():
        if not isinstance(paths, dict) or not all(
            isinstance(v, str) and v.strip() and k in CASE_PATHS[case]
            for k, v in paths.items()
        ):
            raise ValueError(f"Expected path bindings for {case}")
    return config


def interpreter(config, role):
    override = config.get("python", {}).get(role)
    if override is not None:
        return local_path(override)
    return MANAGED / role / "bin/python"


def setup(config, target, offline, preview):
    uv = ["uv", "--offline"] if offline else ["uv"]

    def run(*args, env=None):
        command = [*uv, *map(str, args)]
        if preview:
            if env:
                print(
                    "UV_PROJECT_ENVIRONMENT="
                    + shlex.quote(env["UV_PROJECT_ENVIRONMENT"]),
                    end=" ",
                )
            print(shlex.join(command))
        else:
            subprocess.run(command, check=True, env=env)

    for role in ROLES[target]:
        python = interpreter(config, role)
        if role in config.get("python", {}) or role not in (*LOCKED, *COSMOS):
            state = (
                "unchanged"
                if os.access(python, os.X_OK)
                else "missing, set python." + role + " in local bindings"
            )
            print(f"External {role}: {python} ({state})")
            continue
        home = MANAGED / role
        if home.is_symlink():
            raise ValueError(f"Bind this external environment in {LOCAL}: {home}")
        if home.exists() and not (home / "pyvenv.cfg").is_file():
            raise ValueError(f"Not a virtual environment: {home}")
        if home.exists() and not python.is_file():
            raise ValueError(
                f"Broken interpreter: {python}. Move {home} aside and rerun setup."
            )
        if not home.exists():
            version = "3.10" if role in COSMOS else "3.11.14"
            run("venv", "--no-project", "--managed-python", "--python", version, home)
        if role in LOCKED:
            run(
                "pip",
                "install",
                "--strict",
                "--python",
                python,
                "-r",
                ENVIRONMENTS / f"{role}.lock",
            )
        else:
            paths = config.get("cases", {}).get(role, {})
            source = local_path(
                paths.get("cosmos-source", ".local/external/cosmos-policy")
            )
            group = role.removeprefix("cosmos_")
            if not preview and not (source / "uv.lock").is_file():
                raise ValueError(
                    f"Missing Cosmos project lock at {source}/uv.lock. See docs/environment_setup.en.md"
                )
            run(
                "sync",
                "--frozen",
                "--project",
                source,
                "--extra",
                "cu128",
                "--group",
                group,
                "--python",
                python,
                env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(home)},
            )
            if group == "libero":
                run(
                    "pip",
                    "install",
                    "--python",
                    python,
                    "robosuite==1.4.0",
                    "mujoco==3.2.6",
                )
            else:
                fork = local_path(
                    paths.get(
                        "robocasa-source", ".local/external/robocasa-cosmos-policy"
                    )
                )
                run(
                    "pip",
                    "install",
                    "--python",
                    python,
                    "-e",
                    fork,
                    "robosuite==1.5.1",
                    "mujoco==3.2.6",
                )


PROBE = """
import sys
from importlib.metadata import PackageNotFoundError, version
problems = []
for spec in sys.argv[1:]:
    name, _, expected = spec.partition("==")
    try:
        found = version(name)
    except PackageNotFoundError:
        problems.append("missing " + name)
        continue
    if expected and found.split("+")[0] != expected:
        problems.append(f"{name} {found}, expected {expected}")
print("Python " + sys.version.split()[0], *problems, sep=", ")
sys.exit(bool(problems))
"""


def doctor(config, target):
    roles = PACKAGES if target == "all" else ROLES[target]
    ok = True
    for role in roles:
        python = interpreter(config, role)
        if not os.access(python, os.X_OK) or not python.is_file():
            print(f"[missing] {role}: {python}")
            ok = False
            continue
        result = subprocess.run(
            [python, "-c", PROBE, *PACKAGES[role].split()],
            text=True,
            capture_output=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu"},
        )
        ok &= result.returncode == 0
        print(
            f"[{'ok' if not result.returncode else 'error'}] {role}: {python} {(result.stdout or result.stderr).strip()}"
        )
    return 0 if ok else 1


def bindings(config, case, *, report=True):
    paths = dict(config.get("cases", {}).get(case, {}))
    resource_file = paths.pop("resources", None)
    defaults = {}
    if resource_file and report:
        data = json.loads(local_path(resource_file).read_text())
        flags = data.get("cli_flags") if isinstance(data, dict) else None
        if (
            not isinstance(flags, dict)
            or data.get("case") != case
            or not all(
                name in {"--" + key for key in REPORT_PATHS[case]}
                and isinstance(value, str)
                and value
                for name, value in flags.items()
            )
        ):
            raise ValueError(
                f"Incompatible resource report for {case}: {resource_file}"
            )
        defaults.update(flags)
    defaults.update({"--" + key: value for key, value in paths.items()})
    return {flag: str(local_path(value)) for flag, value in defaults.items()}


def launch(config, action, case, args):
    """Keep evaluation parameters in the case parser. Explicit flags win."""
    if action == "python":
        return [str(interpreter(config, case)), *args]
    role = "core"
    defaults = {}
    prefix = []
    sub = args[0] if args else None
    if action in ("run", "profile", "pilot"):
        group = "static" if case in STATIC else "dynamic"
        if case in STANDALONE:
            group = "inference"
        filename = {
            "run": "run.py",
            "profile": "profile_latency.py",
            "pilot": "evaluate_pilot.py",
        }[action]
        script = f"benchmarks/{group}/{case}/{filename}"
        if action == "profile":
            role = {"lingbot_robotwin": "lingbot", "dynamicvla_dom": "dynamicvla"}.get(
                case, "inference" if case in STANDALONE else case
            )
            if sub == "measure" and case == "lingbot_robotwin":
                defaults = {
                    "--lingbot-source": bindings(config, case, report=False).get(
                        "--lingbot-source"
                    )
                }
            if sub == "merge":
                role = "core"
        else:
            role = {"lingbot_robotwin": "robotwin", "dynamicvla_dom": "core"}.get(
                case, case
            )
            defaults = bindings(
                config, case, report="--help" not in args and "-h" not in args
            )
            if case == "lingbot_robotwin":
                defaults["--model-python"] = interpreter(config, "lingbot")
    elif action in ("capture", "policy"):
        if any(arg.partition("=")[0] == "--case" for arg in args):
            raise ValueError("Specify the case once, after the command name")
        role = "dynamicvla" if case == "dynamicvla_dom" else case
        paths = bindings(config, case, report="--help" not in args and "-h" not in args)
        prefix = ["--case", case]
        if action == "policy":
            script = "benchmarks/inference/run.py"
            flags = {
                "--checkpoint",
                "--tokenizer",
                "--cosmos-source",
                "--dataset-stats",
                "--text-embeddings",
                "--vae-checkpoint",
            }
            defaults = {key: value for key, value in paths.items() if key in flags}
        elif case == "cosmos_robocasa":
            script = "benchmarks/inference/capture/capture_robocasa.py"
            prefix = []
            defaults = {
                key: paths.get(key)
                for key in ("--robocasa-source", "--controller-config")
            }
        else:
            script = "benchmarks/inference/capture/capture_libero.py"
            defaults = {"--libero-config": paths.get("--libero-config-dir")}
    elif action == "dom-study":
        script = "benchmarks/dynamic/dynamicvla_dom/studies/dom_cr.py"
        if sub == "plan":
            defaults = bindings(config, "dynamicvla_dom")
    elif action in ("quality", "predictor"):
        filename = "flow_quality.py" if action == "quality" else "latency_study.py"
        script = f"benchmarks/dynamic/kinetix/studies/{filename}"
        if action == "quality" or sub == "plan":
            defaults = bindings(config, "kinetix")
        if action == "quality" or sub in ("run", "finish"):
            defaults["--python"] = interpreter(config, "kinetix")
        if sub == "finish":
            defaults["--analysis-python"] = interpreter(config, "core")
    elif action == "smoke":
        script = "tools/compare_speedups.py"
        prefix = ["--input", "examples/speedups/synthetic.json", "--markdown"]
    else:
        script = {
            "prepare": "tools/prepare_resources.py",
            "summary": "tools/summarize_experiment.py",
            "kv-window": "benchmarks/static/lingbot_robotwin/kv_read_window.py",
        }[action]
    if (action == "run" and case == "dynamicvla_dom") or (
        action == "dom-study" and sub == "plan"
    ):
        defaults.update(
            {
                "--model-python": interpreter(config, "dynamicvla"),
                "--sim-python": interpreter(config, "isaac"),
            }
        )
    if role == "kinetix" and "--cpu" in args:
        role = "kinetix-cpu"
    explicit = {a.partition("=")[0] for a in args}
    extra = [
        str(part)
        for flag, value in defaults.items()
        if flag not in explicit and value is not None
        for part in (flag, value)
    ]
    return [str(interpreter(config, role)), script, *prefix, *args, *extra]


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="./repro", description=__doc__, allow_abbrev=False
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=LOCAL,
        help="Local JSON bindings (default: .local/repro.json)",
    )
    parser.add_argument(
        "--show", action="store_true", help="Print the command without executing it"
    )
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser(
        "init", help="Copy the example bindings without overwriting local settings"
    )
    install = commands.add_parser("setup", help="Install pinned runtimes with uv")
    install.add_argument("target", choices=ROLES, default="core", nargs="?")
    install.add_argument("--offline", action="store_true")
    check = commands.add_parser(
        "doctor", help="Check interpreters and package metadata without starting CUDA"
    )
    check.add_argument("target", choices=(*ROLES, "all"), default="core", nargs="?")
    for action, help_text in (
        ("python", "Run a helper with a configured Python interpreter"),
        ("study", "Plan, run, resume or report a YAML study"),
        ("run", "Run one case"),
        ("profile", "Measure or merge forward latency"),
        ("capture", "Capture initial observations from a static simulator"),
        ("policy", "Time complete policy calls on saved observations"),
        ("quality", "Collect KINETIX zero-delay data"),
        ("predictor", "Run a KINETIX study"),
        ("dom-study", "Run a DOM-CR study"),
        ("pilot", "Run the Cosmos + LIBERO pilot"),
        ("prepare", "Prepare resources explicitly"),
        ("summary", "Summarize episode ledgers"),
        ("kv-window", "Check the LingBot KV selector on CPU"),
        ("smoke", "Check CPU metrics on synthetic inputs"),
    ):
        sub = commands.add_parser(action, help=help_text, add_help=False)
        if action == "python":
            sub.add_argument("case", choices=PACKAGES, metavar="RUNTIME")
            sub.add_argument("python_args", nargs=argparse.REMAINDER)
        elif action in ("run", "profile"):
            sub.add_argument(
                "case", choices=(*CASES, *STANDALONE) if action == "profile" else CASES
            )
        elif action in ("capture", "policy"):
            cases = tuple(REPORT_PATHS)
            sub.add_argument(
                "case",
                choices=cases if action == "capture" else (*cases, "dynamicvla_dom"),
            )
    options, forwarded = parser.parse_known_args(argv)
    if options.action == "python":
        if forwarded:
            parser.error("Place the runtime name before the Python arguments")
        forwarded = options.python_args
    elif forwarded and options.action in ("setup", "doctor", "init", "smoke"):
        parser.error("unrecognized arguments: " + " ".join(forwarded))
    path = options.config
    if options.action == "init":
        if options.show:
            print(path)
            return 0
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as output:
            output.write((ENVIRONMENTS / "local.example.json").read_text())
        print(path)
        return 0
    config = load_config(path) if path.exists() or path != LOCAL else {}
    if options.action == "setup":
        if not options.show and not shutil.which("uv"):
            raise ValueError("Install uv first (python3 -m pip install uv)")
        setup(config, options.target, options.offline, options.show)
        return 0
    if options.action == "doctor":
        if options.show:
            for role in PACKAGES if options.target == "all" else ROLES[options.target]:
                print(role, interpreter(config, role))
            return 0
        return doctor(config, options.target)
    case = getattr(
        options, "case", "cosmos_libero" if options.action == "pilot" else None
    )
    if options.action == "study":
        cmd = [
            str(interpreter(config, "core")),
            "tools/study.py",
            "--config",
            str(path),
            *forwarded,
        ]
    else:
        cmd = launch(config, options.action, case, forwarded)
    if options.show:
        print(shlex.join(cmd))
        return 0
    if not os.access(cmd[0], os.X_OK):
        raise ValueError(
            f"Unavailable interpreter: {cmd[0]}. Run ./repro setup or update {path}."
        )
    if options.action == "python":
        os.environ["PYTHONPATH"] = os.pathsep.join(
            filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])
        )
    if options.action != "prepare":
        os.environ.update(
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="disabled"
        )
    os.execv(cmd[0], cmd)


if __name__ == "__main__":
    os.chdir(ROOT)
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        sys.exit(f"repro: {error}")
