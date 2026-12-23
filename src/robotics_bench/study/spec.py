"""Expand a safe, machine-independent YAML recipe into paired study points."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import math
import re

import yaml

from robotics_bench.dynamic.kinetix.protocol import LEVELS
from robotics_bench import measurement
from robotics_bench.static.simulators.libero import LIBERO_SUITES, SUITE_STEP_LIMITS
from robotics_bench.static.simulators.robocasa import TASK_MAX_STEPS
from robotics_kernels.ampere_ada.tactics import TACTIC_IDS


CATALOG = Path(__file__).resolve().parents[3] / "configs/tasks.yaml"
TASK_GROUPS = {
    "cosmos_robocasa": ("robocasa",),
    "cosmos_libero": tuple(SUITE_STEP_LIMITS),
    "pi05_libero": LIBERO_SUITES,
    "lingbot_robotwin": ("robotwin",),
    "kinetix": ("kinetix",),
    "dynamicvla_dom": ("dom",),
}


class RecipeLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate YAML key in study recipe")
        return result


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _keys(data, allowed, required=()):
    _check(
        isinstance(data, dict) and all(isinstance(k, str) for k in data),
        "Expected a mapping with named fields",
    )
    extra = data.keys() - set(allowed)
    missing = set(required) - data.keys()
    _check(not extra, f"Unknown study fields: {sorted(extra)}")
    _check(not missing, f"Missing study fields: {sorted(missing)}")


def _axis(values, name):
    _check(
        isinstance(values, list)
        and values
        and all(type(x) in (str, int, float) for x in values),
        f"Expected a nonempty list for {name}",
    )
    _check(len(values) == len(set(values)), f"Duplicate values in {name}")
    return values


@lru_cache
def _tasks():
    groups = yaml.load(CATALOG.read_text(), Loader=RecipeLoader)
    _check(
        tuple(groups["kinetix"]) == LEVELS
        and tuple(groups["robocasa"]) == tuple(TASK_MAX_STEPS),
        "Update configs/tasks.yaml to match the case adapters",
    )
    for group, tasks in groups.items():
        _axis(tasks, group)
    return groups


def task_entries(case=None):
    for group, tasks in _tasks().items():
        cases = [name for name, groups in TASK_GROUPS.items() if group in groups]
        if case and case not in cases:
            continue
        for index, task in enumerate(tasks):
            task_id = index if group in LIBERO_SUITES else None
            yield dict(cases=cases, group=group, id=task_id, task=task)


def _integer(n, minimum=1, maximum=2**32 - 1):
    return type(n) is int and minimum <= n <= maximum


def _nonnegative(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


def _validate_static(case, params):
    if "integer_tactic" in params:
        _check(params["integer_tactic"] in TACTIC_IDS, "Invalid integer_tactic")
    if case == "lingbot_robotwin":
        _check(
            params.get("task_config", "demo_clean")
            in ("demo_clean", "demo_randomized"),
            "Unknown RoboTwin task config",
        )
        limit = 16
    else:
        limit = params["execute_horizon"]
        _check(
            _integer(limit) and _integer(params["sampling_steps"]),
            "Invalid horizon or sampling steps",
        )
        if case in ("cosmos_libero", "cosmos_robocasa"):
            _check(
                limit <= (32 if case == "cosmos_robocasa" else 16),
                "Execution horizon exceeds prediction length",
            )
            _check(
                params.get("precision", "bf16") in ("bf16", "int4", "int8"),
                "Unsupported Cosmos precision",
            )
            if "quant_tier" in params:
                _check(
                    params.get("precision") == "int8"
                    and params.get("quant_scope", "dit") == "dit"
                    and _integer(params["quant_tier"], 0, 10),
                    "quant_tier requires INT8 DiT and a tier in 0..10",
                )
            _check(
                params.get("quant_scope", "dit") == "dit",
                "Cosmos studies use the dit scope",
            )
        else:
            _check(_integer(params["batch_size"]), "Invalid batch_size")
    n = params.get("overlap_actions", 0)
    schedule = params["schedule"]
    _check(
        schedule in ("sync", "paper_async")
        and _integer(n, 0, limit)
        and (schedule != "sync" or n == 0),
        "Invalid schedule or overlap_actions",
    )


def _static(doc, offset):
    case = doc["case"]
    fixed = doc["fixed"]
    _keys(
        doc, ("case", "workflow", "tasks", "fixed", "baseline", "sweep"), ("baseline",)
    )
    common = {"episodes", "seed", "env_seed"}
    options = {"schedule", "overlap_actions"}
    if case == "lingbot_robotwin":
        common.add("task_config")
    else:
        common.update(("sampling_steps", "execute_horizon"))
        if case == "cosmos_robocasa":
            common.update(("layout_id", "style_id"))
        elif case == "pi05_libero":
            common.update(("suite", "batch_size"))
        else:
            common.update(("suite", "task_ids"))
        if case.startswith("cosmos_"):
            options.update(("precision", "quant_tier", "integer_tactic", "quant_scope"))
    _keys(fixed, common | options, common)
    _check(
        all(type(v) in (int, str) for v in fixed.values()),
        "Fixed options must be scalars",
    )
    for field in ("layout_id", "style_id", "integer_tactic"):
        if field in fixed:
            _check(_integer(fixed[field], 0), f"Invalid {field}")
    if "suite" in common:
        _check("tasks" not in doc, "LIBERO uses fixed.suite")
        if case == "cosmos_libero":
            ids = str(fixed["task_ids"])
            if ids != "all":
                _check(
                    re.fullmatch(r"[0-9](,[0-9])*", ids)
                    and len(set(ids.split(","))) == len(ids.split(",")),
                    "Expected unique LIBERO task_ids",
                )
            fixed = {**fixed, "task_ids": ids}
        tasks = [None]
    else:
        tasks = _axis(doc.get("tasks"), "tasks")
        group = TASK_GROUPS[case][0]
        for task in tasks:
            _check(task in _tasks()[group], f"Unknown {group} task {task}")
    baseline = doc["baseline"]
    _keys(baseline, options - fixed.keys())
    variants = [baseline]
    if "sweep" in doc:
        sweep = doc["sweep"]
        _keys(sweep, options - fixed.keys())
        _check(sweep, "Empty sweep")
        axes = [_axis(v, k) if isinstance(v, list) else [v] for k, v in sweep.items()]
        variants.extend(dict(zip(sweep, values)) for values in product(*axes))
    points = []
    for task in tasks:
        ref = None
        seen = []
        for variant in variants:
            params = {**fixed, **variant}
            if task is not None:
                params["task"] = task
            _check(
                all(type(v) in (int, str) for v in params.values()),
                "Invalid static option",
            )
            _check("schedule" in params, "Specify schedule for each point")
            _validate_static(case, params)
            _check(params not in seen, "Duplicate study point")
            seen.append(params)
            key = f"p{offset + len(points):03d}"
            points.append(
                dict(id=key, params=params, baseline=ref, episodes=fixed["episodes"])
            )
            if ref is None:
                ref = key
    return points


def validate_calibration(grid):
    fields = {"fine_ms", "coarse_ms", "include_coarse", "sampling_steps"}
    _keys(grid, fields, fields)
    _check(
        _integer(grid["sampling_steps"]) and grid["sampling_steps"] == 5,
        "Delay calibration requires the s=5 quality anchor",
    )
    _check(type(grid["include_coarse"]) is bool, "include_coarse must be boolean")
    for name in ("fine_ms", "coarse_ms"):
        values = _axis(grid[name], name)
        _check(
            len(values) >= 3
            and all(_nonnegative(v) for v in values)
            and values[0] == 0
            and values == sorted(values),
            f"{name} needs at least three increasing finite delays starting at zero",
        )
    return grid


def _dynamic(doc, kind):
    f = doc["fixed"]
    fields = {"episodes", "seed", "levels", "sampling_steps"}
    if kind == "dom":
        fields = {"episodes", "sampling_steps", "object_speed_scale"}
    elif kind == "pilot":
        fields = {
            "task_id",
            "initial_states",
            "seed",
            "env_seed",
            "suite",
            "sampling_steps",
            "execute_horizon",
            "action_time_ms",
            "integer_tactic",
            "repeats",
            "tiers",
        }
    elif kind == "grid" or kind == "predictor":
        fields.add("mapping")
    _keys(f, fields, fields)
    top = {"case", "fixed", "workflow"}
    if kind == "grid":
        top.add("profiles_ms")
    if kind == "predictor":
        top.add("calibration")
    _keys(doc, top | ({"tasks"} if kind == "dom" else set()), top)
    if kind == "pilot":
        _check(
            f["suite"] in SUITE_STEP_LIMITS
            and _integer(f["task_id"], 0, 9)
            and _integer(f["integer_tactic"], 0)
            and f["integer_tactic"] in TACTIC_IDS,
            "Invalid pilot task or tactic",
        )
        _check(
            all(_integer(t, 0, 10) for t in _axis(f["tiers"], "tiers")), "Invalid tiers"
        )
        _check(
            all(_integer(i, 0) for i in _axis(f["initial_states"], "initial_states")),
            "Invalid initial states",
        )
        _check(
            _integer(f["sampling_steps"])
            and _integer(f["execute_horizon"], 1, 16)
            and _integer(f["repeats"], 3)
            and _nonnegative(f["action_time_ms"])
            and f["action_time_ms"] > 0,
            "Invalid pilot settings",
        )
        return [
            dict(
                id=f"{f['suite']}-{f['task_id']}",
                params=f,
                episodes=(2 + len(f["tiers"])) * len(f["initial_states"]),
            )
        ]
    steps = _axis(f["sampling_steps"], "sampling_steps")
    _check(all(_integer(s) for s in steps), "Invalid sampling_steps")
    if kind == "dom":
        speeds = _axis(f["object_speed_scale"], "object_speed_scale")
        _check(all(_nonnegative(s) for s in speeds), "Invalid object speeds")
        point = dict(
            id="dom",
            params=f,
            episodes_per_scene_per_profile=f["episodes"] * len(steps) * len(speeds),
        )
        if "tasks" in doc:
            scenes = _axis(doc["tasks"], "tasks")
            _check(set(scenes) <= set(_tasks()["dom"]), "Unknown DOM test scene")
            point["scenes"] = scenes
        return [point]
    levels = _axis(f["levels"], "levels")
    _check(
        set(levels) <= set(LEVELS) and f["mapping"] in ("coarse", "fine"),
        "Invalid KINETIX level or mapping",
    )
    n = f["episodes"] * len(levels) * len(steps)
    if kind == "predictor":
        _check(
            f["episodes"] >= 2 and steps == [1, 2, 3, 4, 5] and f["mapping"] == "fine",
            "Predictive TISED requires fine, s=1..5 and at least two seeds",
        )
        grid = validate_calibration(doc["calibration"])
        return [dict(id="predictor", params=f, quality_episodes=n, calibration=grid)]
    profiles = doc["profiles_ms"]
    _check(isinstance(profiles, dict) and profiles, "Missing latency profiles")
    points = []
    for name, times in profiles.items():
        _check(
            isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+", name),
            "Invalid profile name",
        )
        _check(
            isinstance(times, list)
            and len(times) == len(steps)
            and all(_nonnegative(t) for t in times),
            "One nonnegative latency per sampling count required",
        )
        points.append(dict(id=name, params=f, latencies_ms=times, episodes=n))
    return points


def _synthetic_points(doc):
    _keys(doc, {"workflow", "fixed", "models"}, {"models"})
    fixed = doc["fixed"]
    fields = {"warmup", "repeats", "protocols", "precisions", "tiers", "attn_backend"}
    _keys(fixed, fields, fields)
    measurement.validate_counts(fixed["warmup"], fixed["repeats"])
    _check(
        set(_axis(fixed["protocols"], "protocols"))
        <= set(measurement.SYNTHETIC_PROTOCOLS),
        "Unsupported timing protocol",
    )
    precisions = _axis(fixed["precisions"], "precisions")
    _check(
        precisions == ["auto"] or set(precisions) <= {"int8", "int4", "fp8", "fp4"},
        "Use auto alone or specify low-precision backends",
    )
    _check(
        fixed["attn_backend"] in ("torch", "auto", "transformer_engine")
        and all(_integer(t, 0, 10) for t in _axis(fixed["tiers"], "tiers")),
        "Invalid Cosmos attention backend or tiers",
    )
    _keys(doc["models"], measurement.SYNTHETIC_MODELS)
    _check(doc["models"], "Select at least one model")
    points = []
    for name, params in doc["models"].items():
        fields = {"steps", "tactics", "profile"}
        _keys(params, fields, fields)
        _check(
            _integer(params["steps"])
            and (not name.startswith("pir2") or params["steps"] == 1)
            and type(params["profile"]) is bool
            and all(
                _integer(t, 0) and t in TACTIC_IDS
                for t in _axis(params["tactics"], "tactics")
            ),
            f"Invalid steps, profile or tactics for {name}",
        )
        points.append(dict(id=name, params=dict(model=name, **fixed, **params)))
    return points


def _profile_points(doc):
    _keys(doc, {"workflow", "fixed", "cases"}, {"cases"})
    fixed = doc["fixed"]
    fields = {"seed", "warmup", "repeats"}
    _keys(fixed, fields, fields)
    measurement.validate_counts(**fixed)
    options = {
        "cosmos_libero": {"attn_backend"},
        "cosmos_robocasa": {"attn_backend"},
        "pi05_libero": set(),
        "lingbot_robotwin": {"video_steps", "cpu_offload"},
        "kinetix": set(),
        "dynamicvla_dom": {"rotation"},
        "psi0": {"variant"},
        "pir2": set(),
    }
    _keys(doc["cases"], options)
    _check(doc["cases"], "Select at least one profiling case")
    points = []
    for case, params in doc["cases"].items():
        fields = options[case] | {"sampling_steps"}
        _keys(params, fields, fields)
        steps = _axis(params["sampling_steps"], "sampling_steps")
        _check(all(_integer(n) for n in steps), "Invalid sampling_steps")
        if case == "pir2":
            _check(steps == [1], "πR² requires sampling_steps: [1]")
        if case == "lingbot_robotwin":
            _check(
                _integer(params["video_steps"]) and type(params["cpu_offload"]) is bool,
                "Invalid LingBot video_steps or cpu_offload",
            )
        for key, choices in (
            ("attn_backend", ("torch", "transformer_engine", "auto")),
            ("variant", ("wbc", "sonic")),
            ("rotation", ("euler", "rotvec", "quat")),
        ):
            if key in params:
                _check(params[key] in choices, f"Invalid {key}")
        points.append(dict(id=case, params={**fixed, **params}))
    return points


def _expand_tasks(doc, all_tasks):
    case, fixed = doc["case"], doc["fixed"]
    groups = TASK_GROUPS[case]
    if case in ("cosmos_libero", "pi05_libero"):
        _check("suite" in fixed, "Specify fixed.suite")
        suites = groups if all_tasks or fixed["suite"] == "all" else [fixed["suite"]]
        for suite in suites:
            _check(suite in groups, f"Unsupported suite for {case}: {suite}")
            params = dict(fixed, suite=suite)
            if doc.get("workflow") == "pilot" and (
                all_tasks or fixed.get("task_id") == "all"
            ):
                for i in range(len(_tasks()[suite])):
                    yield dict(doc, fixed=dict(params, task_id=i))
            else:
                if all_tasks and case == "cosmos_libero":
                    params["task_ids"] = "all"
                yield dict(doc, fixed=params)
        return
    if case == "kinetix":
        if all_tasks or fixed.get("levels") == "all":
            doc = dict(doc, fixed=dict(fixed, levels=_tasks()["kinetix"]))
    elif all_tasks or doc.get("tasks") == "all":
        doc = dict(doc, tasks=_tasks()[groups[0]])
    yield doc


def load_plan(path: Path, *, all_tasks=False):
    doc = yaml.load(path.read_text(), Loader=RecipeLoader)
    _check(
        isinstance(doc, dict) and isinstance(doc.get("fixed"), dict),
        "Expected case and fixed options",
    )
    case = doc.get("case")
    kind = doc.get("workflow", "static")
    if kind in ("profile", "synthetic"):
        return dict(
            format="robotics-study-v1",
            case="inference",
            workflow=kind,
            points=_profile_points(doc)
            if kind == "profile"
            else _synthetic_points(doc),
        )
    allowed = {
        "static": (
            "cosmos_robocasa",
            "cosmos_libero",
            "pi05_libero",
            "lingbot_robotwin",
        ),
        "grid": ("kinetix",),
        "predictor": ("kinetix",),
        "dom": ("dynamicvla_dom",),
        "pilot": ("cosmos_libero",),
    }
    _check(
        isinstance(kind, str) and case in allowed.get(kind, ()),
        "Unknown or incompatible workflow and case",
    )
    f = doc["fixed"]
    if kind != "pilot":
        _check(_integer(f.get("episodes")), "episodes must be positive")
    for key in ("seed", "env_seed"):
        if key in f:
            _check(
                _integer(f[key], 0) and f[key] + f.get("episodes", 1) <= 2**32,
                f"Invalid {key} range",
            )
    points = []
    for experiment in _expand_tasks(doc, all_tasks):
        if kind == "static":
            points.extend(_static(experiment, len(points)))
        else:
            points.extend(_dynamic(experiment, kind))
    return dict(format="robotics-study-v1", case=case, workflow=kind, points=points)


def select_points(plan, selectors):
    points = plan["points"]
    if not selectors:
        return points
    _check(
        plan["workflow"] in ("static", "grid", "pilot", "profile", "synthetic"),
        "Selectors apply to static, pilot, timing and grid points",
    )
    selected = points
    for expr in selectors:
        field, sep, value = expr.partition("=")
        _check(sep and value, "Use --select field=value")
        if field == "case" and plan["workflow"] == "profile":
            field = "id"
        selected = [
            p
            for p in selected
            if (field == "id" and p["id"] == value)
            or (field in p["params"] and str(p["params"][field]) == value)
        ]
        _check(selected, f"No points match {expr}")
    include = {p.get("baseline") for p in selected}
    return [p for p in points if p in selected or p["id"] in include]
