"""Offline task names. Each case keeps its native selection and budget rules."""

from functools import lru_cache
from pathlib import Path

import yaml

from robotics_bench.dynamic.kinetix.protocol import LEVELS
from robotics_bench.static.simulators.libero import LIBERO_SUITES, SUITE_STEP_LIMITS
from robotics_bench.static.simulators.robocasa import TASK_MAX_STEPS

CATALOG = Path(__file__).resolve().parents[3] / "configs/tasks.yaml"
GROUPS = {
    "cosmos_robocasa": ("robocasa",),
    "cosmos_libero": tuple(SUITE_STEP_LIMITS),
    "pi05_libero": LIBERO_SUITES,
    "lingbot_robotwin": ("robotwin",),
    "kinetix": ("kinetix",),
    "dynamicvla_dom": ("dom",),
}


@lru_cache
def names():
    catalog = yaml.safe_load(CATALOG.read_text())
    if tuple(catalog["kinetix"]) != LEVELS or tuple(catalog["robocasa"]) != tuple(
        TASK_MAX_STEPS
    ):
        raise ValueError("Update configs/tasks.yaml to match the case adapters")
    for group, tasks in catalog.items():
        if not tasks or len(tasks) != len(set(tasks)):
            raise ValueError(f"Empty or duplicate tasks in {group}")
    return catalog


def entries(case=None):
    for group, tasks in names().items():
        cases = [name for name, groups in GROUPS.items() if group in groups]
        if case and case not in cases:
            continue
        for i, name in enumerate(tasks):
            yield dict(
                cases=cases,
                group=group,
                id=i if group in LIBERO_SUITES else None,
                task=name,
            )


def expand(doc, all_tasks):
    """Expand suites and scenes while keeping the evaluator's native unit of work."""
    case = doc["case"]
    groups = GROUPS[case]
    fixed = doc["fixed"]
    tasks = names()
    if case in ("cosmos_libero", "pi05_libero"):
        if "suite" not in fixed:
            raise ValueError("Specify fixed.suite")
        suites = groups if all_tasks or fixed["suite"] == "all" else [fixed["suite"]]
        for suite in suites:
            if suite not in groups:
                raise ValueError(f"Unsupported suite for {case}: {suite}")
            params = {**fixed, "suite": suite}
            if doc.get("workflow") == "pilot" and (
                all_tasks or fixed.get("task_id") == "all"
            ):
                for i in range(len(tasks[suite])):
                    yield {**doc, "fixed": {**params, "task_id": i}}
            else:
                if all_tasks and case == "cosmos_libero":
                    params["task_ids"] = "all"
                yield {**doc, "fixed": params}
        return
    key = groups[0]
    if case == "kinetix":
        if all_tasks or fixed.get("levels") == "all":
            doc = {**doc, "fixed": {**fixed, "levels": tasks[key]}}
    elif all_tasks or doc.get("tasks") == "all":
        doc = {**doc, "tasks": tasks[key]}
    yield doc
