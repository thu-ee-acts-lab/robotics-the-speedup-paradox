"""Output and resource lifetime shared by single-environment static rollouts."""

from contextlib import contextmanager
from functools import partial
from pathlib import Path
import time

from robotics_bench import case_run, summary
from robotics_bench.progress import Progress
from .video_recorder import make_imageio_recorder


def static_environment(gpu, *, egl=False, libero_config_dir=None):
    env = {
        "CUDA_VISIBLE_DEVICES": gpu,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "WANDB_MODE": "disabled",
    }
    if egl:
        env.update(MUJOCO_GL="egl", MUJOCO_EGL_DEVICE_ID=case_run.egl_index(gpu))
    if libero_config_dir is not None:
        env["LIBERO_CONFIG_PATH"] = str(libero_config_dir)
    return env


class StaticRun:
    """Keep planned initial states separate from completed episodes."""

    def __init__(self, manifest, ledger, requests):
        self.manifest = manifest
        self.options = manifest["options"]
        self.output = Path(manifest["output_dir"])
        self.progress = Progress(manifest["case_id"], self.options["episodes"])
        self.ledger = ledger
        self.requests = requests
        self.rows = []
        self.planned = manifest["planned_episodes"] = []
        self.video = None
        self.started = None
        self.elapsed = 0.0

    def save_manifest(self):
        case_run.write_json(self.output / "case-manifest.json", self.manifest)

    def coverage(self, status, error=None):
        report = case_run.coverage_report(
            self.planned, self.rows, self.options["max_steps"], status, error
        )
        # RoboTwin discovers eligible seeds one at a time.
        report["expected_episodes"] = self.options["episodes"]
        case_run.write_json(self.output / "coverage.json", report)

    def start(self, planned=()):
        self.planned.extend(planned)
        self.save_manifest()
        self.coverage("running")
        if self.options.get("record_video"):
            self.video = make_imageio_recorder(
                self.output, self.options["episodes"], self.options["video_fps"]
            )
        self.started = time.perf_counter()

    def frames(self, item):
        if self.video:
            return self.video.start_single(item["task"], item["init_state_id"])

    def log_event(self, identity, event):
        case_run.append_json(self.requests, {**identity, **event})

    def events(self, item):
        return partial(self.log_event, item)

    def record(self, row):
        case_run.append_json(self.ledger, row)
        self.rows.append(row)
        if self.video:
            self.video.finish([row])
        self.coverage("running")
        self.progress.log(
            f"Episode {len(self.rows)}/{self.options['episodes']} {row['task']} "
            f"init={row['init_state_id']} success={row['success']} steps={row['primitive_steps']}"
        )
        self.progress.update(len(self.rows), str(row["task"]))
        self.elapsed = time.perf_counter() - self.started

    def finish(self):
        if len(self.rows) != self.options["episodes"]:
            raise ValueError("Incomplete episode coverage")
        results = case_run.evaluation_results(self.rows)
        results["eval_s"] = self.elapsed
        if self.video:
            results.update(
                video_paths=self.video.paths, video_metadata=self.video.records
            )
        case_run.write_json(self.output / "eval_results.json", results)
        report = summary.write_run_summary(
            self.output, self.rows, max_steps=self.options["max_steps"]
        )
        print(summary.markdown_report(report))
        self.coverage("passed")


@contextmanager
def static_run(plan, *, egl=False):
    output = Path(plan["output_dir"])
    overrides = static_environment(
        plan["gpu"],
        egl=egl,
        libero_config_dir=plan["resources"].get("libero_config_dir"),
    )
    if plan["case_id"] == "lingbot_robotwin":
        overrides["PYTHONDONTWRITEBYTECODE"] = "1"
    with (
        case_run.run_context(plan, overrides) as manifest,
        (output / "episodes.jsonl").open("x") as ledger,
        (output / "requests.jsonl").open("x") as requests,
    ):
        run = StaticRun(manifest, ledger, requests)
        try:
            with run.progress:
                yield run
            run.finish()
        except BaseException as error:
            run.coverage("failed", f"{type(error).__name__}: {error}")
            raise
