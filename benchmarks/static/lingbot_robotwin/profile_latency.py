"""Benchmark LingBot-VA on synthetic RoboTwin observations without trained weights."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402
from robotics_bench.static.engines import lingbot_latency  # noqa: E402


def parser():
    cli, measure = timing.profile_parser(__doc__, steps=[50])
    measure.add_argument(
        "--lingbot-source",
        type=Path,
        required=True,
        help="Local LingBot-VA source checkout",
    )
    measure.add_argument(
        "--video-steps",
        type=int,
        default=25,
        help="Denoising steps on the video branch",
    )
    measure.add_argument(
        "--cpu-offload", action="store_true", help="Run streaming VAE encoders on CPU"
    )
    return cli


def measure(args):
    plan = timing.workload(args, **lingbot_latency.describe(args))
    output = timing.prepare_output(args, plan)
    if output is None:
        return
    device = timing.torch_device(args)
    rows = lingbot_latency.benchmark(args, plan, output)
    timing.save_profile(output, args, plan, device, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "lingbot_robotwin", argv)


if __name__ == "__main__":
    raise SystemExit(main())
