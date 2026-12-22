"""Profile the Cosmos RoboCasa action policy without weights or a simulator."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402
from robotics_bench.static.engines import cosmos_latency  # noqa: E402


def parser():
    cli, measure = timing.profile_parser(__doc__, steps=[5])
    measure.add_argument(
        "--attn-backend",
        choices=("torch", "transformer_engine", "auto"),
        default="torch",
    )
    return cli


def measure(args):
    cosmos_latency.measure(args, "robocasa")


def main(argv=None):
    return timing.run_cli(parser(), measure, "cosmos_robocasa", argv)


if __name__ == "__main__":
    raise SystemExit(main())
