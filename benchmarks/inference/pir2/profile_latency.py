"""Profile πR² model forward latency with prepared device inputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402


def parser():
    cli, _ = timing.profile_parser(__doc__, steps=[1])
    return cli


def measure(args):
    if args.sampling_steps != [1]:
        raise ValueError("piR2 implements one streaming DiT update per call")
    plan = timing.workload(
        args,
        forward_path="PiR2Model.predict_action",
        cache_hit=False,
        output_shape=[1, 40, 132],
    )
    output = timing.prepare_output(args, plan)
    if output is None:
        return
    device = timing.torch_device(args)
    from robotics_bench.models.pir2.benchmark import build

    model, call, meta = build(
        "pir2",
        steps=args.sampling_steps[0],
        device="cuda:0",
        seed=args.seed,
    )
    plan["architecture"] = meta["architecture"]
    plan["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    rows = timing.cuda_sweep(args, lambda n: call(), plan["output_shape"])
    timing.save_profile(output, args, plan, device, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "pir2", argv)


if __name__ == "__main__":
    raise SystemExit(main())
