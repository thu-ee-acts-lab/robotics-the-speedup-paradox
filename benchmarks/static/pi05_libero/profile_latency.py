"""Profile π0.5 model forward latency with prepared device inputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402


def parser():
    cli, _ = timing.profile_parser(__doc__, steps=[10])
    return cli


def measure(args):
    plan = timing.workload(
        args,
        forward_path="PI05Pytorch.sample_actions",
        output_shape=[1, 50, 32],
        image_shape=[1, 3, 224, 224],
        image_masks=[True, True, False],
        text_tokens=200,
    )
    output = timing.prepare_output(args, plan)
    if output is None:
        return
    device = timing.torch_device(args)
    from robotics_bench.models.pi05.benchmark import build

    model, call, meta = build(
        steps=args.sampling_steps[0], device="cuda:0", seed=args.seed
    )
    plan["architecture"] = meta["architecture"]
    plan["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    rows = timing.cuda_sweep(args, lambda n: call(num_steps=n), plan["output_shape"])
    timing.save_profile(output, args, plan, device, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "pi05_libero", argv)


if __name__ == "__main__":
    raise SystemExit(main())
