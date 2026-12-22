"""Profile Ψ₀ model forward latency with prepared device inputs."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robotics_bench import measurement as timing  # noqa: E402


def parser():
    cli, measure = timing.profile_parser(__doc__, steps=[10])
    measure.add_argument("--variant", choices=("wbc", "sonic"), default="wbc")
    return cli


def measure(args):
    sonic = args.variant == "sonic"
    plan = timing.workload(
        args,
        forward_path="Psi0Model.predict_action",
        variant=args.variant,
        output_shape=[1, 30, 78 if sonic else 36],
        state_dim=43 if sonic else 36,
    )
    output = timing.prepare_output(args, plan)
    if output is None:
        return
    device = timing.torch_device(args)
    from robotics_bench.models.psi0.benchmark import build

    model, call, meta = build(
        "psi0_sonic" if sonic else "psi0",
        steps=args.sampling_steps[0],
        device="cuda:0",
        seed=args.seed,
    )
    plan["architecture"] = meta["architecture"]
    plan["parameter_dtypes"] = sorted({str(p.dtype) for p in model.parameters()})
    rows = timing.cuda_sweep(args, lambda n: call(num_steps=n), plan["output_shape"])
    timing.save_profile(output, args, plan, device, rows)


def main(argv=None):
    return timing.run_cli(parser(), measure, "psi0", argv)


if __name__ == "__main__":
    raise SystemExit(main())
