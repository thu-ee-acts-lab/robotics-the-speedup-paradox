"""Weight-free Cosmos action timing on the LIBERO and RoboCasa input layouts."""

from robotics_bench import measurement as timing


def measure(args, suite):
    cameras, horizon = {"libero": (2, 16), "robocasa": (3, 32)}[suite]
    t = 2 * cameras + 5
    work = timing.workload(
        args,
        forward_path="Wan2.1.encode + conditioned DiT sampling",
        suite=suite,
        dtype="bfloat16",
        cameras=cameras,
        proprio_dim=9,
        raw_video_shape=[1, 3, 1 + 4 * (t - 1), 224, 224],
        latent_shape=[1, 16, t, 28, 28],
        text_shape=[1, 512, 1024],
        output_shape=[1, 16, t, 28, 28],
        action_shape=[1, horizon, 7],
        attn_backend=args.attn_backend,
    )
    output = timing.prepare_output(args, work)
    if output is None:
        return
    device = timing.torch_device(args)
    import torch
    from robotics_bench.models.cosmos.standalone import build_cosmos_net
    from robotics_bench.models.cosmos.action_benchmark import (
        CosmosAction,
        measure_steps,
    )

    _, backend, net = build_cosmos_net(
        attn_backend=args.attn_backend,
        device="cuda:0",
        conditioned=True,
        seed=args.seed,
    )
    torch.manual_seed(args.seed + 1)
    policy = CosmosAction(
        net, suite=suite, device="cuda:0", steps=args.sampling_steps[0]
    )
    work["attn_backend"] = backend
    work["dit_parameters"] = sum(x.numel() for x in net.parameters())
    work["encoder_parameters"] = sum(
        x.numel() for x in policy.tokenizer.model.model.parameters()
    )
    rows = measure_steps(policy, args)
    timing.save_profile(output, args, work, device, rows)
