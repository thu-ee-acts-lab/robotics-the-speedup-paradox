"""Cosmos policy setup and rollout shared by LIBERO and RoboCasa."""

from contextlib import closing, contextmanager
from pathlib import Path

from robotics_bench.optimizations.entry import add_arguments, configuration, from_dict
from .engines.cosmos import CosmosEngine, resolve_cosmos_assets
from .paper_async import add_schedule_arguments, paper_async_contract, schedule_options
from .runner import run_episode


def add_cosmos_arguments(parser):
    parser.add_argument("--cosmos-source", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Policy directory or .pt file"
    )
    parser.add_argument("--vae-checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-stats", type=Path)
    parser.add_argument("--text-embeddings", type=Path)
    add_arguments(parser)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu", help="Physical GPU index or UUID")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--env-seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument("--video-fps", type=float, default=30.0)
    parser.add_argument("--dry-run", action="store_true")
    add_schedule_arguments(
        parser, execute_horizon=16, sampling_steps=5, action_time_ms=50.0
    )


def cosmos_plan(args, *, suite, action_horizon, step_limit):
    output = args.output_dir.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Output directory already exists: {output}")
    if not args.dry_run and args.gpu is None:
        raise ValueError("Actual execution requires --gpu")
    if args.episodes < 1 or args.execute_horizon > action_horizon:
        raise ValueError(
            "Require positive episodes and execute_horizon <= action_horizon"
        )
    checkpoint, stats, embeddings = resolve_cosmos_assets(
        args.checkpoint, args.dataset_stats, args.text_embeddings
    )
    options = {
        **schedule_options(args),
        "episodes": args.episodes,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "max_steps": args.max_steps if args.max_steps is not None else step_limit,
        "action_horizon": action_horizon,
        "settle_steps": 10,
        "model_runtime": args.model_runtime,
        "optimizations": configuration(args, model="cosmos").to_dict(),
        "record_video": args.record_video,
        "video_fps": args.video_fps,
    }
    return {
        "case_id": f"cosmos_{suite}",
        "output_dir": str(output.resolve()),
        "gpu": args.gpu,
        "resources": {
            "cosmos_source": str(args.cosmos_source.expanduser().resolve()),
            "checkpoint": str(checkpoint),
            "dataset_stats": str(stats),
            "text_embeddings": str(embeddings),
            "vae_checkpoint": str(args.vae_checkpoint.expanduser().resolve()),
        },
        "options": options,
        "paper_async": paper_async_contract(options),
    }


@contextmanager
def load_engine(run, *, suite, descriptions=None, engine_type=CosmosEngine):
    assets, options = run.manifest["resources"], run.options
    engine = engine_type(
        assets["cosmos_source"],
        assets["checkpoint"],
        assets["dataset_stats"],
        assets["text_embeddings"],
        assets["vae_checkpoint"],
        suite=suite,
        config_name=options.get("model_config"),
        num_inference_steps=options["sampling_steps"],
        action_horizon=options["action_horizon"],
    )
    with closing(engine):
        engine.load(descriptions, run.output / "checkpoint-load.json")
        engine.configure_optimizations(
            from_dict(options["optimizations"]), runtime=options["model_runtime"]
        )
        run.manifest["engine"] = engine.metadata
        run.save_manifest()
        yield engine


def rollout(run, engine, simulator, item, *, on_request=None):
    options = run.options
    row = run_episode(
        engine,
        simulator,
        task=item["task"],
        init_state_id=item["init_state_id"],
        env_seed=item["env_seed"],
        sampling_seed=options["seed"],
        max_steps=options["max_steps"],
        execute_horizon=options["execute_horizon"],
        schedule=options["schedule"],
        overlap_actions=options["overlap_actions"],
        on_frame=run.frames(item),
        on_request=on_request or run.events(item),
    )
    row["control_dt_seconds"] = simulator.control_dt
    return row
