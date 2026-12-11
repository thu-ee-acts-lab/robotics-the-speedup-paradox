#!/usr/bin/env python3
"""Download or reuse local model and dataset resources for static benchmark cases."""

import argparse
from fnmatch import fnmatch
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from robotics_bench.case_run import write_json  # noqa: E402

LIBERO_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ASSET_DIRECTORIES = (
    "articulated_objects",
    "scenes",
    "stable_hope_objects",
    "stable_scanned_objects",
    "textures",
    "turbosquid_objects",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--case",
        choices=("cosmos_libero", "pi05_libero", "cosmos_robocasa"),
        required=True,
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("~/.cache/robotics"),
        help="Model/dataset cache directory; default ~/.cache/robotics",
    )
    parser.add_argument(
        "--with-dataset",
        action="store_true",
        help="Also download the case's training/calibration trajectories",
    )
    parser.add_argument(
        "--reuse",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Reuse a local resource directory without network access",
    )
    parser.add_argument(
        "--revision",
        action="append",
        default=[],
        metavar="NAME=REVISION",
        help="Override a resource's Hub revision (repeatable)",
    )
    parser.add_argument(
        "--libero-root",
        type=Path,
        help="Installed libero/libero directory containing bddl_files and init_files",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the offline plan; do not download or write anything",
    )
    return parser


def _overrides(values: list[str], allowed: set[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        name, separator, setting = value.partition("=")
        if not separator or not setting or name not in allowed or name in result:
            raise ValueError(
                f"Expected one NAME=VALUE per resource; available: {sorted(allowed)}"
            )
        result[name] = setting
    return result


def _resource(
    name: str,
    repo: str,
    required: list[str],
    *,
    patterns: list[str] | None = None,
    revision: str = "main",
    kind: str = "model",
) -> dict:
    return {
        "name": name,
        "repo_id": repo,
        "repo_type": kind,
        "revision": revision,
        "patterns": patterns or required,
        "required": required,
    }


def build_plan(args: argparse.Namespace) -> dict:
    root = args.root.expanduser().resolve()
    assets = Path.home() / ".cache/libero/assets"
    if args.case == "cosmos_robocasa" and args.libero_root:
        raise ValueError("--libero-root does not apply to cosmos_robocasa")

    if args.case == "cosmos_libero":
        resources = [
            _resource(
                "policy",
                "nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
                [
                    "Cosmos-Policy-LIBERO-Predict2-2B.pt",
                    "libero_dataset_statistics.json",
                    "libero_t5_embeddings.pkl",
                ],
                revision="cb689ec0e3347c13667d70a78a3447388f5c3bb8",
            ),
            _resource(
                "vae",
                "nvidia/Cosmos-Predict2-2B-Video2World",
                ["tokenizer/tokenizer.pth"],
                revision="f50c09f5d8ab133a90cac3f4886a6471e9ba3f18",
            ),
        ]
        dataset = _resource(
            "dataset",
            "nvidia/LIBERO-Cosmos-Policy",
            ["all_episodes/*.hdf5", "success_only/*.hdf5"],
            patterns=["*"],
            kind="dataset",
        )
    elif args.case == "cosmos_robocasa":
        resources = [
            _resource(
                "policy",
                "nvidia/Cosmos-Policy-RoboCasa-Predict2-2B",
                [
                    "Cosmos-Policy-RoboCasa-Predict2-2B.pt",
                    "robocasa_dataset_statistics.json",
                    "robocasa_t5_embeddings.pkl",
                ],
                revision="4b2a04c80d97202f86127ebec80461e8016ec1dc",
            ),
            _resource(
                "vae",
                "nvidia/Cosmos-Predict2-2B-Video2World",
                ["tokenizer/tokenizer.pth"],
                revision="f50c09f5d8ab133a90cac3f4886a6471e9ba3f18",
            ),
        ]
        dataset = _resource(
            "dataset",
            "nvidia/RoboCasa-Cosmos-Policy",
            ["all_episodes/*.hdf5", "success_only/*.hdf5"],
            patterns=["*"],
            kind="dataset",
        )
    else:
        resources = [
            _resource(
                "policy",
                "lerobot/pi05_libero_finetuned_v044",
                [
                    "config.json",
                    "model.safetensors",
                    "policy_preprocessor.json",
                    "policy_postprocessor.json",
                ],
                patterns=["*.json", "*.safetensors"],
                revision="dbf8a3f794a9c4297b44f40b752712f50073d945",
            ),
            _resource(
                "tokenizer",
                "google/paligemma-3b-pt-224",
                ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
                patterns=[
                    "tokenizer*",
                    "special_tokens_map.json",
                    "config.json",
                    "preprocessor_config.json",
                ],
            ),
        ]
        dataset = _resource(
            "dataset",
            "lerobot/libero",
            ["meta/info.json", "data/*.parquet"],
            patterns=["*"],
            kind="dataset",
            revision="a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4",
        )

    if args.case != "cosmos_robocasa":
        resources.append(
            _resource(
                "libero-assets",
                "jadechoghari/libero-assets",
                [f"{name}/*" for name in ASSET_DIRECTORIES],
                patterns=["*"],
            )
        )
    if args.with_dataset:
        resources.append(dataset)

    names = {item["name"] for item in resources}
    reuse = _overrides(args.reuse, names)
    revisions = _overrides(args.revision, names)
    if set(reuse) & set(revisions):
        raise ValueError("A reused resource cannot also request a Hub revision")

    for item in resources:
        name = item["name"]
        if name in revisions:
            item["revision"] = revisions[name]
        if name in reuse:
            item["reuse"] = str(Path(reuse[name]).expanduser().resolve())
        if name == "libero-assets":
            item["local_dir"] = str(assets)

    return {
        "case": args.case,
        "root": str(root),
        "resources": resources,
        "config_dir": str(root / "configs" / args.case),
        "libero_root": (
            str(args.libero_root.expanduser().resolve()) if args.libero_root else None
        ),
    }


def _required_names(resource: dict, names: list[str]) -> None:
    for pattern in resource["required"]:
        if not any(fnmatch(name, pattern) for name in names):
            raise ValueError(
                f"Missing required {resource['name']} file pattern: {pattern}"
            )


def _validate_file(path: Path) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Required file is missing or empty: {path}")
    with path.open("rb") as stream:
        if stream.read(100).startswith(b"version https://git-lfs.github.com/spec/"):
            raise ValueError(f"Git LFS pointer is not a downloaded resource: {path}")
    if path.suffix == ".json":
        json.loads(path.read_text())


def validate_local(resource: dict, directory: str | Path) -> list[str]:
    directory = Path(directory)
    names = [
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.is_file() and ".cache" not in p.relative_to(directory).parts
    ]
    _required_names(resource, names)
    selected = [n for n in names if any(fnmatch(n, p) for p in resource["patterns"])]
    for name in selected:
        _validate_file(directory / name)
    return selected


def download_resource(resource: dict, root: Path, hub) -> dict:
    info = hub.HfApi().repo_info(
        repo_id=resource["repo_id"],
        repo_type=resource["repo_type"],
        revision=resource["revision"],
        files_metadata=True,
    )
    files = [
        f
        for f in info.siblings
        if any(fnmatch(f.rfilename, p) for p in resource["patterns"])
    ]
    _required_names(resource, [f.rfilename for f in files])
    options = {"cache_dir": str(root / "hub")}
    if "local_dir" in resource:
        options["local_dir"] = resource["local_dir"]
    directory = Path(
        hub.snapshot_download(
            repo_id=resource["repo_id"],
            repo_type=resource["repo_type"],
            revision=info.sha,
            allow_patterns=[f.rfilename for f in files],
            **options,
        )
    )
    for file in files:
        _validate_file(directory / file.rfilename)
    validate_local(resource, directory)
    return {
        "name": resource["name"],
        "path": str(directory.resolve()),
        "origin": "huggingface",
        "repo_id": resource["repo_id"],
        "repo_type": resource["repo_type"],
        "requested_revision": resource["revision"],
        "resolved_revision": info.sha,
        "file_count": len(files),
        "bytes": sum((directory / f.rfilename).stat().st_size for f in files),
    }


def libero_paths(root: Path, dataset: Path, assets: Path) -> dict[str, str]:
    for suite in LIBERO_SUITES:
        bddl = list((root / "bddl_files" / suite).glob("*.bddl"))
        if len(bddl) != 10:
            raise ValueError(
                f"Expected 10 task BDDL files in {root / 'bddl_files' / suite}"
            )
    return {
        "benchmark_root": str(root),
        "bddl_files": str(root / "bddl_files"),
        "init_states": str(root / "init_files"),
        "datasets": str(dataset),
        "assets": str(assets),
    }


def _cli_flags(case: str, paths: dict[str, Path], config_dir: Path | None) -> dict:
    if case == "cosmos_libero":
        flags = {
            "--checkpoint": str(
                paths["policy"] / "Cosmos-Policy-LIBERO-Predict2-2B.pt"
            ),
            "--dataset-stats": str(paths["policy"] / "libero_dataset_statistics.json"),
            "--text-embeddings": str(paths["policy"] / "libero_t5_embeddings.pkl"),
            "--vae-checkpoint": str(paths["vae"] / "tokenizer/tokenizer.pth"),
        }
    elif case == "cosmos_robocasa":
        flags = {
            "--checkpoint": str(
                paths["policy"] / "Cosmos-Policy-RoboCasa-Predict2-2B.pt"
            ),
            "--dataset-stats": str(
                paths["policy"] / "robocasa_dataset_statistics.json"
            ),
            "--text-embeddings": str(paths["policy"] / "robocasa_t5_embeddings.pkl"),
            "--vae-checkpoint": str(paths["vae"] / "tokenizer/tokenizer.pth"),
        }
    else:
        flags = {
            "--checkpoint": str(paths["policy"]),
            "--tokenizer": str(paths["tokenizer"]),
        }
    if config_dir is not None:
        flags["--libero-config-dir"] = str(config_dir)
    return flags


def prepare(plan: dict, *, hub=None) -> dict:
    root = Path(plan["root"])
    config = None
    config_dir: Path | None = None
    if plan["libero_root"]:
        config = libero_paths(
            Path(plan["libero_root"]),
            root / "datasets",
            Path.home() / ".cache/libero/assets",
        )
        config_dir = Path(plan["config_dir"])

    results = []
    for resource in plan["resources"]:
        if "reuse" in resource:
            files = validate_local(resource, resource["reuse"])
            results.append(
                {
                    "name": resource["name"],
                    "path": resource["reuse"],
                    "origin": "local",
                    "resolved_revision": None,
                    "file_count": len(files),
                }
            )
        else:
            if hub is None:
                if os.environ.get("HF_HUB_OFFLINE", "").upper() in (
                    "1",
                    "ON",
                    "YES",
                    "TRUE",
                ):
                    raise ValueError(
                        "Online preparation requires HF_HUB_OFFLINE to be unset; use --reuse for offline resources"
                    )
                try:
                    import huggingface_hub as hub  # lazy import: optional download dep
                except ImportError as exc:
                    raise RuntimeError(
                        "Install download dependencies: python -m pip install -r tools/requirements-download.txt"
                    ) from exc
            print(
                f"Preparing {resource['name']}: {resource['repo_id']}", file=sys.stderr
            )
            results.append(download_resource(resource, root, hub))

    if config is not None and config_dir is not None:
        config_dir.mkdir(parents=True, exist_ok=True)
        write_json(config_dir / "config.yaml", config)

    paths = {item["name"]: Path(item["path"]) for item in results}
    report = {
        "status": "resources_prepared",
        "case": plan["case"],
        "resources": results,
        "cli_flags": _cli_flags(plan["case"], paths, config_dir),
    }
    report_path = root / "reports" / f"{plan['case']}.resources.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(report_path, report)
    return report


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        plan = build_plan(args)
        output = plan if args.dry_run else prepare(plan)
        print(json.dumps(output, indent=2))
        return 0
    except (ValueError, FileExistsError, RuntimeError, ImportError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
