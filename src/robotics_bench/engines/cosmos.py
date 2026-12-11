"""Optional Cosmos Policy engine for explicitly selected static cases."""

from contextlib import ExitStack, contextmanager, nullcontext
import gc
import importlib
import io
import json
import os
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace


BASE_CHECKPOINT_REFERENCES = (
    "checkpoints/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt",
    "hf://nvidia/Cosmos-Predict2-2B-Video2World/model-480p-16fps.pt",
)


def _find_single(directory: Path, pattern: str, label: str) -> Path:
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected 1 {label} matching {pattern!r} in {directory}, found {len(matches)}; pass it explicitly"
        )
    return matches[0]


def resolve_cosmos_assets(
    checkpoint: Path,
    dataset_stats: Path | None = None,
    text_embeddings: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Resolve Cosmos policy checkpoint, stats JSON, and T5 embeddings pickle.

    ``checkpoint`` may be a policy directory (auto-discovering ``*.pt``,
    ``*dataset_statistics.json``, and ``*t5_embeddings.pkl``) or a ``.pt`` file
    whose parent directory supplies any omitted companion files.
    """
    ckpt = checkpoint.expanduser().resolve()
    if not ckpt.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
    if ckpt.is_dir():
        policy_dir = ckpt
        ckpt = _find_single(policy_dir, "*.pt", "checkpoint")
    else:
        policy_dir = ckpt.parent
    stats = (
        dataset_stats.expanduser().resolve()
        if dataset_stats is not None
        else _find_single(policy_dir, "*dataset_statistics.json", "dataset_stats")
    )
    embeddings = (
        text_embeddings.expanduser().resolve()
        if text_embeddings is not None
        else _find_single(policy_dir, "*t5_embeddings.pkl", "text_embeddings")
    )
    for path in (ckpt, stats, embeddings):
        if not path.is_file():
            raise FileNotFoundError(f"Missing required Cosmos asset: {path}")
    return ckpt, stats, embeddings


@contextmanager
def _checkpoint_registration_context(registry, checkpoint):
    """Resolve the unused training base to the actual inference checkpoint.

    Native configuration resolves this one base reference during registration,
    before load_model_from_checkpoint overrides checkpoint.load_path. Binding
    it here avoids fetching unused training weights. Other references keep
    their original resolver; source files and cached weights are never edited.
    """
    original = registry.get_checkpoint_path
    bindings = []

    def resolve(reference):
        if reference in BASE_CHECKPOINT_REFERENCES:
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            bindings.append({"reference": reference, "path": str(checkpoint)})
            return str(checkpoint)
        return original(reference)

    registry.get_checkpoint_path = resolve
    try:
        yield bindings
    finally:
        registry.get_checkpoint_path = original
        # Restore aliases imported by native config modules during this scope.
        for name, module in list(sys.modules.items()):
            if (
                name.startswith("cosmos_policy.")
                and getattr(module, "get_checkpoint_path", None) is resolve
            ):
                module.get_checkpoint_path = original


@contextmanager
def _libero_import_context(source, suite="libero"):
    """Bind native LIBERO imports and config registration to the source root.

    Native experiment registration checks source-relative checkpoint paths
    before applying the caller's explicit checkpoint override. Run the serial
    import/load phase from that root and restore all process state afterward.
    """
    previous_argv = sys.argv
    previous_path = sys.path[:]
    previous_cwd = Path.cwd()
    sys.argv = ["robotics_bench_" + suite]
    sys.path.insert(0, str(source))
    try:
        os.chdir(source)
        yield
    finally:
        sys.argv = previous_argv
        sys.path[:] = previous_path
        os.chdir(previous_cwd)


def _import_native():
    return SimpleNamespace(
        np=importlib.import_module("numpy"),
        torch=importlib.import_module("torch"),
        constants=importlib.import_module("cosmos_policy.constants"),
        utils=importlib.import_module("cosmos_policy.experiments.robot.cosmos_utils"),
        loader=importlib.import_module(
            "cosmos_policy._src.predict2.utils.model_loader"
        ),
        checkpoint_registry=importlib.import_module(
            "cosmos_policy._src.imaginaire.utils.checkpoint_db"
        ),
    )


class _CPUUnpickler(pickle.Unpickler):
    """Read trusted user-supplied native Torch embedding pickles onto CPU."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            torch = importlib.import_module("torch")
            return lambda data: torch.load(
                io.BytesIO(data), map_location="cpu", weights_only=False
            )
        return super().find_class(module, name)


def _load_text_embeddings(path, descriptions, np):
    with path.open("rb") as stream:
        cache = _CPUUnpickler(stream).load()
    if not isinstance(cache, dict):
        raise ValueError("text embedding pickle must contain an instruction dictionary")
    if descriptions is None:
        descriptions = list(cache)
    if not descriptions or any(
        not isinstance(key, str) or not key.strip() for key in descriptions
    ):
        raise ValueError("text embeddings require nonempty instruction keys")
    missing = sorted(set(descriptions) - set(cache))
    if missing:
        raise ValueError(f"missing text embeddings for instructions: {missing}")
    embeddings = {}
    for description in descriptions:
        value = cache[description]
        if hasattr(value, "detach"):
            # NumPy does not support BF16; float32 represents BF16 values exactly.
            value = value.detach().cpu().float().numpy()
        value = np.array(value, copy=True)
        if (
            value.shape != (1, 512, 1024)
            or value.dtype.kind != "f"
            or not np.isfinite(value).all()
        ):
            raise ValueError(f"invalid T5 embedding for instruction {description!r}")
        embeddings[description] = value
    return embeddings


def _load_statistics(path, np):
    values = json.loads(path.read_text())
    stats = {key: np.asarray(value) for key, value in values.items()}
    for name, size in (("actions", 7), ("proprio", 9)):
        for bound in ("min", "max"):
            key = f"{name}_{bound}"
            value = stats.get(key)
            if (
                value is None
                or value.shape != (size,)
                or value.dtype.kind not in "fiu"
                or not np.isfinite(value).all()
            ):
                raise ValueError(f"invalid dataset statistics: {key}")
        difference = stats[f"{name}_max"] - stats[f"{name}_min"]
        if (difference < 0).any() or (name == "proprio" and (difference == 0).any()):
            raise ValueError(f"invalid dataset statistics range: {name}")
    return stats


class CosmosEngine:
    """Serial LIBERO action inference using explicit local Cosmos assets.

    Images are raw uint8 HWC simulator frames. Proprio is the native nine-value
    gripper-position / end-effector-position / quaternion representation.
    Model weights and immutable task embeddings survive reset; request latents
    and action history do not. CUDA and simulation remain optional dependencies.
    """

    def __init__(
        self,
        source,
        checkpoint,
        dataset_stats,
        text_embeddings,
        vae_checkpoint,
        *,
        config_name=None,
        num_inference_steps=5,
        action_horizon=None,
        suite="libero",
    ):
        cases = {
            "libero": (16, "cosmos_predict2_2b_480p_libero__inference_only"),
            "robocasa": (
                32,
                "cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
            ),
        }
        if suite not in cases:
            raise ValueError("Cosmos suite must be libero or robocasa")
        expected_horizon, default_config = cases[suite]
        if action_horizon is None:
            action_horizon = expected_horizon
        if type(action_horizon) is not int or action_horizon != expected_horizon:
            raise ValueError(
                f"Cosmos {suite.upper()} action_horizon must be {expected_horizon}"
            )
        config_name = config_name or default_config
        self.suite = suite
        self.image_keys = (
            ("primary_image", "wrist_image")
            if suite == "libero"
            else ("primary_image", "secondary_image", "wrist_image")
        )
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        self.source = Path(source).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.dataset_stats = Path(dataset_stats).expanduser().resolve()
        self.text_embeddings = Path(text_embeddings).expanduser().resolve()
        self.vae_checkpoint = Path(vae_checkpoint).expanduser().resolve()
        self.config_name = config_name
        self.num_inference_steps = num_inference_steps
        self.action_horizon = action_horizon
        self._optimization_stack = None
        self._model = None
        self._backend = None
        self._embeddings = {}
        self._stats = None
        self._episode_id = None
        self._cfg = SimpleNamespace(
            suite=suite,
            use_third_person_image=True,
            num_third_person_images=len(self.image_keys) - 1,
            use_wrist_image=True,
            num_wrist_images=1,
            use_proprio=True,
            normalize_proprio=True,
            unnormalize_actions=True,
            use_jpeg_compression=True,
            trained_with_image_aug=True,
            use_variance_scale=False,
            chunk_size=action_horizon,
        )
        self.metadata = {
            "engine": "cosmos_policy",
            "suite": suite,
            "source": str(self.source),
            "checkpoint": str(self.checkpoint),
            "vae_checkpoint": str(self.vae_checkpoint),
            "config_name": config_name,
            "num_inference_steps": num_inference_steps,
            "action_horizon": action_horizon,
        }

    def load(self, task_descriptions: list[str] | None, audit_path: Path | None = None):
        if self._model is not None:
            raise RuntimeError("CosmosEngine is already loaded")
        try:
            with _libero_import_context(self.source, self.suite):
                backend = _import_native()
                embeddings = _load_text_embeddings(
                    self.text_embeddings, task_descriptions, backend.np
                )
                stats = _load_statistics(self.dataset_stats, backend.np)
                with _checkpoint_registration_context(
                    backend.checkpoint_registry, self.checkpoint
                ):
                    model, _ = backend.loader.load_model_from_checkpoint(
                        experiment_name=self.config_name,
                        s3_checkpoint_dir=str(self.checkpoint),
                        config_file="cosmos_policy/config/config.py",
                        load_ema_to_reg=False,
                        experiment_opts=[
                            "model.config.tokenizer.vae_pth=" + str(self.vae_checkpoint)
                        ],
                    )
                model.eval()
                model = model.to(backend.utils.DEVICE)
            self._backend = backend
            self._model = model
            self._embeddings = embeddings
            self._stats = stats
            self.metadata["loaded_task_count"] = len(embeddings)
            if audit_path is not None:
                target = Path(audit_path).expanduser().resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps({"status": "passed"}, indent=2) + "\n")
        except BaseException:
            self.close()
            raise

    def configure_optimizations(self, config, *, runtime="owned"):
        """Select the local execution code and keep switches active until close."""
        if self._model is None:
            raise RuntimeError("Load Cosmos before configuring optimizations")
        if runtime == "native":
            if config.enabled or config.precision != "bf16":
                raise ValueError("Optimizations require the owned runtime")
            self.metadata["model_runtime"] = "native"
            return
        from robotics_bench.models.cosmos import cosmos_utils
        from robotics_bench.models.cosmos.runtime import bind_owned_runtime
        from robotics_bench.optimizations.cosmos import optimize_cosmos

        self.metadata["owned_runtime_bindings"] = bind_owned_runtime(self._model)
        self._backend.utils = cosmos_utils
        stack = ExitStack()
        try:
            report = stack.enter_context(optimize_cosmos(self._model, config))
        except BaseException:
            stack.close()
            raise
        self._optimization_stack = stack
        self.metadata["model_runtime"] = "owned"
        self.metadata["optimizations"] = report

    def reset(self, episode_id: tuple):
        self._episode_id = episode_id

    def infer_chunk(self, observation: dict, task: str, sampling_seed: int):
        np = self._backend.np
        native_observation = {
            name: observation[name][::-1].copy() for name in self.image_keys
        }
        native_observation["proprio"] = np.asarray(observation["proprio"]).copy()
        action_context = getattr(self._model, "_robotics_action_only_context", None)
        with (
            action_context(
                suite=self.suite,
                action_horizon=self.action_horizon,
                image_keys=self.image_keys,
                use_proprio=self._cfg.use_proprio,
            )
            if action_context is not None
            else nullcontext()
        ):
            result = self._backend.utils.get_action(
                self._cfg,
                self._model,
                self._stats,
                native_observation,
                self._embeddings[task],
                seed=sampling_seed,
                randomize_seed=False,
                num_denoising_steps_action=self.num_inference_steps,
                generate_future_state_and_value_in_parallel=False,
                batch_size=1,
            )
        try:
            actions = np.array(result["actions"], copy=True)
        finally:
            # Native result also owns generated latent, data_batch, and T5 CUDA tensors.
            del result
        self.metadata["action_dtype"] = str(actions.dtype)
        return actions

    def close(self):
        if self._optimization_stack is not None:
            self._optimization_stack.close()
            self._optimization_stack = None
        backend = self._backend
        self._model = None
        self._backend = None
        self._embeddings.clear()
        self._stats = None
        self._episode_id = None
        gc.collect()
        if backend is not None:
            empty_cache = getattr(backend.torch.cuda, "empty_cache", None)
            if empty_cache is not None and backend.torch.cuda.is_available():
                empty_cache()
