"""CPU-only unit tests for CosmosEngine loading, preprocessing, and inference."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
import weakref

import pytest


def engine_api():
    return importlib.import_module("robotics_bench.static.engines.cosmos")


def test_module_import_does_not_load_optional_dependencies():
    source = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import robotics_bench.static.engines.cosmos; "
        "assert not any(k in sys.modules for k in "
        "('torch', 'numpy', 'cosmos_policy', 'libero'))"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", code, str(source)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_libero_import_context_restores_process_state(tmp_path):
    module = engine_api()
    argv, path, cwd = sys.argv, sys.path[:], Path.cwd()
    with pytest.raises(RuntimeError, match="import failure"):
        with module._libero_import_context(tmp_path):
            assert sys.argv == ["robotics_bench_libero"]
            assert sys.path[0] == str(tmp_path)
            assert Path.cwd() == tmp_path
            raise RuntimeError("import failure")
    assert sys.argv is argv
    assert sys.path == path
    assert Path.cwd() == cwd


@pytest.fixture
def native_boundary(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    module = engine_api()
    source = tmp_path / "source"
    (source / "cosmos_policy/config").mkdir(parents=True)
    (source / "cosmos_policy/config/config.py").write_text("")
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    vae = tmp_path / "vae.pt"
    vae.touch()
    stats = tmp_path / "statistics.json"
    stats.write_text(
        json.dumps(
            {
                "actions_min": [-1] * 7,
                "actions_max": [1] * 7,
                "proprio_min": [-1] * 9,
                "proprio_max": [1] * 9,
            }
        )
    )
    embeddings = tmp_path / "embeddings.pkl"
    embeddings.write_bytes(
        pickle.dumps({"pick up cup": np.zeros((1, 512, 1024), dtype=np.float32)})
    )

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            return self

    model = FakeModel()
    calls = []

    def load_model(**kwargs):
        calls.append(("load", kwargs, sys.argv[:], Path.cwd()))
        return model, SimpleNamespace()

    def get_action(cfg, loaded, dataset_stats, obs, embedding, **kwargs):
        calls.append(("action", cfg, obs, embedding, kwargs))
        return {"actions": np.ones((16, 7), dtype=np.float64)}

    backend = SimpleNamespace(
        checkpoint_registry=SimpleNamespace(get_checkpoint_path=lambda path: path),
        np=np,
        torch=SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
        utils=SimpleNamespace(get_action=get_action, DEVICE="cuda:0"),
        loader=SimpleNamespace(load_model_from_checkpoint=load_model),
        constants=SimpleNamespace(
            ROBOT_PLATFORM="LIBERO", NUM_ACTIONS_CHUNK=16, ACTION_DIM=7, PROPRIO_DIM=9
        ),
    )
    monkeypatch.setattr(module, "_import_native", lambda: backend)
    engine = module.CosmosEngine(source, checkpoint, stats, embeddings, vae)
    return SimpleNamespace(
        engine=engine,
        np=np,
        module=module,
        backend=backend,
        calls=calls,
        audit=tmp_path / "load.json",
    )


def _observation(np):
    return {
        "primary_image": np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
        "wrist_image": np.arange(18, 36, dtype=np.uint8).reshape(2, 3, 3),
        "proprio": np.arange(9, dtype=np.float64),
    }


def test_load_uses_native_config_vae_override_and_restores_argv(native_boundary):
    argv_before = sys.argv[:]
    native_boundary.engine.load(["pick up cup"], native_boundary.audit)
    assert sys.argv == argv_before
    kind, kwargs, seen_argv, seen_cwd = native_boundary.calls[0]
    assert kind == "load"
    assert seen_argv == ["robotics_bench_libero"]
    assert seen_cwd == native_boundary.engine.source
    assert kwargs["experiment_opts"] == [
        "model.config.tokenizer.vae_pth=" + str(native_boundary.engine.vae_checkpoint)
    ]
    assert json.loads(native_boundary.audit.read_text())["status"] == "passed"


def test_infer_flips_once_and_releases_native_result(native_boundary):
    np = native_boundary.np
    native_boundary.engine.load(["pick up cup"], native_boundary.audit)
    native_boundary.engine.reset(("libero_object", 0, 0))

    class Latent:
        pass

    held = []

    def get_action(cfg, loaded, dataset_stats, obs, embedding, **kwargs):
        native_boundary.calls.append(("action", obs, kwargs))
        latent = Latent()
        held.append(weakref.ref(latent))
        return {"actions": np.ones((16, 7), dtype=np.float64), "latent": latent}

    native_boundary.backend.utils.get_action = get_action
    obs = _observation(np)
    actions = native_boundary.engine.infer_chunk(obs, "pick up cup", 195)
    assert actions.shape == (16, 7)
    _, passed_obs, passed_kwargs = native_boundary.calls[-1]
    assert np.array_equal(passed_obs["primary_image"], obs["primary_image"][::-1])
    assert np.array_equal(passed_obs["wrist_image"], obs["wrist_image"][::-1])
    assert passed_kwargs["seed"] == 195
    assert held[0]() is None


def test_robocasa_uses_three_views_and_32_actions(native_boundary):
    np = native_boundary.np
    engine = native_boundary.module.CosmosEngine(
        native_boundary.engine.source,
        native_boundary.engine.checkpoint,
        native_boundary.engine.dataset_stats,
        native_boundary.engine.text_embeddings,
        native_boundary.engine.vae_checkpoint,
        suite="robocasa",
    )
    native_boundary.backend.utils.get_action = lambda *a, **k: {
        "actions": np.ones((32, 7), dtype=np.float64)
    }
    engine.load(None, native_boundary.audit)
    engine.reset(("TurnOffMicrowave", 0, 0))
    obs = {**_observation(np), "secondary_image": _observation(np)["primary_image"]}
    actions = engine.infer_chunk(obs, "pick up cup", 195)
    assert actions.shape == (32, 7)
    assert engine.image_keys == ("primary_image", "secondary_image", "wrist_image")


def test_missing_task_embedding_fails_before_model_load(native_boundary):
    with pytest.raises(ValueError, match="missing text embeddings"):
        native_boundary.engine.load(["unknown instruction"], native_boundary.audit)
    assert native_boundary.calls == []
