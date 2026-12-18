from collections.abc import Mapping, Sequence
from typing import Any


def step_without_render(env, action):
    """Skip just the render inside one Isaac Lab control step (decimation 1)."""
    native = env.unwrapped
    sim = native.cfg.sim
    previous = sim.render_interval
    # Isaac Lab increments this counter before testing the render interval.
    sim.render_interval = native._sim_step_counter + 2
    try:
        env.step(action)
    finally:
        sim.render_interval = previous


def camera_is_requested(name: str, camera_names: set[str] | None) -> bool:
    return camera_names is None or name in camera_names


def select_requested_camera_sensors(
    sensors: Mapping[str, Any], camera_names: set[str] | None
) -> dict[str, Any]:
    return {
        name: sensor
        for name, sensor in sensors.items()
        if camera_is_requested(name, camera_names)
    }


def select_native_camera_outputs(
    outputs: Mapping[str, Any], views: Sequence[str]
) -> dict[str, Any]:
    native_views = {
        "semantic_segmentation" if view == "seg" else view for view in views
    }
    return {name: value for name, value in outputs.items() if name in native_views}


def configure_rgb(scene, policy_cameras, record):
    """Retain video views only for recording. Disable unused annotators at creation."""
    missing = set(policy_cameras) - scene.keys()
    if missing:
        raise ValueError(f"Missing DOM cameras: {sorted(missing)}")
    for name, settings in list(scene.items()):
        if not isinstance(settings, dict) or not str(
            settings.get("class_type")
        ).startswith("isaaclab.sensors.camera"):
            continue
        if record or name in policy_cameras:
            settings["data_types"] = ["rgb"]
        else:
            del scene[name]
