"""Offline DynamicVLA inference engine for the DOM dynamic benchmark."""

from collections import deque
import copy
from dataclasses import fields
import json
from queue import Empty
import time
from pathlib import Path


class DynamicVLAEngine:
    def __init__(
        self,
        checkpoint,
        streaming=False,
        device="cuda:0",
        num_steps=None,
        rotation="euler",
        seed=None,
        virtual=False,
        extra_delay_ms=0.0,
        target_latency_ms=None,
        measure_inference=False,
        episode_seed_mode=False,
        fast_cache=False,
    ):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        if rotation not in ("quat", "rotvec", "euler"):
            raise ValueError("Unsupported action rotation representation")
        self.seed = seed
        self.virtual = virtual
        self.use_worker = streaming and not virtual
        self.extra_delay_ms = extra_delay_ms
        self.target_latency_ms = target_latency_ms
        self.measure_inference = measure_inference
        self.episode_seed_mode = episode_seed_mode
        self.fast_cache = fast_cache
        self.rotation = rotation
        self.streaming = bool(streaming)
        self.device = str(device)
        self.num_steps = num_steps
        self.policy = None
        self.episode_id = -1
        self._events = []
        self._counts = {}
        self._action_calls = 0
        self.first_window = None

    def load(self):
        if self.policy is not None:
            return self
        raw = json.loads((self.checkpoint / "config.json").read_text())
        import torch

        if self.seed is not None:
            torch.manual_seed(self.seed)
        from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
        from robotics_bench.models.dynamicvla.configuration_dynamicvla import (
            DynamicVLAConfig,
        )
        from robotics_bench.models.dynamicvla.modeling_dynamicvla import (
            DynamicVLAPolicy,
        )

        kwargs = {
            k: v
            for k, v in raw.items()
            if k in {f.name for f in fields(DynamicVLAConfig)} and v is not None
        }
        for name in ("input_features", "output_features"):
            kwargs[name] = {
                k: PolicyFeature(type=FeatureType(v["type"]), shape=tuple(v["shape"]))
                for k, v in raw[name].items()
            }
        if "normalization_mapping" in kwargs:
            kwargs["normalization_mapping"] = {
                k: NormalizationMode(v)
                for k, v in kwargs["normalization_mapping"].items()
            }
        # LeRobot 0.3 validates only backend names, not indexed Torch devices.
        device_type = torch.device(self.device).type
        kwargs.update(device=device_type, enable_streaming=self.use_worker)
        if self.num_steps is not None:
            kwargs["num_steps"] = self.num_steps
        config = DynamicVLAConfig(**kwargs)
        if config.device != device_type:
            raise RuntimeError(f"Requested device {self.device} is unavailable")
        config.device = self.device
        config.runtime_seed = self.seed
        config.extra_delay_ms = self.extra_delay_ms
        config.target_latency_ms = self.target_latency_ms
        config.measure_inference = self.measure_inference
        config.episode_seed_mode = self.episode_seed_mode
        config.disable_dt_scale_sleep = (
            self.virtual or self.target_latency_ms is not None
        )
        self._offsets = (raw.get("delta_timestamps") or {}).get("observation", [0])
        if len(self._offsets) != config.n_obs_steps or any(
            type(x) is not int or x > 0 for x in self._offsets
        ):
            raise ValueError(
                "Observation timestamps must be nonpositive integer indices matching n_obs_steps"
            )
        action_dim = config.action_feature.shape[0]
        expected_action_dim = 8 if self.rotation == "quat" else 7
        if action_dim != expected_action_dim:
            raise ValueError(
                f"{self.rotation} rotation requires action dimension {expected_action_dim}, got {action_dim}"
            )
        if raw.get("rotation") not in (None, self.rotation):
            raise ValueError("Requested rotation conflicts with checkpoint metadata")
        self._history = deque(maxlen=1 - min(self._offsets))
        if self.streaming and config.n_action_steps != config.chunk_size:
            raise ValueError("Streaming requires n_action_steps == chunk_size")
        if self.use_worker:
            self.policy = DynamicVLAPolicy.get_streaming_model(
                str(self.checkpoint), config
            )
        else:
            self.policy = (
                DynamicVLAPolicy.from_pretrained(
                    str(self.checkpoint), config=config, local_files_only=True
                )
                .eval()
                .to(self.device)
            )
        self.reset(episode_id=0)
        return self

    def _record_events(self, events):
        for event in events:
            if event["kind"] == "chunk_generated":
                episode = str(event["episode_id"])
                self._counts[episode] = self._counts.get(episode, 0) + 1
            self._events.append(event)

    def drain_events(self):
        if self.policy is not None:
            from robotics_bench.models.dynamicvla.streaming import drain

            self._record_events(drain(self.policy))
        result, self._events = self._events, []
        return result

    def reset(self, episode_id=None):
        if episode_id is None:
            episode_id = self.episode_id + 1
        from robotics_bench.models.dynamicvla.streaming import (
            drain,
            reset_episode,
            seed_rng,
        )

        self._record_events(drain(self.policy))
        if self.use_worker:
            self._record_events(reset_episode(self.policy, episode_id))
        self.policy.reset()
        if self.seed is not None and (
            episode_id == 0 or (episode_id > 0 and self.episode_seed_mode)
        ):
            seed_rng(self.seed + episode_id)
        self.policy._episode_id = episode_id
        self.episode_id = episode_id
        self._history.clear()
        self._valid_observations = 0
        self._action_calls = 0
        self.first_window = None

    def process(self, observation):
        """Dispatch a sensor sample. A streaming worker replies through poll_chunk."""
        if self.use_worker:
            return self.submit(observation)
        source = dict(
            episode_id=self.episode_id, observation_index=observation["index"]
        )
        if self.virtual:
            return self.submit(observation) or source
        action = self.select_action(observation)
        if action is None:
            return None
        if action.shape != (1, 8):
            raise ValueError("Expected one DOM pose")
        return dict(source, action=action, **self.last_action_metadata)

    def warmup(self, observation, timeout):
        """Run one real observation through the configured path, then fence episode 0."""
        self.reset(-1)
        packet = self.process(observation)
        deadline = time.monotonic() + timeout
        while packet is None and self.use_worker:
            if time.monotonic() >= deadline:
                raise TimeoutError("DynamicVLA warmup timed out")
            time.sleep(0.001)
            packet = self.poll_chunk()
        if packet is None:
            raise RuntimeError("DynamicVLA warmup did not produce an action")
        self.reset(0)
        self._events.clear()
        self._counts.clear()
        return packet

    def remember(self, observation):
        if observation.get("episode_id", self.episode_id) != self.episode_id:
            raise ValueError("Observation episode_id does not match engine reset")
        if self._history and observation["index"] <= self._history[-1]["index"]:
            raise ValueError("Observation indices must increase within an episode")
        self._history.append(copy.deepcopy(observation))
        self._valid_observations += 1

    def _batch(self, observation):
        self.remember(observation)
        if (
            self.episode_id >= 0 and self._valid_observations <= 3
        ) or not observation.get("predict", True):
            return None
        # Offsets are simulator steps, even when transport skips a message.
        selected = [
            next(
                (
                    frame
                    for frame in reversed(self._history)
                    if frame["index"] <= observation["index"] + offset
                ),
                self._history[0],
            )
            for offset in self._offsets
        ]
        if self.first_window is None:
            self.first_window = selected
        self._action_calls += 1
        if self.virtual:
            self._window_indices = [frame["index"] for frame in selected]
        return self._transform(selected)

    def _transform(self, frames):
        from robotics_bench.models.dynamicvla.preprocessing import (
            transform_observations,
        )

        batch = transform_observations(
            frames,
            self.rotation,
            self.policy.config.input_features,
            "cpu" if self.use_worker else self.device,
        )
        batch["_episode_id"] = self.episode_id
        return batch

    def _absolute_poses(self, actions):
        import numpy as np
        from robotics_bench.models.dynamicvla.rotations import get_quaternion

        values = actions.detach().cpu().numpy()
        result = np.concatenate(
            [
                values[:, :3],
                get_quaternion(values[:, 3:-1], self.rotation),
                values[:, -1:],
            ],
            axis=-1,
        )
        if result.shape[1] != 8 or not np.isfinite(result).all():
            raise ValueError("Expected finite DOM poses with quaternion and gripper")
        return result

    def select_action(self, observation):
        """Native single-action API. Only a new generation pays the delay."""
        from robotics_bench.models.dynamicvla.streaming import release_generation

        if (
            self.fast_cache
            and observation.get("predict", True)
            and self.policy.has_cached_action()
        ):
            # Keep raw history for the next refill, including frames skipped by the transport.
            self.remember(observation)
            self._action_calls += 1
            return self._absolute_poses(self.policy.pop_cached_action())
        batch = self._batch(observation)
        if batch is None:
            return None
        started = time.perf_counter()
        events = self.policy.generation_events
        count = len(events)
        action = self.policy.select_action(batch)
        if action is None:
            return None
        result = self._absolute_poses(action)
        if not self.use_worker and len(events) > count:
            release_generation(events[-1], self.policy.config, started)
        return result

    def _predict_poses(self, batch):
        state = batch["observation.state"][:, -1:, :]
        actions = self.policy.predict_action_chunk(batch)
        if self.policy.config.use_delta_action:
            dim = actions.shape[-1] - 1
            actions[..., :dim] += state[..., :dim]
        return self._absolute_poses(actions[0])

    def infer_chunk(self, frames):
        """Replay one raw observation window without the control loop or pacing."""
        poses = self._predict_poses(self._transform(frames))
        self.policy.generation_events.clear()
        return poses

    def submit(self, observation):
        """Publish the latest frame to the worker or generate a virtual-clock reply."""
        from robotics_bench.models.dynamicvla.streaming import release_generation

        batch = self._batch(observation)
        if batch is None:
            return None
        if self.use_worker:
            batch["_sampling_steps"] = self.policy.config.num_steps
            self.policy.q_in["obs"] = (batch, None)
            return None

        # Virtual replay waits for the host here without advancing simulation time.
        started = time.perf_counter()
        chunk = self._predict_poses(batch)[: self.policy.config.n_action_steps]
        event = self.policy.generation_events[-1]
        event["observation_indices"] = self._window_indices
        release_generation(event, self.policy.config, started)
        return dict(
            episode_id=self.episode_id,
            observation_index=observation["index"],
            chunk_id=event["chunk_id"],
            chunk=chunk,
        )

    def poll_chunk(self):
        """Forward complete predictions independently of incoming camera frames."""
        from robotics_bench.models.dynamicvla.streaming import check_worker

        check_worker(self.policy)
        try:
            packet = self.policy.q_out.get_nowait()
        except Empty:
            return None
        if packet["episode_id"] != self.episode_id:
            return None
        return dict(
            episode_id=self.episode_id,
            observation_index=packet["index"],
            chunk_id=packet["chunk_id"],
            chunk=self._absolute_poses(packet["actions"][:, 0]),
        )

    @property
    def last_action_metadata(self):
        return self.policy.last_action_metadata

    def describe(self):
        result = {
            "engine": "dynamicvla",
            "checkpoint": str(self.checkpoint),
            "streaming": self.streaming,
            "virtual": self.virtual,
            "rotation": self.rotation,
            "seed": self.seed,
            "device": self.device,
            "episode_id": self.episode_id,
            "generated_chunks_by_episode": dict(self._counts),
            "action_selection_calls": self._action_calls,
            "initial_dummy_observations": 3,
            "source": "robotics_bench.models.dynamicvla",
        }
        if self.policy is not None:
            result.update(
                n_obs_steps=self.policy.config.n_obs_steps,
                chunk_size=self.policy.config.chunk_size,
                n_action_steps=self.policy.config.n_action_steps,
                num_steps=self.policy.config.num_steps,
                rotation=self.rotation,
                use_delta_action=self.policy.config.use_delta_action,
            )
        return result

    def finish_episode(self):
        """Wait for an in-flight generation and collect its evidence at terminal."""
        if self.policy is not None and self.use_worker:
            from robotics_bench.models.dynamicvla.streaming import reset_episode

            self._record_events(reset_episode(self.policy, self.episode_id))
        return self.drain_events()

    def close(self):
        if self.policy is not None:
            from robotics_bench.models.dynamicvla.streaming import close

            try:
                # Retain events for a subsequent drain_events() call after close.
                self._events.extend(self.finish_episode())
            finally:
                close(self.policy)
                self.policy = None
