"""Fast GPU-resident preprocessing for Cosmos-Policy inference (LIBERO & RoboCasa).

Replaces per-call CPU torchvision resize (which stalls on OpenMP threads under
host contention), 41-frame CPU video concatenation, and 14+ per-call constant
H2D copies with:
  1. Cached GPU-resident constant batch fields (fps, padding_mask, 12 latent_idx,
     and BF16 T5 text embeddings for the active instruction).
  2. Pinned-memory H2D transfer of ONLY the 2 (LIBERO) or 3 (RoboCasa) raw
     camera images (~300-450 KB instead of ~6.2 MB).
  3. Batched GPU center_crop + resize(antialias=True) and in-place GPU scatter
     into a reusable zero-initialized (B, 3, T, 224, 224) uint8 video buffer.
"""

from __future__ import annotations

from contextlib import contextmanager

from ..patching import Patches


class _FastCosmosPreprocess:
    def __init__(self, *, prefix_only: bool = False):
        self.prefix_only = bool(prefix_only)
        self._const_cache: dict[tuple, dict] = {}
        self._text_cache: dict[tuple, object] = {}
        self._video_cache: dict[tuple, object] = {}
        self._pinned_cache: dict[tuple, object] = {}
        self._calls = 0

    def _get_text_gpu(self, task_label_or_embedding, batch_size: int, device, utils):
        import numpy as np
        import torch

        if isinstance(task_label_or_embedding, str):
            key = ("str", task_label_or_embedding, batch_size, str(device))
            cached = self._text_cache.get(key)
            if cached is None:
                emb = utils.get_t5_embedding_from_cache(task_label_or_embedding)
                cached = (
                    emb.repeat(batch_size, 1, 1)
                    .to(device=device, dtype=torch.bfloat16)
                    .contiguous()
                )
                self._text_cache[key] = cached
            return cached
        if isinstance(task_label_or_embedding, np.ndarray):
            # The rollout repeats one instruction across chunks. Keep one snapshot
            # per device and batch so even in-place input changes refresh the tensor.
            key = ("np", batch_size, str(device))
            cached = self._text_cache.get(key)
            if cached is not None and np.array_equal(
                cached[0], task_label_or_embedding
            ):
                return cached[1]
            embedding = task_label_or_embedding.copy()
            tensor = (
                torch.from_numpy(embedding)
                .repeat(batch_size, 1, 1)
                .to(device=device, dtype=torch.bfloat16)
                .contiguous()
            )
            self._text_cache[key] = (embedding, tensor)
            return tensor
        return (
            task_label_or_embedding.repeat(batch_size, 1, 1)
            .to(device=device, dtype=torch.bfloat16)
            .contiguous()
        )

    def _get_layout(self, cfg, model, batch_size: int, device, utils):
        import torch

        key = (
            cfg.suite,
            int(model.config.min_num_conditional_frames),
            int(batch_size),
            str(device),
        )
        cached = self._const_cache.get(key)
        if cached is not None:
            return cached

        t_factor = utils.COSMOS_TEMPORAL_COMPRESSION_FACTOR
        img_size = utils.COSMOS_IMAGE_SIZE
        if cfg.suite == "libero":
            # Latent frames: [0:blank, 1:proprio, 2:wrist, 3:primary, 4:action,
            #                 5:fut_prop, 6:fut_wrist, 7:fut_primary, 8:value]
            total_frames = 1 + 8 * t_factor
            prefix_slots = ((0, 1 + t_factor), (1, 1 + 2 * t_factor))
            all_slots = prefix_slots + ((0, 1 + 5 * t_factor), (1, 1 + 6 * t_factor))
            idx_map = dict(
                current_proprio_latent_idx=1,
                current_wrist_image_latent_idx=2,
                current_wrist_image2_latent_idx=-1,
                current_image_latent_idx=3,
                current_image2_latent_idx=-1,
                action_latent_idx=4,
                future_proprio_latent_idx=5,
                future_wrist_image_latent_idx=6,
                future_wrist_image2_latent_idx=-1,
                future_image_latent_idx=7,
                future_image2_latent_idx=-1,
                value_latent_idx=8,
            )
            cam_keys = ("wrist_image", "primary_image")
        elif cfg.suite == "robocasa":
            # Latent frames: [0:blank, 1:proprio, 2:wrist, 3:primary, 4:secondary, 5:action,
            #                 6:fut_prop, 7:fut_wrist, 8:fut_primary, 9:fut_secondary, 10:value]
            total_frames = 1 + 10 * t_factor
            prefix_slots = (
                (0, 1 + t_factor),
                (1, 1 + 2 * t_factor),
                (2, 1 + 3 * t_factor),
            )
            all_slots = prefix_slots + (
                (0, 1 + 6 * t_factor),
                (1, 1 + 7 * t_factor),
                (2, 1 + 8 * t_factor),
            )
            idx_map = dict(
                current_proprio_latent_idx=1,
                current_wrist_image_latent_idx=2,
                current_wrist_image2_latent_idx=-1,
                current_image_latent_idx=3,
                current_image2_latent_idx=4,
                action_latent_idx=5,
                future_proprio_latent_idx=6,
                future_wrist_image_latent_idx=7,
                future_wrist_image2_latent_idx=-1,
                future_image_latent_idx=8,
                future_image2_latent_idx=9,
                value_latent_idx=10,
            )
            cam_keys = ("wrist_image", "primary_image", "secondary_image")
        else:
            return None

        constants = {
            "dataset_name": "video_data",
            "fps": torch.full((batch_size,), 16, dtype=torch.bfloat16, device=device),
            "padding_mask": torch.zeros(
                (batch_size, 1, img_size, img_size), dtype=torch.bfloat16, device=device
            ),
            "num_conditional_frames": model.config.min_num_conditional_frames,
            **{
                k: torch.full((batch_size,), v, dtype=torch.int64, device=device)
                for k, v in idx_map.items()
            },
        }
        info = {
            "constants": constants,
            "total_frames": total_frames,
            "t_factor": t_factor,
            "cam_keys": cam_keys,
            "slots": prefix_slots if self.prefix_only else all_slots,
        }
        self._const_cache[key] = info
        return info

    def build_batch(
        self, cfg, model, dataset_stats, obs, task_label_or_embedding, batch_size, utils
    ):
        import numpy as np
        import torch
        import torchvision.transforms.functional as TVF
        from cosmos_policy.datasets.dataset_utils import (
            apply_jpeg_compression_np,
            resize_images,
        )

        device = next(model.parameters()).device
        layout = self._get_layout(cfg, model, batch_size, device, utils)
        if layout is None:
            return None

        img_size = utils.COSMOS_IMAGE_SIZE
        images = np.stack([obs[k] for k in layout["cam_keys"]], axis=0)
        utils.check_images_format(images)
        if cfg.use_jpeg_compression:
            images = apply_jpeg_compression_np(images, quality=95)
        if images.shape[1] != img_size or images.shape[2] != img_size:
            images = resize_images(images, img_size)

        pin_key = (images.shape, str(device))
        pinned = self._pinned_cache.get(pin_key)
        if pinned is None:
            pinned = torch.empty(images.shape, dtype=torch.uint8, pin_memory=True)
            self._pinned_cache[pin_key] = pinned
        pinned.copy_(torch.from_numpy(images))
        cams_gpu = pinned.to(device=device, non_blocking=True).permute(0, 3, 1, 2)
        if cfg.trained_with_image_aug:
            crop_size = int(cams_gpu.shape[-2] * 0.9**0.5)
            cams_gpu = TVF.resize(
                TVF.center_crop(cams_gpu, crop_size),
                [img_size, img_size],
                antialias=True,
            )

        vid_key = (batch_size, layout["total_frames"], str(device))
        video = self._video_cache.get(vid_key)
        if video is None:
            video = torch.zeros(
                (batch_size, 3, layout["total_frames"], img_size, img_size),
                dtype=torch.uint8,
                device=device,
            )
            self._video_cache[vid_key] = video

        t_factor = layout["t_factor"]
        for cam_slot, start in layout["slots"]:
            video[:, :, start : start + t_factor] = cams_gpu[cam_slot][
                None, :, None, :, :
            ]

        proprio_tensor = None
        if cfg.use_proprio:
            proprio = obs["proprio"]
            if cfg.normalize_proprio:
                proprio = utils.rescale_proprio(
                    proprio,
                    dataset_stats,
                    non_negative_only=False,
                    scale_multiplier=1.0,
                )
            proprio_tensor = (
                torch.from_numpy(np.asarray(proprio))
                .reshape(batch_size, -1)
                .to(device=device, dtype=torch.bfloat16)
            )

        data_batch = dict(layout["constants"])
        data_batch["video"] = video
        data_batch["t5_text_embeddings"] = self._get_text_gpu(
            task_label_or_embedding, batch_size, device, utils
        )
        data_batch["proprio"] = proprio_tensor
        self._calls += 1
        return data_batch


@contextmanager
def optimize_cosmos_preprocess(model, *, prefix_only: bool = False):
    """Wrap cosmos_utils.get_action via Patches without touching models/ source."""
    import secrets
    import torch
    from robotics_bench.models.cosmos import cosmos_utils as utils

    patches = Patches()
    helper = _FastCosmosPreprocess(prefix_only=prefix_only)
    orig_get_action = utils.get_action
    report = {"enabled": True, "prefix_only": bool(prefix_only)}

    def fast_get_action(
        cfg,
        target_model,
        dataset_stats,
        obs,
        task_label_or_embedding,
        seed=1,
        randomize_seed=False,
        num_denoising_steps_action=5,
        generate_future_state_and_value_in_parallel=True,
        worker_id=0,
        batch_size=1,
    ):
        if target_model is not model or generate_future_state_and_value_in_parallel:
            return orig_get_action(
                cfg,
                target_model,
                dataset_stats,
                obs,
                task_label_or_embedding,
                seed=seed,
                randomize_seed=randomize_seed,
                num_denoising_steps_action=num_denoising_steps_action,
                generate_future_state_and_value_in_parallel=generate_future_state_and_value_in_parallel,
                worker_id=worker_id,
                batch_size=batch_size,
            )
        if randomize_seed:
            seed = secrets.randbits(32) % 256
        with torch.inference_mode():
            data_batch = helper.build_batch(
                cfg,
                target_model,
                dataset_stats,
                obs,
                task_label_or_embedding,
                batch_size,
                utils,
            )
            if data_batch is None:
                return orig_get_action(
                    cfg,
                    target_model,
                    dataset_stats,
                    obs,
                    task_label_or_embedding,
                    seed=seed,
                    randomize_seed=False,
                    num_denoising_steps_action=num_denoising_steps_action,
                    generate_future_state_and_value_in_parallel=False,
                    worker_id=worker_id,
                    batch_size=batch_size,
                )
            generated_latent, _ = target_model.generate_samples_from_batch(
                data_batch,
                n_sample=batch_size,
                num_steps=num_denoising_steps_action,
                seed=seed,
                is_negative_prompt=False,
                use_variance_scale=cfg.use_variance_scale,
                return_orig_clean_latent_frames=True,
            )
            actions = (
                utils.extract_action_chunk_from_latent_sequence(
                    generated_latent,
                    action_shape=(cfg.chunk_size, utils.ACTION_DIM),
                    action_indices=data_batch["action_latent_idx"],
                )
                .to(torch.float32)
                .cpu()
                .numpy()
            )
            if cfg.unnormalize_actions:
                actions = utils.unnormalize_actions(actions, dataset_stats)
            actions_out = (
                [[act[i] for i in range(len(act))] for act in actions]
                if batch_size > 1
                else [actions[0][i] for i in range(len(actions[0]))]
            )
            return {
                "actions": actions_out,
                "generated_latent": generated_latent,
                "orig_clean_latent_frames": None,
                "data_batch": data_batch,
            }

    try:
        patches.set(utils, "get_action", fast_get_action)
        yield report
    finally:
        report["calls"] = helper._calls
        patches.restore()
