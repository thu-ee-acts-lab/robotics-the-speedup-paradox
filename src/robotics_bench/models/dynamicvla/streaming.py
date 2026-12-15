"""Process lifecycle around DynamicVLA's native latest-observation streaming policy.

The worker owns bounded result transport and episode isolation. Queue helpers
operate on absolute control indices in either the policy or the DOM server.
"""

from queue import Empty, Full
import time
import traceback


def seed_rng(seed):
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def merge_chunk(pending, incoming):
    """Keep the pending prefix before the new chunk (DynamicVLA c1c70ac)."""
    if not incoming:
        return
    if not pending or incoming[0]["index"] > pending[-1]["index"]:
        pending.clear()
        pending.extend(incoming)
        return

    # Both sequences are contiguous. Count from the start, not the end.
    offset = incoming[0]["index"] - pending[0]["index"]
    if offset <= 0:
        pending.clear()
        pending.extend(incoming[-offset:])
    else:
        while len(pending) > offset:
            pending.pop()
        pending.extend(incoming)


def pop_due_action(pending, control_index):
    """Skipped observations cannot shift past commands into the current tick."""
    while pending and pending[0]["index"] < control_index:
        pending.popleft()
    if pending and pending[0]["index"] == control_index:
        return pending.popleft()
    return None


def release_generation(
    event, config, started, *, clock=time.perf_counter, sleep=time.sleep
):
    """Gate this generation once, after device work and CPU transfer complete."""
    if event.get("episode_id") == -1:
        return  # Warmup does not replay deployment delays.
    ready = clock()
    target = getattr(config, "target_latency_ms", None)
    extra = getattr(config, "extra_delay_ms", 0.0)
    elapsed_ms = (ready - started) * 1000
    wait_ms = extra if target is None else max(0.0, target - elapsed_ms)
    if wait_ms:
        sleep(wait_ms / 1000)
    released = clock()
    service_ms = (released - started) * 1000
    event.update(
        worker_started_wall_s=started,
        compute_ready_wall_s=ready,
        worker_compute_ms=elapsed_ms - event.get("native_pacing_ms", 0.0),
        extra_delay_requested_ms=extra,
        target_latency_ms=target,
        requested_wait_ms=wait_ms,
        release_wait_ms=(released - ready) * 1000,
        released_wall_s=released,
        result_ready_wall_s=released,
        effective_service_ms=service_ms,
        overshoot_ms=max(0.0, service_ms - target) if target is not None else None,
    )


def worker(checkpoint, config, mailbox, results, events, stop):
    import torch

    from .modeling_dynamicvla import DynamicVLAPolicy

    try:
        if getattr(config, "runtime_seed", None) is not None:
            torch.manual_seed(config.runtime_seed)
        policy = (
            DynamicVLAPolicy.from_pretrained(
                checkpoint, config=config, local_files_only=True
            )
            .eval()
            .to(config.device)
        )
        dummy = {
            key: torch.zeros(1, config.n_obs_steps, *feat.shape, device=config.device)
            for key, feat in config.input_features.items()
        }
        dummy["task"] = ["dummy text input"]
        with torch.no_grad():
            policy._get_action_chunk(dummy)
        policy.generation_events.clear()
        results.put({"initialized": True})
        epoch = None
        while not stop.is_set():
            requested_epoch = mailbox.pop("reset", None)
            if requested_epoch is not None:
                policy.reset()
                epoch = requested_epoch
                if epoch == 0 or (
                    epoch > 0 and getattr(config, "episode_seed_mode", False)
                ):
                    if config.runtime_seed is not None:
                        seed_rng(config.runtime_seed + epoch)
                events.put({"kind": "reset_ack", "episode_id": epoch})
            latest = mailbox.pop("obs", None)
            if latest is None:
                stop.wait(0.001)
                continue
            batch, noise = latest
            if epoch != batch["_episode_id"]:
                policy.reset()
                epoch = batch["_episode_id"]
            service_started = time.perf_counter()
            batch = {
                key: value.to(config.device)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in batch.items()
            }
            noise = noise.to(config.device) if noise is not None else None
            index = batch["index"]
            state = batch["observation.state"][:, -1:, :]
            with torch.no_grad():
                actions = policy._get_action_chunk(policy._prepare_batch(batch), noise)
                if config.use_delta_action:
                    dim = actions.shape[-1] - 1
                    actions[..., :dim] += state[..., :dim]
                actions = actions.transpose(0, 1).cpu()
            event = policy.generation_events.pop()
            event["episode_id"] = epoch
            release_generation(event, config, service_started)
            result = {
                "actions": actions,
                "index": index,
                "episode_id": epoch,
                "chunk_id": event["chunk_id"],
            }
            try:
                results.put_nowait(result)
                event["result_enqueued"] = True
            except Full:
                event["result_enqueued"] = False
            events.put(event)
    except BaseException:
        events.put({"kind": "worker_error", "error": traceback.format_exc()})
        stop.set()


def start(policy, checkpoint):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    policy._manager = ctx.Manager()
    policy.q_in = policy._manager.dict()
    policy.q_out = ctx.Queue(maxsize=1)
    policy.q_events = ctx.Queue()
    policy._stop = ctx.Event()
    policy.worker = ctx.Process(
        target=worker,
        args=(
            checkpoint,
            policy.config,
            policy.q_in,
            policy.q_out,
            policy.q_events,
            policy._stop,
        ),
        daemon=True,
    )
    policy.worker.start()
    deadline = time.monotonic() + 600
    try:
        while time.monotonic() < deadline:
            check_worker(policy)
            try:
                message = policy.q_out.get(timeout=0.1)
            except Empty:
                continue
            if message.get("initialized"):
                return
            raise RuntimeError("Unexpected DynamicVLA worker initialization message")
        raise TimeoutError("DynamicVLA worker initialization exceeded 600 seconds")
    except BaseException:
        close(policy)
        raise


def drain(policy):
    collected, policy.generation_events = policy.generation_events, []
    if hasattr(policy, "q_events"):
        while True:
            try:
                event = policy.q_events.get_nowait()
            except Empty:
                break
            if event["kind"] == "worker_error":
                raise RuntimeError(event["error"])
            collected.append(event)
    return collected


def check_worker(policy):
    # Reading status must not consume ordinary generation events.
    if not policy.worker.is_alive() or policy._stop.is_set():
        detail = ""
        try:
            drain(policy)
        except RuntimeError as exc:
            detail = str(exc)
        raise RuntimeError("DynamicVLA inference worker stopped. " + detail)


def close(policy):
    if hasattr(policy, "worker"):
        policy._stop.set()
        policy.worker.join(timeout=30)
        if policy.worker.is_alive():
            policy.worker.terminate()
            policy.worker.join(timeout=5)
        for queue in (policy.q_out, policy.q_events):
            queue.close()
            queue.cancel_join_thread()
        policy._manager.shutdown()
        del policy.worker


def reset_episode(policy, episode_id):
    """Drain completed old-episode work before acknowledging a new episode."""
    policy.q_in.clear()
    policy.q_in["reset"] = episode_id
    deadline = time.monotonic() + 600
    collected = []
    while time.monotonic() < deadline:
        check_worker(policy)
        try:
            event = policy.q_events.get(timeout=0.1)
        except Empty:
            continue
        if event["kind"] == "worker_error":
            raise RuntimeError(event["error"])
        if event["kind"] == "reset_ack" and event["episode_id"] == episode_id:
            return collected
        collected.append(event)
    raise TimeoutError("DynamicVLA reset barrier exceeded 600 seconds")
