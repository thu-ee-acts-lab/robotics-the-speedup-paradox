"""Lossless batched AdaLN-LoRA modulation across all Cosmos DiT blocks."""

from __future__ import annotations

from contextlib import contextmanager

from ..patching import Patches


def _unwrap_block(block):
    return getattr(block, "_checkpoint_wrapped_module", block)


def _is_standard_adaln_lora(seq) -> bool:
    import torch.nn as nn

    return (
        isinstance(seq, nn.Sequential)
        and len(seq) == 3
        and isinstance(seq[0], nn.SiLU)
        and isinstance(seq[1], nn.Linear)
        and isinstance(seq[2], nn.Linear)
        and seq[1].bias is None
        and seq[2].bias is None
    )


@contextmanager
def optimize_cosmos_adaln_batch(net):
    """Collapse 28x3 tiny AdaLN-LoRA MLPs + adds into 1 SiLU + 1 Linear + 1 BMM + 1 Add."""
    import torch
    import torch.nn.functional as F

    patches = Patches()
    blocks = [_unwrap_block(b) for b in getattr(net, "blocks", ())]
    if (
        not blocks
        or not hasattr(net, "t_embedder")
        or not hasattr(net, "t_embedding_norm")
    ):
        yield {"enabled": False, "reason": "Incompatible DiT structure"}
        return

    slot_names = (
        "adaln_modulation_self_attn",
        "adaln_modulation_cross_attn",
        "adaln_modulation_mlp",
    )
    w1_list = []
    w2_list = []
    in_dim = None
    mid_dim = None
    out_dim = None
    for block in blocks:
        if not getattr(block, "use_adaln_lora", False):
            yield {"enabled": False, "reason": "Non-AdaLN-LoRA block encountered"}
            return
        for slot in slot_names:
            seq = getattr(block, slot, None)
            if not _is_standard_adaln_lora(seq):
                yield {"enabled": False, "reason": f"Unsupported {slot} structure"}
                return
            l1, l2 = seq[1], seq[2]
            if in_dim is None:
                in_dim, mid_dim, out_dim = (
                    l1.in_features,
                    l1.out_features,
                    l2.out_features,
                )
            elif (l1.in_features, l1.out_features, l2.out_features) != (
                in_dim,
                mid_dim,
                out_dim,
            ):
                yield {"enabled": False, "reason": "Mismatched AdaLN dimensions"}
                return
            w1_list.append(l1.weight.detach())
            w2_list.append(l2.weight.detach().transpose(0, 1))

    n_blocks = len(blocks)
    n_total = n_blocks * 3
    w1_all = torch.cat(w1_list, dim=0).contiguous()  # (n_total * mid_dim, in_dim)
    w2_t = torch.stack(w2_list, dim=0).contiguous()  # (n_total, mid_dim, out_dim)
    state: dict[str, object] = {"adaln_lora": None, "mods": None}

    orig_t_embedder = net.t_embedder.forward
    orig_t_norm = net.t_embedding_norm.forward

    def t_embedder_wrapped(module, timesteps):
        t_emb, adaln_lora = orig_t_embedder(timesteps)
        state["adaln_lora"] = adaln_lora
        return t_emb, adaln_lora

    def t_norm_wrapped(module, t_emb):
        normed = orig_t_norm(t_emb)
        adaln_lora = state["adaln_lora"]
        if adaln_lora is not None:
            b, t, d = normed.shape
            act = F.silu(normed).reshape(b * t, d)
            h = F.linear(act, w1_all.to(dtype=act.dtype)).view(b * t, n_total, mid_dim)
            h = h.transpose(0, 1).contiguous()  # (n_total, b*t, mid_dim)
            out = torch.bmm(h, w2_t.to(dtype=h.dtype))  # (n_total, b*t, out_dim)
            out = out.view(n_blocks, 3, b, t, out_dim) + adaln_lora
            state["mods"] = out
        return normed

    try:
        patches.bind(net.t_embedder, "forward", t_embedder_wrapped)
        patches.bind(net.t_embedding_norm, "forward", t_norm_wrapped)
        for bi, block in enumerate(blocks):
            patches.set(block, "use_adaln_lora", False)
            for si, slot in enumerate(slot_names):
                seq = getattr(block, slot)

                def _make_getter(b_idx=bi, s_idx=si):
                    def _forward(module, _emb):
                        return state["mods"][b_idx, s_idx]

                    return _forward

                patches.bind(seq, "forward", _make_getter())

        yield {
            "enabled": True,
            "blocks": n_blocks,
            "batched_mlps": n_total,
            "dims": [in_dim, mid_dim, out_dim],
        }
    finally:
        state["adaln_lora"] = None
        state["mods"] = None
        patches.restore()
