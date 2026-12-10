"""Psi0-specific Triton kernel for dual-stream MMDiT joint Action+Obs QKV packing.

Kept scoped to `optimizations/psi0/` rather than `robotics_kernels/common/`
because it encodes Psi0's dual-stream Action/Observation concatenation and
block-5 `trim_obs_q` specialization.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _joint_qkv_bhsd_kernel(
    AQ,
    OQ,
    Q_OUT,
    K_OUT,
    V_OUT,
    T_ACT,
    T_OBS,
    H: tl.constexpr,
    D: tl.constexpr,
    TRIM_OBS_Q: tl.constexpr,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs = tl.arange(0, D)
    dim = H * D
    t_total = T_ACT + T_OBS
    kv_off = (h * t_total + t) * D
    if t < T_ACT:
        base = t * (3 * dim) + h * D
        q_len = T_ACT if TRIM_OBS_Q else t_total
        q_off = (h * q_len + t) * D
        tl.store(Q_OUT + q_off + offs, tl.load(AQ + base + offs))
        tl.store(K_OUT + kv_off + offs, tl.load(AQ + base + dim + offs))
        tl.store(V_OUT + kv_off + offs, tl.load(AQ + base + 2 * dim + offs))
    else:
        to = t - T_ACT
        if TRIM_OBS_Q:
            base = to * (2 * dim) + h * D
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
        else:
            base = to * (3 * dim) + h * D
            q_off = (h * t_total + t) * D
            tl.store(Q_OUT + q_off + offs, tl.load(OQ + base + offs))
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + 2 * dim + offs))


def fused_joint_qkv_bhsd(
    aq: torch.Tensor,
    oq: torch.Tensor,
    num_heads: int,
    *,
    trim_obs_q: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack dual-stream Action QKV + Obs QKV/KV directly into `(1, H, T, D)` for SDPA."""
    aq_c = aq.contiguous()
    oq_c = oq.contiguous()
    bsz, t_act, _ = aq_c.shape
    if bsz != 1:
        raise ValueError("fused_joint_qkv_bhsd currently supports batch_size=1")
    t_obs = oq_c.shape[1]
    dim = aq_c.shape[2] // 3
    head_dim = dim // num_heads
    t_total = t_act + t_obs
    q_len = t_act if trim_obs_q else t_total
    q = torch.empty((1, num_heads, q_len, head_dim), device=aq.device, dtype=aq.dtype)
    k = torch.empty((1, num_heads, t_total, head_dim), device=aq.device, dtype=aq.dtype)
    v = torch.empty_like(k)
    with torch.cuda.device(aq.device):
        _joint_qkv_bhsd_kernel[(t_total, num_heads)](
            aq_c,
            oq_c,
            q,
            k,
            v,
            t_act,
            t_obs,
            H=num_heads,
            D=head_dim,
            TRIM_OBS_Q=trim_obs_q,
        )
    return q, k, v
