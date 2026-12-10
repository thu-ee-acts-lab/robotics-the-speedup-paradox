"""GPU operator parity tests for Psi0 zero-copy fused Triton & PreQuant kernels."""

import os

import pytest

if os.environ.get("ROBOTICS_GPU_TESTS") != "1":
    pytest.skip("Explicit CUDA opt-in required", allow_module_level=True)

import torch
import torch.nn.functional as F


def test_psi0_fused_common_kernels_gpu_parity():
    from robotics_bench.models.psi0.modeling_psi0 import Psi0RMSNorm, apply_rope
    from robotics_bench.optimizations.psi0.kernels import fused_joint_qkv_bhsd
    from robotics_kernels.common.attention import (
        fused_qkv_rmsnorm_rope_gqa_bhsd,
        fused_qkv_rope_bhsd,
    )
    from robotics_kernels.common.fused import (
        fused_residual_rmsnorm,
        fused_swiglu,
    )

    torch.manual_seed(13)
    dev = "cuda"

    # 1. Vision QKV + 2D RoPE -> BHSD
    qkv = torch.randn(308, 3072, device=dev, dtype=torch.bfloat16)
    cos = torch.randn(308, 64, device=dev, dtype=torch.bfloat16)
    sin = torch.randn(308, 64, device=dev, dtype=torch.bfloat16)
    q, k, v = fused_qkv_rope_bhsd(qkv, cos, sin, 16)
    qr, kr, vr = qkv.reshape(308, 3, 16, 64).permute(1, 0, 2, 3).unbind(0)
    qr, kr = apply_rope(qr, kr, cos.unsqueeze(1), sin.unsqueeze(1))
    qr, kr, vr = [t.transpose(0, 1).unsqueeze(0) for t in (qr, kr, vr)]
    torch.testing.assert_close(q, qr, atol=1e-1, rtol=2e-2)
    torch.testing.assert_close(k, kr, atol=1e-1, rtol=2e-2)
    assert torch.equal(v, vr)

    # 2. Language QKV + Q/K RMSNorm + RoPE -> GQA BHSD
    qkv2 = torch.randn(1, 110, 4096, device=dev, dtype=torch.bfloat16)
    qw = torch.randn(128, device=dev, dtype=torch.bfloat16)
    kw = torch.randn(128, device=dev, dtype=torch.bfloat16)
    cos2 = torch.randn(1, 110, 128, device=dev, dtype=torch.bfloat16)
    sin2 = torch.randn(1, 110, 128, device=dev, dtype=torch.bfloat16)
    q2, k2, v2 = fused_qkv_rmsnorm_rope_gqa_bhsd(qkv2, qw, kw, cos2, sin2, 16, 8)
    qn = Psi0RMSNorm(128).to(dev, torch.bfloat16)
    qn.weight.data.copy_(qw)
    kn = Psi0RMSNorm(128).to(dev, torch.bfloat16)
    kn.weight.data.copy_(kw)
    qr2, kr2, vr2 = qkv2.split((2048, 1024, 1024), dim=-1)
    qr2 = qn(qr2.view(1, 110, 16, 128)).transpose(1, 2)
    kr2 = kn(kr2.view(1, 110, 8, 128)).transpose(1, 2)
    vr2 = vr2.view(1, 110, 8, 128).transpose(1, 2)
    qr2, kr2 = apply_rope(qr2, kr2, cos2.unsqueeze(1), sin2.unsqueeze(1))
    torch.testing.assert_close(q2, qr2, atol=2e-1, rtol=2e-2)
    torch.testing.assert_close(k2, kr2, atol=2e-1, rtol=2e-2)
    assert torch.equal(v2, vr2)

    # 3. Packed SwiGLU & Residual+RMSNorm
    gu = torch.randn(1, 110, 12288, device=dev, dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=-1)
    torch.testing.assert_close(
        fused_swiglu(gu),
        (F.silu(g.float()) * u.float()).to(torch.bfloat16),
        atol=2e-2,
        rtol=1e-2,
    )

    x = torch.randn(1, 110, 2048, device=dev, dtype=torch.bfloat16)
    d = torch.randn_like(x)
    w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    rn = Psi0RMSNorm(2048).to(dev, torch.bfloat16)
    rn.weight.data.copy_(w)
    r_out, n_out = fused_residual_rmsnorm(x, d, w)
    assert torch.equal(r_out, x + d)
    torch.testing.assert_close(n_out, rn(x + d), atol=2e-2, rtol=1e-2)

    # 4. Dual-stream joint QKV packing (bit-exact)
    aq = torch.randn(1, 30, 4608, device=dev, dtype=torch.bfloat16)
    oq = torch.randn(1, 111, 4608, device=dev, dtype=torch.bfloat16)
    qj, kj, vj = fused_joint_qkv_bhsd(aq, oq, 24, trim_obs_q=False)
    qa, ka, va = [t.reshape(1, 30, 24, 64).transpose(1, 2) for t in aq.chunk(3, -1)]
    qo, ko, vo = [t.reshape(1, 111, 24, 64).transpose(1, 2) for t in oq.chunk(3, -1)]
    assert torch.equal(qj, torch.cat((qa, qo), 2))
    assert torch.equal(kj, torch.cat((ka, ko), 2))
    assert torch.equal(vj, torch.cat((va, vo), 2))


def _unpack_int(pack):
    if pack.bits == 8:
        return pack.data.int()
    low = pack.data.int() & 15
    high = pack.data.int() >> 4
    values = torch.stack((low, high), -1).flatten(1)
    return torch.where(values >= 8, values - 16, values)


def _assert_pack_close(got, ref, *, max_delta=1, max_flip_rate=0.06):
    torch.testing.assert_close(got.scales, ref.scales, rtol=1e-2, atol=1e-4)
    delta = (_unpack_int(got) - _unpack_int(ref)).abs()
    assert delta.max().item() <= max_delta
    assert (delta != 0).float().mean().item() <= max_flip_rate


@pytest.mark.parametrize("bits", [8, 4])
def test_psi0_prequant_kernels_gpu_parity(bits):
    from robotics_bench.models.psi0.modeling_psi0 import Psi0RMSNorm
    from robotics_kernels.ampere_ada.integer import prepare_activation
    from robotics_kernels.ampere_ada.prequant import (
        prepare_bhsd_quant,
        prepare_layernorm_quant,
        prepare_residual_rmsnorm_quant,
    )

    torch.manual_seed(19)
    dev = "cuda"

    # LayerNorm -> Quant
    xv = torch.randn(308, 1024, device=dev, dtype=torch.bfloat16)
    ln = torch.nn.LayerNorm(1024, eps=1e-6).to(dev, torch.bfloat16)
    ln.weight.data.normal_()
    ln.bias.data.normal_()
    pf = prepare_layernorm_quant(xv, ln.weight, ln.bias, bits, eps=1e-6).for_bits(bits)
    pr = prepare_activation(ln(xv), bits)
    _assert_pack_close(pf, pr)

    # Residual + RMSNorm -> Quant
    x = torch.randn(1, 110, 2048, device=dev, dtype=torch.bfloat16)
    d = torch.randn_like(x)
    w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    rn = Psi0RMSNorm(2048).to(dev, torch.bfloat16)
    rn.weight.data.copy_(w)
    res, pq = prepare_residual_rmsnorm_quant(x, d, w, bits, eps=1e-6)
    pr2 = prepare_activation(rn(x + d), bits)
    assert torch.equal(res, x + d)
    _assert_pack_close(pq.for_bits(bits), pr2, max_delta=2)

    # SDPA BHSD -> Quant (including dual-stream slice!)
    y = torch.randn(1, 24, 141, 64, device=dev, dtype=torch.bfloat16)
    p_act = prepare_bhsd_quant(y, bits, t_start=0, t_len=30)
    p_obs = prepare_bhsd_quant(y, bits, t_start=30, t_len=111)
    ref_act = prepare_activation(
        y[:, :, :30].transpose(1, 2).reshape(1, 30, 1536).contiguous(), bits
    )
    ref_obs = prepare_activation(
        y[:, :, 30:].transpose(1, 2).reshape(1, 111, 1536).contiguous(), bits
    )
    assert torch.equal(p_act.scales, ref_act.scales)
    assert torch.equal(p_act.data, ref_act.data)
    assert torch.equal(p_obs.scales, ref_obs.scales)
    assert torch.equal(p_obs.data, ref_obs.data)
