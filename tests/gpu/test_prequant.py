"""GPU parity checks for unified PreQuant Triton kernels (RMSNorm, SiLU*up, dual-bit AdaLN)."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip(
        "CUDA is required for prequant GPU parity checks", allow_module_level=True
    )

from robotics_kernels.ampere_ada.integer import prepare_activation
from robotics_kernels.ampere_ada.modulation import (
    prepare_modulation,
    prepare_norm_modulation,
)
from robotics_kernels.ampere_ada.prequant import (
    prepare_dual_modulation_quant,
    prepare_rmsnorm_quant,
    prepare_silu_mul_quant,
)


def _unpack_int(pack):
    if pack.bits == 8:
        return pack.data.int()
    low = pack.data.int() & 15
    high = pack.data.int() >> 4
    values = torch.stack((low, high), -1).flatten(1)
    return torch.where(values >= 8, values - 16, values)


def _assert_pack_close(fused, ref, *, max_flip_rate=0.06):
    assert torch.allclose(fused.scales, ref.scales, rtol=1e-2, atol=1e-4)
    delta = (_unpack_int(fused) - _unpack_int(ref)).abs()
    assert delta.max().item() <= 1
    assert (delta != 0).float().mean().item() <= max_flip_rate


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("scale_offset", [0.0, 1.0])
def test_rmsnorm_quant_matches_unfused_reference(bits, scale_offset):
    torch.manual_seed(0)
    x = torch.randn(4, 32, 1024, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    eps = 1e-6

    xf = x.float()
    ref_norm = (
        xf
        * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        * (scale_offset + w.float())
    ).to(torch.bfloat16)
    ref = prepare_activation(ref_norm, bits, pack_reuse=True)
    fused = prepare_rmsnorm_quant(
        x, w, bits, eps=eps, scale_offset=scale_offset
    ).for_bits(bits)

    _assert_pack_close(fused, ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_rmsnorm_adarms_quant_matches_unfused_reference(bits):
    torch.manual_seed(3)
    x = torch.randn(2, 16, 1024, device="cuda", dtype=torch.bfloat16)
    cond_scale = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    cond_shift = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16) * 0.2
    eps = 1e-6

    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    ref_norm = (
        normed * (1.0 + cond_scale.float()[:, None, :]) + cond_shift.float()[:, None, :]
    ).to(torch.bfloat16)
    ref = prepare_activation(ref_norm, bits, pack_reuse=True)
    fused = prepare_rmsnorm_quant(
        x,
        None,
        bits,
        eps=eps,
        cond_scale=cond_scale,
        cond_shift=cond_shift,
    ).for_bits(bits)

    _assert_pack_close(fused, ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_silu_mul_quant_matches_unfused_reference(bits):
    torch.manual_seed(1)
    gate = torch.randn(2, 64, 1536, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(2, 64, 1536, device="cuda", dtype=torch.bfloat16)

    ref_act = (torch.nn.functional.silu(gate.float()) * up.float()).to(torch.bfloat16)
    ref = prepare_activation(ref_act, bits, pack_reuse=True)
    fused = prepare_silu_mul_quant(gate, up, bits)

    _assert_pack_close(fused, ref)


@pytest.mark.parametrize("fuse_norm", [False, True])
def test_dual_modulation_quant_matches_separate_passes(fuse_norm):
    torch.manual_seed(2)
    x = torch.randn(2, 48, 2048, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(2, 1, 2048, device="cuda", dtype=torch.bfloat16) * 0.1
    shift = torch.randn(2, 1, 2048, device="cuda", dtype=torch.bfloat16) * 0.1

    dual = prepare_dual_modulation_quant(
        x, scale, shift, eps=1e-6 if fuse_norm else None
    )
    for bits in (8, 4):
        if fuse_norm:
            ref = prepare_norm_modulation(x, scale, shift, bits, eps=1e-6)
        else:
            ref = prepare_modulation(x, scale, shift, bits)
        got = dual.for_bits(bits)
        assert torch.allclose(got.scales, ref.scales, rtol=1e-4, atol=1e-5)
        assert torch.equal(got.data, ref.data)
