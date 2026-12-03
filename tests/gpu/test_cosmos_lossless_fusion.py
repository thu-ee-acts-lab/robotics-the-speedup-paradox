"""GPU parity checks for strided zero-copy modulation/residual and fused QK-Norm+RoPE."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip(
        "CUDA is required for Cosmos GPU fusion checks", allow_module_level=True
    )

from robotics_kernels.ampere_ada.modulation import (
    prepare_modulation,
    prepare_norm_modulation,
    prepare_residual_norm_modulation,
)
from robotics_kernels.common.fused import gated_residual, modulate
from robotics_kernels.common.qk_rope import rmsnorm_rope_qk_bshd


def test_strided_chunk_views_match_contiguous_bit_for_bit():
    torch.manual_seed(0)
    b, t, d = 11, 196, 2048
    x = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    y = torch.randn(b, t, d, device="cuda", dtype=torch.bfloat16)
    packed_mod = torch.randn(b, 1, 3 * d, device="cuda", dtype=torch.bfloat16)
    shift, scale, gate = packed_mod.chunk(3, dim=-1)
    assert not shift.is_contiguous() and shift.stride(-1) == 1

    # 1. gated_residual
    assert torch.equal(
        gated_residual(x, y, gate),
        gated_residual(x, y, gate.contiguous()),
    )
    # 2. modulate
    assert torch.equal(
        modulate(x, scale, shift),
        modulate(x, scale.contiguous(), shift.contiguous()),
    )
    # 3. prepare_modulation / prepare_norm_modulation / prepare_residual_norm_modulation
    for bits in (8, 4):
        p_strided = prepare_modulation(x, scale, shift, bits)
        p_contig = prepare_modulation(x, scale.contiguous(), shift.contiguous(), bits)
        assert torch.equal(p_strided.data, p_contig.data)
        assert torch.equal(p_strided.scales, p_contig.scales)

        pn_s = prepare_norm_modulation(x, scale, shift, bits, eps=1e-6)
        pn_c = prepare_norm_modulation(
            x, scale.contiguous(), shift.contiguous(), bits, eps=1e-6
        )
        assert torch.equal(pn_s.data, pn_c.data)
        assert torch.equal(pn_s.scales, pn_c.scales)

        r_s, pr_s = prepare_residual_norm_modulation(
            x, y, gate, scale, shift, bits, eps=1e-6
        )
        r_c, pr_c = prepare_residual_norm_modulation(
            x,
            y,
            gate.contiguous(),
            scale.contiguous(),
            shift.contiguous(),
            bits,
            eps=1e-6,
        )
        assert torch.equal(r_s, r_c)
        assert torch.equal(pr_s.data, pr_c.data)
        assert torch.equal(pr_s.scales, pr_c.scales)


def test_rmsnorm_rope_qk_bshd_matches_reference():
    torch.manual_seed(1)
    b, s, h, d = 1, 256, 16, 128
    q = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    qw = torch.randn(d, device="cuda", dtype=torch.bfloat16)
    kw = torch.randn(d, device="cuda", dtype=torch.bfloat16)
    freqs = torch.randn(s, 1, 1, d, device="cuda", dtype=torch.float32)
    eps = 1e-6

    def _ref(x, w):
        xf = x.float()
        normed = (
            xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()
        ).to(torch.bfloat16)
        f = freqs[:, 0, 0, :].view(1, s, 1, d)
        nf = normed.float()
        rot = torch.cat((-nf[..., d // 2 :], nf[..., : d // 2]), dim=-1)
        return (nf * torch.cos(f) + rot * torch.sin(f)).to(torch.bfloat16)

    ref_q = _ref(q, qw)
    ref_k = _ref(k, kw)
    got_q, got_k = rmsnorm_rope_qk_bshd(q, k, qw, kw, freqs, eps=eps)
    assert torch.allclose(got_q, ref_q, atol=2e-2, rtol=1e-2)
    assert torch.allclose(got_k, ref_k, atol=2e-2, rtol=1e-2)
    assert (got_q - ref_q).abs().mean().item() < 1e-4
    assert (got_k - ref_k).abs().mean().item() < 1e-4
