"""GPU numerical parity tests for Blackwell FP8 (E4M3) & NVFP4 (W4A4) kernels.

Run on Blackwell / Jetson AGX Thor (SM100/SM110):
    ROBOTICS_GPU_TESTS=1 python -m pytest -q tests/gpu/test_blackwell_fp_kernels.py
"""

from __future__ import annotations

import os

import pytest

if os.environ.get("ROBOTICS_GPU_TESTS") != "1":
    pytest.skip(
        "Set ROBOTICS_GPU_TESTS=1 to run GPU kernel tests", allow_module_level=True
    )

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 10:
    pytest.skip("Blackwell (SM100/SM110) CUDA device required", allow_module_level=True)

import torch.nn.functional as F  # noqa: E402

from robotics_kernels.blackwell.fp4_linear import (  # noqa: E402
    Fp4CutlassLinear,
    fp4_backend_status,
)
from robotics_kernels.blackwell.fp8_linear import (  # noqa: E402
    Fp8CutlassLinear,
    fp8_backend_status,
)
from robotics_kernels.blackwell.prequant import (  # noqa: E402
    prepare_bhsd_quant,
    prepare_fp_activation,
    prepare_layernorm_quant,
    prepare_norm_modulation,
    prepare_residual_norm_modulation,
    prepare_residual_rmsnorm_quant,
    prepare_rmsnorm_quant,
    prepare_silu_mul_quant,
)


def _require_backends():
    st8 = fp8_backend_status()
    st4 = fp4_backend_status()
    assert st8.available, f"FP8 backend unavailable: {st8.to_dict()}"
    assert st4.available, f"FP4 backend unavailable: {st4.to_dict()}"


@pytest.mark.parametrize(
    "shape",
    [(1, 1024), (30, 1536), (111, 2048), (308, 4096), (32, 6144), (16, 8192)],
)
def test_nvfp4_triton_packer_matches_cutlass_cuda_packer(shape):
    _require_backends()
    torch.manual_seed(0)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    triton_packed = prepare_fp_activation(x, "fp4")
    ref_data, ref_scale = torch.ops.robotics_cutlass_fp4.pack_activation_gemm_bf16(x)
    assert triton_packed.data.shape == ref_data.shape
    assert triton_packed.scales.shape == ref_scale.shape
    # Check active swizzled scale entries & packed nibbles via GEMM output parity
    lin = torch.nn.Linear(
        shape[-1], 256, bias=True, device="cuda", dtype=torch.bfloat16
    )
    fp4 = Fp4CutlassLinear.from_linear(lin, role="linear", target_name="test")
    out_triton = fp4.forward_packed(triton_packed)
    out_cuda = fp4.forward_packed(ref_data, ref_scale, (shape[0],))
    assert torch.equal(out_triton, out_cuda), (
        f"max_abs={(out_triton - out_cuda).abs().max().item()}"
    )


@pytest.mark.parametrize("shape", [(1, 1024), (30, 1536), (111, 2048), (64, 4304)])
def test_fp8_triton_packer_matches_cutlass_cuda_packer(shape):
    _require_backends()
    torch.manual_seed(1)
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    triton_packed = prepare_fp_activation(x, "fp8")
    ref_data, ref_scale = torch.ops.robotics_cutlass_fp8.quantize_bf16(x)
    torch.testing.assert_close(triton_packed.scales, ref_scale, atol=1e-6, rtol=1e-5)
    assert torch.equal(triton_packed.data.view(torch.uint8), ref_data.view(torch.uint8))


def test_mxfp8_triton_packer_matches_cutlass_cuda_packer(monkeypatch):
    _require_backends()
    from robotics_kernels.blackwell.mxfp8_linear import mxfp8_ops

    monkeypatch.setenv("ROBOTICS_FP8_PREFILL_MXFP8_ROLES", "all")
    torch.manual_seed(11)
    x = torch.randn(256, 2048, device="cuda", dtype=torch.bfloat16)
    triton_packed = prepare_fp_activation(x, "fp8")
    assert triton_packed.format_version == "cutlass-mxfp8-blk32-v1"
    ref_data, ref_scale = mxfp8_ops().pack(x)
    lin = torch.nn.Linear(2048, 512, bias=True, device="cuda", dtype=torch.bfloat16)
    fp8 = Fp8CutlassLinear.from_linear(lin, role="attn_qkv", target_name="mx_test")
    out_triton = fp8.forward_packed(triton_packed)
    out_cuda = mxfp8_ops().linear(
        ref_data, ref_scale, fp8.mxfp8_weight, fp8.mxfp8_weight_scale, fp8.bias, 102
    )
    torch.testing.assert_close(out_triton, out_cuda, atol=5e-2, rtol=5e-2)


def test_fp4_unaligned_4304_padding_and_gelu():
    """Psi0 Vision MLP & PI0.5 SigLIP Vision MLP use 4304 (4304 % 32 == 16)."""
    _require_backends()
    torch.manual_seed(2)
    fc1 = torch.nn.Linear(1024, 4304, bias=True, device="cuda", dtype=torch.bfloat16)
    fc2 = torch.nn.Linear(4304, 1024, bias=True, device="cuda", dtype=torch.bfloat16)
    q1 = Fp4CutlassLinear.from_linear(fc1, role="mlp_gate_up", target_name="vis.fc1")
    q2 = Fp4CutlassLinear.from_linear(fc2, role="mlp_down", target_name="vis.fc2")
    x = torch.randn(128, 1024, device="cuda", dtype=torch.bfloat16)
    h = q1(x)
    assert h.shape == (128, 4304)
    out_fused = q2.forward_gelu(h, approximate="tanh")
    out_unfused = q2(F.gelu(h, approximate="tanh"))
    assert out_fused.shape == (128, 1024)
    torch.testing.assert_close(out_fused, out_unfused, atol=5e-2, rtol=5e-2)


@pytest.mark.parametrize("precision", ["fp8", "fp4"])
def test_all_rule1_prequant_producers_match_unfused(precision):
    _require_backends()
    torch.manual_seed(3)
    lin_cls = Fp8CutlassLinear if precision == "fp8" else Fp4CutlassLinear

    # 1. RMSNorm (+ scale_offset=0 and 1)
    for offset in (0.0, 1.0):
        x = torch.randn(2, 64, 1024, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
        lin = lin_cls.from_linear(
            torch.nn.Linear(1024, 512, bias=False, device="cuda", dtype=torch.bfloat16)
        )
        inv = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)
        ref_norm = (x.float() * inv * (offset + w.float())).to(torch.bfloat16)
        out_ref = lin.forward_packed(prepare_fp_activation(ref_norm, precision))
        out_fused = lin(
            prepare_rmsnorm_quant(x, w, precision, eps=1e-6, scale_offset=offset)
        )
        torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

    # 2. Residual + RMSNorm
    res = torch.randn(1, 111, 2048, device="cuda", dtype=torch.bfloat16)
    delta = torch.randn(1, 111, 2048, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2048, device="cuda", dtype=torch.bfloat16)
    lin = lin_cls.from_linear(
        torch.nn.Linear(2048, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    )
    new_res, pq = prepare_residual_rmsnorm_quant(res, delta, w, precision, eps=1e-6)
    ref_res = (res.float() + delta.float()).to(torch.bfloat16)
    assert torch.equal(new_res, ref_res)
    inv = torch.rsqrt(ref_res.float().pow(2).mean(-1, keepdim=True) + 1e-6)
    ref_norm = (ref_res.float() * inv * w.float()).to(torch.bfloat16)
    out_ref = lin.forward_packed(prepare_fp_activation(ref_norm, precision))
    out_fused = lin(pq)
    torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

    # 3. LayerNorm (including 4304!)
    x_ln = torch.randn(64, 1024, device="cuda", dtype=torch.bfloat16)
    w_ln = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    b_ln = torch.randn(1024, device="cuda", dtype=torch.bfloat16)
    lin_ln = lin_cls.from_linear(
        torch.nn.Linear(1024, 512, bias=True, device="cuda", dtype=torch.bfloat16)
    )
    ref_ln = F.layer_norm(x_ln.float(), (1024,), w_ln.float(), b_ln.float(), 1e-6).to(
        torch.bfloat16
    )
    out_ref = lin_ln.forward_packed(prepare_fp_activation(ref_ln, precision))
    out_fused = lin_ln(prepare_layernorm_quant(x_ln, w_ln, b_ln, precision, eps=1e-6))
    torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)

    # 4. Residual + LayerNorm + AdaLN Modulation
    x_m = torch.randn(1, 30, 1536, device="cuda", dtype=torch.bfloat16)
    y_m = torch.randn(1, 30, 1536, device="cuda", dtype=torch.bfloat16)
    g_m = torch.randn(1, 1, 1536, device="cuda", dtype=torch.bfloat16)
    sc_m = torch.randn(1, 1, 1536, device="cuda", dtype=torch.bfloat16)
    sh_m = torch.randn(1, 1, 1536, device="cuda", dtype=torch.bfloat16)
    lin_m = lin_cls.from_linear(
        torch.nn.Linear(1536, 512, bias=True, device="cuda", dtype=torch.bfloat16)
    )
    res_out, pq_m = prepare_residual_norm_modulation(
        x_m, y_m, g_m, sc_m, sh_m, precision, eps=1e-6
    )
    ref_r = (x_m.float() + g_m.float() * y_m.float()).to(torch.bfloat16)
    torch.testing.assert_close(res_out, ref_r, atol=2e-2, rtol=1e-2)
    ref_nm = F.layer_norm(ref_r, (1536,), eps=1e-6) * (1 + sc_m) + sh_m
    out_ref = lin_m.forward_packed(prepare_fp_activation(ref_nm, precision))
    out_fused = lin_m.forward_packed(pq_m)
    torch.testing.assert_close(out_fused, out_ref, atol=5e-2, rtol=5e-2)

    # 5. Norm + AdaLN Modulation (standalone)
    pq_nm = prepare_norm_modulation(ref_r, sc_m, sh_m, precision, eps=1e-6)
    out_nm = lin_m.forward_packed(pq_nm)
    torch.testing.assert_close(out_nm, out_ref, atol=5e-2, rtol=5e-2)

    # 6. BHSD transpose + Quant (with slice)
    bhsd = torch.randn(1, 16, 140, 64, device="cuda", dtype=torch.bfloat16)
    lin_o = lin_cls.from_linear(
        torch.nn.Linear(1024, 512, bias=False, device="cuda", dtype=torch.bfloat16)
    )
    ref_flat = bhsd[:, :, 30:140].transpose(1, 2).reshape(1, 110, 1024).contiguous()
    out_ref = lin_o.forward_packed(prepare_fp_activation(ref_flat, precision))
    out_fused = lin_o.forward_packed(
        prepare_bhsd_quant(bhsd, precision, t_start=30, t_len=110)
    )
    assert torch.equal(out_fused, out_ref)

    # 7. SiLU(gate) * up -> Quant
    gate = torch.randn(1, 111, 6144, device="cuda", dtype=torch.bfloat16)
    up = torch.randn(1, 111, 6144, device="cuda", dtype=torch.bfloat16)
    lin_d = lin_cls.from_linear(
        torch.nn.Linear(6144, 2048, bias=False, device="cuda", dtype=torch.bfloat16)
    )
    ref_sw = (F.silu(gate) * up).contiguous()
    out_ref = lin_d.forward_packed(prepare_fp_activation(ref_sw, precision))
    out_fused = lin_d.forward_packed(prepare_silu_mul_quant(gate, up, precision))
    torch.testing.assert_close(out_fused, out_ref, atol=2e-2, rtol=2e-2)
