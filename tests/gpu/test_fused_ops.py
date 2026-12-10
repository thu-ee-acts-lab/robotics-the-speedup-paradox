"""Explicit opt-in CUDA numerical/stream tests; not part of public CPU CI."""

import os
from pathlib import Path

import pytest

if os.environ.get("ROBOTICS_GPU_TESTS") != "1":
    pytest.skip(
        "Set ROBOTICS_GPU_TESTS=1 in the model environment", allow_module_level=True
    )

import torch


def api():
    assert (
        Path(__file__).parents[2] / "src/robotics_kernels/common/fused.py"
    ).exists(), "Fused kernels are not implemented"
    from robotics_kernels.common import fused

    return fused


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rope_matches_fp32_reference_on_current_stream(dtype):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        q = torch.randn(2, 17, 8, 64, device="cuda", dtype=dtype).transpose(1, 2)
        k = torch.randn(2, 17, 1, 64, device="cuda", dtype=dtype).transpose(1, 2)
        cos = torch.randn(2, 17, 64, device="cuda", dtype=dtype)
        sin = torch.randn_like(cos)

        def reference(x):
            xf = x.float()
            a, b = xf.chunk(2, dim=-1)
            return (
                xf * cos.float()[:, None]
                + torch.cat((-b, a), dim=-1) * sin.float()[:, None]
            ).to(dtype)

        expected = (reference(q), reference(k))
        actual = api().rope(q, k, cos, sin)
    stream.synchronize()
    tol = (2e-2, 1e-2) if dtype == torch.bfloat16 else (2e-3, 2e-3)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=tol[0], rtol=tol[1])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gated_residual_matches_fp32_reference(dtype):
    x = torch.randn(2, 17, 256, device="cuda", dtype=dtype)
    y = torch.randn_like(x)
    gate = torch.randn(2, 1, 256, device="cuda", dtype=dtype)
    expected = (x.float() + y.float() * gate.float()).to(dtype)
    tol = (2e-2, 1e-2) if dtype == torch.bfloat16 else (2e-3, 2e-3)
    torch.testing.assert_close(
        api().gated_residual(x, y, gate), expected, atol=tol[0], rtol=tol[1]
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gelu_mul_matches_torch_and_handles_tail(dtype):
    gate = torch.randn(3, 7, 258, device="cuda", dtype=dtype)
    up = torch.randn_like(gate)
    expected = (
        torch.nn.functional.gelu(gate.float(), approximate="tanh") * up.float()
    ).to(dtype)
    tol = (2e-2, 1e-2) if dtype == torch.bfloat16 else (2e-3, 2e-3)
    torch.testing.assert_close(
        api().gelu_mul(gate, up), expected, atol=tol[0], rtol=tol[1]
    )


def test_norm_affine_preserves_fp32_scaling_and_bf16_output():
    x = torch.randn(2, 13, 256, device="cuda", dtype=torch.bfloat16)
    inv = torch.rsqrt(torch.mean(torch.square(x.float()), dim=-1, keepdim=True) + 1e-6)
    weight = torch.randn(256, device="cuda", dtype=torch.float32)
    expected = (x * inv * (1 + weight)).to(x.dtype)
    torch.testing.assert_close(
        api().norm_affine(x, inv, weight), expected, atol=1e-2, rtol=1e-2
    )
    modulation = torch.randn(2, 1, 768, device="cuda", dtype=torch.float32)
    scale, shift, gate = modulation.chunk(3, dim=-1)
    expected = (x * inv * (1 + scale) + shift).to(x.dtype)
    torch.testing.assert_close(
        api().norm_affine(x, inv, scale, shift), expected, atol=1e-2, rtol=1e-2
    )


def test_adaln_modulation_matches_fp32_reference():
    x = torch.randn(2, 17, 256, device="cuda", dtype=torch.bfloat16)
    scale = torch.randn(2, 1, 256, device="cuda", dtype=x.dtype)
    shift = torch.randn_like(scale)
    expected = (x.float() * (1.0 + scale.float()) + shift.float()).to(x.dtype)
    torch.testing.assert_close(
        api().modulate(x, scale, shift), expected, atol=2e-2, rtol=1e-2
    )
