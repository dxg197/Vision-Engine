"""The Vision Engine model IS the v43 PE-GADTRN — proven against the verbatim notebook code.

Both ends planted: each equality check is paired with a perturbation that must break it.
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import legacy_v43 as L  # noqa: E402
from vision_engine import CompactCNN, build_model, count_params  # noqa: E402
from vision_engine.rotations import FusedSparseGivens, LegacySparseGivens, orthogonality_error  # noqa: E402

V43 = {  # DTRN_PRX_v43 Table V
    "s": (dict(dims=(40, 64, 88), depths=(2, 2, 4), ranks=(20, 32, 44), drop=0.05, drop_path=0.08, givens_rounds=2), 138_106),
    "m": (dict(dims=(48, 72, 96), depths=(2, 3, 5), ranks=(24, 40, 56), drop=0.06, drop_path=0.12, givens_rounds=3), 211_372),
}


@pytest.mark.parametrize("preset", ["s", "m"])
def test_param_counts_match_v43_table_v(preset):
    kw, published = V43[preset]
    assert count_params(build_model(preset)) == published
    assert count_params(L.PEGADTRNCIFAR(**kw)) == published
    # planted: one rank off must NOT match
    bad = build_model(preset, ranks=tuple(r + 1 for r in kw["ranks"]))
    assert count_params(bad) != published


def test_cnn_baselines_match_v43():
    assert count_params(CompactCNN(64)) == 222_922
    assert count_params(CompactCNN(96, drop=0.06)) == 487_978


@pytest.mark.parametrize("preset", ["s", "m"])
def test_state_dict_loads_strict_and_outputs_identical(preset):
    kw, _ = V43[preset]
    torch.manual_seed(0)
    legacy = L.PEGADTRNCIFAR(**kw).eval()
    ours = build_model(preset).eval()
    assert set(legacy.state_dict()) == set(ours.state_dict())
    ours.load_state_dict(legacy.state_dict(), strict=True)
    # give the zero-init out-projections and rotations real values so the check is not vacuous
    with torch.no_grad():
        g = torch.Generator().manual_seed(1)
        for (n, p) in legacy.named_parameters():
            if p.ndim >= 1:
                p.add_(0.05 * torch.randn(p.shape, generator=g))
    ours.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.randn(4, 3, 32, 32, generator=torch.Generator().manual_seed(2))
    a, b = legacy(x), ours(x)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
    # planted: perturbing ONE rotation angle must change the output
    with torch.no_grad():
        ours.s3[0].mix.rot.thetas[0][0] += 0.5
    assert not torch.allclose(legacy(x), ours(x), atol=1e-5)


@pytest.mark.parametrize("dim,rounds", [(8, 2), (9, 3), (88, 2), (1, 2)])
def test_fused_givens_matches_legacy_forward_and_backward(dim, rounds):
    torch.manual_seed(0)
    leg = LegacySparseGivens(dim, rounds, init_scale=0.5)
    fus = FusedSparseGivens(dim, rounds)
    fus.load_state_dict(leg.state_dict())
    x1 = torch.randn(3, 5, dim, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1, y2 = leg(x1), fus(x2)
    assert torch.allclose(y1, y2, atol=1e-6)
    w = torch.randn_like(y1)
    (y1 * w).sum().backward(); (y2 * w).sum().backward()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-6)
    for a, b in zip(leg.thetas, fus.thetas):
        if a.numel():
            assert torch.allclose(a.grad, b.grad, atol=1e-5)


def test_fused_givens_gradcheck_and_orthogonal():
    torch.manual_seed(0)
    rot = FusedSparseGivens(7, 3).double()
    for t in rot.thetas:
        t.data.normal_(0, 0.7)
    x = torch.randn(2, 7, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda inp: rot(inp), (x,))
    assert orthogonality_error(rot, 7) < 1e-10
    # planted: a non-orthogonal map must FAIL the same check
    lin = torch.nn.Linear(7, 7, bias=False).double()
    assert orthogonality_error(lin, 7) > 1e-3


def test_alternating_offsets_mix_more_than_fixed():
    torch.manual_seed(0)
    rot = FusedSparseGivens(16, 4)
    for t in rot.thetas:
        t.data.uniform_(0.3, 1.2)
    from vision_engine.rotations import rotation_matrix
    R = rotation_matrix(rot, 16)
    alt_nnz = int((R.abs() > 1e-6).sum())
    rot.offsets = [0, 0, 0, 0]
    rot.thetas = torch.nn.ParameterList([torch.nn.Parameter(torch.full((8,), 0.7)) for _ in range(4)])
    fixed_nnz = int((rotation_matrix(rot, 16).abs() > 1e-6).sum())
    assert fixed_nnz == 32            # independent 2x2 blocks only
    assert alt_nnz > fixed_nnz
