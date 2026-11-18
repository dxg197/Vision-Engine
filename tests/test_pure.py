"""Pure-DTRN vision and the RoPE position mode. Each property has a planted failure next to it."""
import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.model import build_model, count_params, rope2d  # noqa: E402
from vision_engine.pure import (KroneckerRotation, PureDTRNVision, RoPEMixer, RotationAnt,  # noqa: E402
                                RotationLift, build_pure)

torch.manual_seed(0)


def test_kronecker_rotation_is_orthogonal():
    k = KroneckerRotation((4, 6), init_scale=0.5)
    M = k.matrix()
    assert torch.allclose(M.T @ M, torch.eye(24), atol=1e-5)
    assert abs(torch.linalg.det(M).item() - 1.0) < 1e-4
    with torch.no_grad():                                   # planted: a non-skew generator breaks it
        bad = M.clone(); bad[0, 0] += 0.1
    assert not torch.allclose(bad.T @ bad, torch.eye(24), atol=1e-5)


def test_kronecker_matches_explicit_kron():
    k = KroneckerRotation((3, 5), mixers=False, init_scale=0.5)
    R1, R2 = k.factors[0].matrix(), k.factors[1].matrix()
    x = torch.randn(7, 15)
    assert torch.allclose(k(x), x @ torch.kron(R1, R2).T, atol=1e-5)
    assert not torch.allclose(k(x), x @ torch.kron(R2, R1).T, atol=1e-3)    # planted: wrong mode order


def test_lift_preserves_norm_when_not_truncating():
    lift = RotationLift(10, 16, init_scale=0.5)              # pad 10 -> 16, keep all 16
    x = torch.randn(5, 10)
    assert torch.allclose(lift(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)
    short = RotationLift(10, 4, init_scale=0.5)              # planted: truncation drops energy
    assert (short(x).norm(dim=-1) < x.norm(dim=-1) - 1e-3).all()


def test_rope_mixer_equals_relative_rotation_sum():
    """R(p)^-1 avgpool(R(p) x) == (1/9) sum_delta R(omega.delta) x_{p+delta}: the mixer depends on offsets only."""
    C, H, W = 6, 5, 4
    mix = RoPEMixer(C)
    with torch.no_grad():
        mix.omega.normal_(0, 1.0)
    x = torch.randn(1, H * W, C)
    y = mix(x, (H, W))
    xm = x.reshape(H, W, C // 2, 2)
    ref = torch.zeros(H, W, C // 2, 2)
    for i in range(H):
        for j in range(W):
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    a, b = i + di, j + dj
                    if 0 <= a < H and 0 <= b < W:
                        ang = di * mix.omega[:, 0] + dj * mix.omega[:, 1]
                        c, s = ang.cos(), ang.sin()
                        v0, v1 = xm[a, b, :, 0], xm[a, b, :, 1]
                        ref[i, j, :, 0] += (c * v0 - s * v1) / 9
                        ref[i, j, :, 1] += (s * v0 + c * v1) / 9
    assert torch.allclose(y.reshape(H, W, C // 2, 2), ref.detach(), atol=1e-5)
    # planted: absolute rotation without the inverse is NOT translation-equivariant
    sh = torch.roll(x.reshape(1, H, W, C), 1, dims=2).reshape(1, H * W, C)
    y_sh = mix(sh, (H, W)).reshape(H, W, C)[:, 2:3]
    assert torch.allclose(y_sh, y.reshape(H, W, C)[:, 1:2], atol=1e-5)       # interior column: equivariant


def test_trace_ant_bottleneck_and_coord_ablation():
    ant = RotationAnt(16, dissipation="trace")
    assert ant.n_kept == 4 and ant.n_fresh == 4
    h = torch.randn(3, 16)
    e = ant(h)
    assert e.shape == h.shape and torch.isfinite(e).all()
    # the trace bottleneck sees only per-fibre norms: a rotation inside each fibre (sign flip of the dropped mode) is invisible
    z = ant.down(h).reshape(3, 4, 4)
    n1 = z.norm(dim=-1)
    n2 = (z * torch.tensor([1., -1., 1., -1.])).norm(dim=-1)
    assert torch.allclose(n1, n2)
    coord = RotationAnt(16, dissipation="coord")
    assert coord.r == 12 and coord(h).shape == h.shape


def test_pure_model_has_no_free_matrix():
    m = build_pure("s")
    audit = m.parameter_audit()
    assert sum(audit.values()) == count_params(m)
    assert audit["angle"] > audit["diagonal"]
    m.extra = torch.nn.Linear(4, 4)                          # planted: a dense layer must be caught
    with pytest.raises(AssertionError):
        m.parameter_audit()


def test_pure_model_interface_and_gradients():
    m = build_pure("s")
    x = torch.randn(2, 3, 32, 32)
    f = m.forward_features(x)
    assert f["stage1"].shape == (2, 256, 64) and f["hw3"] == (4, 4) and f["pooled"].shape == (2, 256)
    m(x).sum().backward()
    dead = [n for n, p in m.named_parameters() if p.grad is None]
    # the dropped-mode factor of each trace ant's K_down cannot affect the norms (Ant Farm `trace_live_down`)
    assert all(".ant.down.factors.1." in n or ".ant.down.mixer." in n for n in dead), dead
    with torch.no_grad():
        m64 = m(torch.randn(1, 3, 64, 64))
    assert m64.shape == (1, 10)


def test_rope2d_mode():
    x = torch.randn(2, 16, 8)
    y = rope2d(x, (4, 4))
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5)          # a rotation
    assert torch.allclose(y[:, 0], x[:, 0])                                   # position (0,0) = identity
    assert not torch.allclose(y[:, 5], x[:, 5])                               # planted: other positions move
    learned, rope = build_model("s"), build_model("s", pos_mode="rope")
    assert count_params(learned) - count_params(rope) == sum(p.numel() for p in learned.pos)
    assert rope(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_R_parameterisation_matches_theta_at_init_and_retracts():
    torch.manual_seed(3); a = build_pure("s")
    torch.manual_seed(3); b = build_pure("s", rot_param="R")
    x = torch.randn(2, 3, 32, 32)
    assert torch.allclose(a(x), b(x), atol=1e-4)                          # same draw -> same function at init
    assert "rotation_matrix" in b.parameter_audit()
    R = b.rotation_matrices()[0]
    with torch.no_grad():
        R.add_(0.05 * torch.randn_like(R))                                # an optimizer step's drift
    I = torch.eye(R.shape[0])
    assert (R @ R.T - I).abs().max() > 1e-3                               # planted: drift leaves SO(d)
    b.retract_()
    assert (R @ R.T - I).abs().max() < 1e-5 and torch.linalg.det(R) > 0


def test_rot_attention_is_pure_and_relative():
    m = build_pure("s", attn_every=2)
    n_att = sum(isinstance(b.mix, __import__("vision_engine.pure", fromlist=["RotAttention"]).RotAttention)
                for st in (m.s1, m.s2, m.s3) for b in st)
    assert n_att == 3                                         # stage 2: 1 of 2, stage 3: 2 of 4; none at stage 1
    m.parameter_audit()
    x = torch.randn(2, 3, 32, 32)
    assert m(x).shape == (2, 10)
    from vision_engine.pure import RotAttention
    att = RotAttention(8, heads=2)
    with torch.no_grad():
        att.pos.omega.normal_()
    n = torch.randn(1, 16, 8)
    q = att._rope(n, (4, 4))
    assert torch.allclose(q.norm(dim=-1), n.norm(dim=-1), atol=1e-5)   # RoPE is a rotation


def test_dense_attention_arm_is_a_noop_at_init_and_audited():
    torch.manual_seed(5); m = build_pure("s", attn_every=2, attn_dense=True)
    audit = m.parameter_audit()
    assert audit["dense_attention"] > 0 and sum(audit.values()) == count_params(m)
    from vision_engine.pure import DenseAttention
    blk = [b for st in (m.s2, m.s3) for b in st if isinstance(b.mix, DenseAttention)][0]
    n = torch.randn(2, 16, blk.mix.qkv.in_features)
    assert torch.equal(blk.mix(n, (4, 4)), torch.zeros_like(n))          # zero-init output projection
    m.s1[0].mix = DenseAttention(64)                                     # dense layers stay legal only inside DenseAttention
    m.extra = torch.nn.Linear(4, 4)
    with pytest.raises(AssertionError):
        m.parameter_audit()
