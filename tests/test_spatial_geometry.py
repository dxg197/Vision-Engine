"""Spatial core: SE(3) validity, Kabsch with scale fixed at 1, RRE/RTE. Each pass has a planted fail."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vision_engine.spatial.geometry import (TransformError, apply_transform, axis_angle_matrix,  # noqa: E402
                                            clean_transform, kabsch, kabsch_batch, make_transform,
                                            random_rotation, rre_deg, rte_m, validate_transform)


def test_valid_rigid_transform_passes_and_a_reflection_is_refused():
    rng = np.random.default_rng(0)
    T = make_transform(random_rotation(rng), [0.1, -0.2, 0.3])
    assert np.allclose(validate_transform(T), T)
    M = T.copy()
    M[:3, :3] = M[:3, :3] @ np.diag([1.0, 1.0, -1.0])        # planted: same matrix, mirrored
    with pytest.raises(TransformError, match="reflection"):
        validate_transform(M)


@pytest.mark.parametrize("bad, why", [
    (np.diag([2.0, 2.0, 2.0, 1.0]), "scale"),
    (np.array([[1, 0.2, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]), "R\\^T R"),
    (np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0.1, 1.0]]), "last row"),
    (np.full((4, 4), np.nan), "non-finite"),
    (np.eye(3), "4x4"),
])
def test_non_rigid_matrices_are_refused(bad, why):
    with pytest.raises(TransformError, match=why):
        validate_transform(bad)


def test_kabsch_recovers_rotation_and_translation_exactly():
    rng = np.random.default_rng(1)
    P = rng.normal(size=(50, 3))
    R, t = random_rotation(rng), rng.normal(size=3)
    R2, t2 = kabsch(P, P @ R.T + t)
    assert rre_deg(R2, R) < 1e-6 and rte_m(t2, t) < 1e-9
    R3, _ = kabsch(P, P @ R.T + t + rng.normal(scale=0.5, size=P.shape))   # planted: heavy noise moves it
    assert rre_deg(R3, R) > 1e-3


def test_kabsch_never_returns_a_reflection_and_never_absorbs_scale():
    rng = np.random.default_rng(2)
    P = rng.normal(size=(40, 3))
    Q = P * np.array([-1.0, 1.0, 1.0])                        # mirror image
    R, _ = kabsch(P, Q)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9
    H = (P - P.mean(0)).T @ (Q - Q.mean(0))                   # planted: SVD without the sign fix
    U, _, Vt = np.linalg.svd(H)
    assert np.linalg.det(Vt.T @ U.T) < 0
    R5, t5 = kabsch(P, 5.0 * P)                               # a 5x scale stays unmodelled
    assert abs(np.linalg.det(R5) - 1.0) < 1e-9
    assert np.linalg.norm(apply_transform(make_transform(R5, t5), P) - 5.0 * P) > 1.0
    Rb, _ = kabsch_batch(P[None, :3].repeat(4, 0), Q[None, :3].repeat(4, 0))
    assert np.allclose(np.linalg.det(Rb), 1.0)


def test_rre_rte_helpers_in_degrees_and_meters():
    Rz = axis_angle_matrix([0, 0, 1], math.pi / 2)
    assert abs(rre_deg(Rz, np.eye(3)) - 90.0) < 1e-9
    assert abs(rte_m([0.003, 0.004, 0], [0, 0, 0]) - 0.005) < 1e-12
    assert rre_deg(np.eye(3), np.eye(3)) == 0.0               # planted: identical rotations read 0


def test_clean_transform_refuses_to_relabel_a_reflection():
    T = make_transform(axis_angle_matrix([1, 1, 0], 0.3), [0, 0, 1])
    T[:3, :3] *= 1.0 + 1e-10
    assert np.allclose(validate_transform(clean_transform(T)), T, atol=1e-9)
    M = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(TransformError):
        clean_transform(M)
