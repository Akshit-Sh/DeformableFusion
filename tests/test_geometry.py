import numpy as np

from deformablefusion.geometry import (
    pixel_to_patch,
    get_nearest_xyz,
    estimate_rigid_transform,
    run_ransac_3d,
)


def test_pixel_to_patch():
    points = np.array([[0, 0], [639, 479], [320, 240]])
    assert pixel_to_patch(points).tolist() == [0, 767, 400]


def test_kabsch_recovers_rigid_transform():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(100, 3))

    angle = 0.4
    R_true = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    t_true = np.array([1.0, 2.0, 3.0])
    B = (R_true @ A.T).T + t_true

    R, t = estimate_rigid_transform(A, B)

    assert np.allclose(R, R_true, atol=1e-6)
    assert np.allclose(t, t_true, atol=1e-6)


def test_ransac_rejects_outliers():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(100, 3))

    angle = 0.4
    R_true = np.array([
        [np.cos(angle), -np.sin(angle), 0],
        [np.sin(angle), np.cos(angle), 0],
        [0, 0, 1]
    ])
    t_true = np.array([1.0, 2.0, 3.0])
    B = (R_true @ A.T).T + t_true

    outliers = rng.choice(100, 25, replace=False)
    B[outliers] = rng.normal(0, 10, size=(25, 3))

    mask, _, _ = run_ransac_3d(
        A, B, threshold=3.0, iterations=2000, seed=42
    )

    assert mask.sum() == 75
    assert not np.any(mask[outliers])


def test_get_nearest_xyz_respects_validity_mask():
    xyz_map = np.zeros((768, 3), dtype=np.float32)
    valid_mask = np.ones(768, dtype=bool)

    xyz_map[0] = [10, 20, 30]
    xyz_map[767] = [40, 50, 60]
    valid_mask[767] = False

    points = np.array([[0, 0], [639, 479]], dtype=np.float32)

    xyz, valid = get_nearest_xyz(points, xyz_map, valid_mask)

    assert xyz.shape == (2, 3)
    assert np.allclose(xyz[0], [10, 20, 30])
    assert valid.tolist() == [True, False]
