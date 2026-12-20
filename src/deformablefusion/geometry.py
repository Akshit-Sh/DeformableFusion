import numpy as np


def pixel_to_patch(
    points,
    image_size=(640, 480),
    grid_size=(32, 24),
):
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (N, 2).")

    image_w, image_h = image_size
    grid_w, grid_h = grid_size

    x = np.clip(
        (points[:, 0] / image_w * grid_w).astype(int),
        0, grid_w - 1
    )
    y = np.clip(
        (points[:, 1] / image_h * grid_h).astype(int),
        0, grid_h - 1
    )

    return y * grid_w + x


def get_nearest_xyz(
    points,
    xyz_map,
    valid_mask,
    image_size=(640, 480),
    grid_size=(32, 24),
):
    points = np.asarray(points, dtype=np.float32)
    xyz_map = np.asarray(xyz_map, dtype=np.float32)
    valid_mask = np.asarray(valid_mask, dtype=bool)

    if xyz_map.shape != (grid_size[0] * grid_size[1], 3):
        raise ValueError("XYZ map must have shape (768, 3).")

    if valid_mask.shape != (len(xyz_map),):
        raise ValueError("Validity mask shape does not match XYZ map.")

    indices = pixel_to_patch(points, image_size, grid_size)
    xyz = xyz_map[indices]

    valid = valid_mask[indices] & np.all(np.isfinite(xyz), axis=1)

    return xyz, valid


def estimate_rigid_transform(A, B):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if A.shape != B.shape or A.ndim != 2 or A.shape[1] != 3:
        raise ValueError("A and B must have matching shape (N, 3).")

    if len(A) < 3:
        raise ValueError("At least 3 points are required.")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("Input points must be finite.")

    centroid_A = A.mean(axis=0)
    centroid_B = B.mean(axis=0)

    AA = A - centroid_A
    BB = B - centroid_B

    H = AA.T @ BB
    U, _, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = centroid_B - R @ centroid_A

    return R, t


def run_ransac_3d(
    A,
    B,
    threshold=6.0,
    iterations=2000,
    seed=42,
):
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if A.shape != B.shape or A.ndim != 2 or A.shape[1] != 3:
        raise ValueError("A and B must have matching shape (N, 3).")

    if not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("Input points must be finite.")

    if threshold <= 0 or iterations < 1:
        raise ValueError("Threshold and iterations must be positive.")

    if len(A) < 3:
        return np.zeros(len(A), dtype=bool), None, None

    rng = np.random.default_rng(seed)
    best_mask = np.zeros(len(A), dtype=bool)
    best_count = 0

    for _ in range(iterations):
        sample = rng.choice(len(A), 3, replace=False)

        try:
            R, t = estimate_rigid_transform(A[sample], B[sample])
        except np.linalg.LinAlgError:
            continue

        predicted = (R @ A.T).T + t
        residuals = np.linalg.norm(predicted - B, axis=1)
        mask = residuals < threshold
        count = int(mask.sum())

        if count > best_count:
            best_count = count
            best_mask = mask

    if best_count < 3:
        return best_mask, None, None

    R, t = estimate_rigid_transform(A[best_mask], B[best_mask])

    predicted = (R @ A.T).T + t
    residuals = np.linalg.norm(predicted - B, axis=1)
    final_mask = residuals < threshold

    if final_mask.sum() >= 3:
        R, t = estimate_rigid_transform(A[final_mask], B[final_mask])

    return final_mask, R, t
