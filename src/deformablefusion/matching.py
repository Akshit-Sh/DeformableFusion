import numpy as np


def _normalize_features(features):
    features = np.asarray(features, dtype=np.float32)

    if features.ndim != 2:
        raise ValueError("Features must have shape (N, D).")

    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def interpolate_source_descriptor(
    features,
    x,
    y,
    image_size=(640, 480),
    grid_size=(32, 24),
):
    features = _normalize_features(features)
    image_w, image_h = image_size
    grid_w, grid_h = grid_size

    if len(features) != grid_w * grid_h:
        raise ValueError("Feature count does not match grid size.")

    feature_map = features.reshape(grid_h, grid_w, -1)

    gx = np.clip(x / (image_w / grid_w) - 0.5, 0, grid_w - 1)
    gy = np.clip(y / (image_h / grid_h) - 0.5, 0, grid_h - 1)

    x0, y0 = int(np.floor(gx)), int(np.floor(gy))
    x1 = min(x0 + 1, grid_w - 1)
    y1 = min(y0 + 1, grid_h - 1)

    dx, dy = gx - x0, gy - y0

    descriptor = (
        (1-dx)*(1-dy)*feature_map[y0, x0]
        + dx*(1-dy)*feature_map[y0, x1]
        + (1-dx)*dy*feature_map[y1, x0]
        + dx*dy*feature_map[y1, x1]
    )

    descriptor /= max(np.linalg.norm(descriptor), 1e-12)
    return descriptor.astype(np.float32)


def refine_peak(
    score_map,
    row,
    col,
    image_size=(640, 480),
    grid_size=(32, 24),
):
    image_w, image_h = image_size
    grid_w, grid_h = grid_size

    def offset(a, b, c):
        denominator = a - 2*b + c
        if abs(denominator) < 1e-12:
            return 0.0
        return float(np.clip(0.5 * (a-c) / denominator, -0.5, 0.5))

    dx = 0.0
    dy = 0.0

    if 0 < col < grid_w - 1:
        dx = offset(
            score_map[row, col-1],
            score_map[row, col],
            score_map[row, col+1],
        )

    if 0 < row < grid_h - 1:
        dy = offset(
            score_map[row-1, col],
            score_map[row, col],
            score_map[row+1, col],
        )

    x = (col + 0.5 + dx) * image_w / grid_w
    y = (row + 0.5 + dy) * image_h / grid_h

    return np.array([x, y], dtype=np.float32)


def match_reference_points(
    source_features,
    target_features,
    source_points,
    image_size=(640, 480),
    grid_size=(32, 24),
):
    source_features = _normalize_features(source_features)
    target_features = _normalize_features(target_features)
    source_points = np.asarray(source_points, dtype=np.float32)

    if source_features.shape != target_features.shape:
        raise ValueError("Source and target feature shapes must match.")

    if source_features.shape[0] != grid_size[0] * grid_size[1]:
        raise ValueError("Feature count does not match grid size.")

    if source_points.ndim != 2 or source_points.shape[1] != 2:
        raise ValueError("Source points must have shape (N, 2).")

    if not np.all(np.isfinite(source_points)):
        raise ValueError("Source points must be finite.")

    queries = np.stack([
        interpolate_source_descriptor(
            source_features, x, y, image_size, grid_size
        )
        for x, y in source_points
    ])

    similarity = queries @ target_features.T

    forward = np.argmax(similarity, axis=1)
    reverse = np.argmax(similarity, axis=0)

    query_ids = np.arange(len(source_points))
    mutual_mask = reverse[forward] == query_ids

    target_map = similarity.reshape(
        len(source_points), grid_size[1], grid_size[0]
    )

    target_points = np.array([
        refine_peak(
            target_map[i],
            forward[i] // grid_size[0],
            forward[i] % grid_size[0],
            image_size,
            grid_size,
        )
        for i in query_ids[mutual_mask]
    ], dtype=np.float32).reshape(-1, 2)

    sorted_scores = np.sort(similarity, axis=1)
    margins = sorted_scores[:, -1] - sorted_scores[:, -2]

    return {
        "query_indices": query_ids[mutual_mask],
        "source_points": source_points[mutual_mask],
        "target_points": target_points,
        "similarity": similarity[query_ids[mutual_mask], forward[mutual_mask]],
        "margin": margins[mutual_mask],
        "mutual_mask": mutual_mask,
    }
