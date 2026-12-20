import numpy as np
from deformablefusion.matching import match_reference_points


def make_features():
    rng = np.random.default_rng(123)
    features = rng.normal(size=(768, 384)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    return features


def test_identical_features_produce_mutual_matches():
    features = make_features()
    points = np.array([
        [10, 10], [100, 100], [320, 240], [500, 350]
    ], dtype=np.float32)

    result = match_reference_points(features, features, points)

    assert len(result["query_indices"]) == len(points)
    errors = np.linalg.norm(
        result["target_points"] - result["source_points"], axis=1
    )
    assert np.all(errors < 4.0)


def test_correspondence_outputs_are_finite():
    features = make_features()
    points = np.array([[100, 100], [320, 240]], dtype=np.float32)

    result = match_reference_points(features, features, points)

    assert np.all(np.isfinite(result["target_points"]))
    assert np.all(np.isfinite(result["similarity"]))
    assert np.all(np.isfinite(result["margin"]))


def test_target_coordinates_within_image():
    features = make_features()
    points = np.array([[100, 100], [320, 240]], dtype=np.float32)

    result = match_reference_points(features, features, points)

    target = result["target_points"]
    assert np.all(target[:, 0] >= 0)
    assert np.all(target[:, 0] <= 640)
    assert np.all(target[:, 1] >= 0)
    assert np.all(target[:, 1] <= 480)
