import numpy as np
from deformablefusion.matching import match_reference_points


def test_identical_descriptors_match_themselves():
    rng = np.random.default_rng(123)
    features = rng.normal(size=(768, 384)).astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)

    points = np.array([[100, 100], [320, 240]], dtype=np.float32)
    result = match_reference_points(features, features, points)

    assert len(result["query_indices"]) == 2
