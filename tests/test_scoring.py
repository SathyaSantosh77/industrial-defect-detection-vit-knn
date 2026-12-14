import numpy as np
import pytest

from defect_detection.scoring import predict, threshold

pytest.importorskip("sklearn")


def test_far_away_points_score_higher_and_are_flagged():
    from defect_detection.scoring import anomaly_scores, fit_knn

    rng = np.random.default_rng(0)
    normal = rng.normal(0, 1, size=(200, 8))
    tests = np.vstack([rng.normal(0, 1, size=(20, 8)), rng.normal(10, 1, size=(2, 8))])
    scores = anomaly_scores(fit_knn(normal), tests)
    assert scores[-2:].min() > scores[:-2].max()
    assert predict(scores, threshold(scores)).tolist()[-2:] == [1, 1]


def test_threshold_is_mean_plus_two_std():
    scores = np.array([1.0, 2.0, 3.0])
    assert threshold(scores) == pytest.approx(2.0 + 2 * scores.std())
    assert predict(scores, 2.5).tolist() == [0, 0, 1]
