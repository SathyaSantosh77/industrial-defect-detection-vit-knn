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


def test_training_threshold_flags_a_batch_where_most_parts_are_defective():
    """mean + 2·std of the batch itself misses these: the defects pull the limit up."""
    from defect_detection.scoring import anomaly_scores, fit_knn, training_threshold

    rng = np.random.default_rng(0)
    knn = fit_knn(rng.normal(0, 1, size=(200, 8)))
    scores = anomaly_scores(knn, rng.normal(6, 1, size=(20, 8)))
    assert predict(scores, training_threshold(knn)).all()
    assert predict(scores, threshold(scores)).sum() <= 1
