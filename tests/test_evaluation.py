import pytest

from defect_detection.evaluation import detection_report, roc_auc


def test_perfect_random_and_reversed_rankings():
    assert roc_auc([0, 0, 1, 1], [1, 2, 3, 4]) == 1.0
    assert roc_auc([0, 1, 0, 1], [5, 5, 5, 5]) == 0.5
    assert roc_auc([1, 1, 0, 0], [1, 2, 3, 4]) == 0.0


def test_auroc_needs_both_kinds_of_images():
    with pytest.raises(ValueError, match="both good and defective"):
        roc_auc([1, 1], [1.0, 2.0])


def test_report_counts_missed_and_false_defects():
    report = detection_report([1, 1, 1, 0, 0], [9, 8, 1, 7, 2], limit=5)
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["recall"] == pytest.approx(2 / 3)
    assert report["accuracy"] == pytest.approx(3 / 5)


def test_nothing_flagged_gives_zero_precision_not_an_error():
    assert detection_report([1, 0], [1, 1], limit=5)["precision"] == 0.0
