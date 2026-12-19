"""Measure the detector on an MVTec AD category.

Usage:
    python evaluate.py path/to/metal_nut [--scores scores.csv]

Works with MVTec's own layout (test/good/000.png, test/bent/000.png) and with a flat test folder whose file names
end in the first letter of the kind (test/000g.png, test/000b.png). Prints the AUROC per defect type, which needs no
threshold, and the accuracy, precision and recall at the default threshold.
"""
import argparse
import csv
from pathlib import Path

from defect_detection.evaluation import GOOD, detection_report, roc_auc
from defect_detection.images import IMAGE_TYPES, embed_images, list_images
from defect_detection.model import load_feature_extractor
from defect_detection.scoring import anomaly_scores, fit_knn, training_threshold


def labelled_images(root: Path) -> list[tuple[Path, str]]:
    """[(image, kind)] where kind is "good" or the defect type."""
    test = root / "test"
    folders = sorted(p for p in test.iterdir() if p.is_dir())
    if folders:
        return [(p, f.name) for f in folders for p in sorted(f.iterdir()) if p.suffix.lower() in IMAGE_TYPES]
    defects = [p.name for p in (root / "ground_truth").iterdir() if p.is_dir()]
    kinds = {name[0]: name for name in [GOOD, *defects]}
    if len(kinds) != len(defects) + 1:
        raise SystemExit("Two kinds start with the same letter: use MVTec's sub-folder layout for this category")
    return [(p, kinds[p.stem[-1]]) for p in list_images(test)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("category", type=Path, help="an MVTec category folder with train/ and test/")
    parser.add_argument("--scores", help="write every test image's kind and score to this CSV file")
    args = parser.parse_args()

    train = args.category / "train"
    good = train / GOOD if (train / GOOD).is_dir() else train
    images = labelled_images(args.category)
    model = load_feature_extractor()
    knn = fit_knn(embed_images(model, list_images(good)))
    scores = anomaly_scores(knn, embed_images(model, [path for path, _ in images]))
    labels = [int(kind != GOOD) for _, kind in images]

    print(f"AUROC {roc_auc(labels, scores):.3f} on {len(images)} images ({sum(labels)} defective)")
    for defect in sorted({kind for _, kind in images} - {GOOD}):
        picked = [i for i, (_, kind) in enumerate(images) if kind in (defect, GOOD)]
        print(f"  {defect}: {roc_auc([labels[i] for i in picked], scores[picked]):.3f}")
    limit = training_threshold(knn)
    report = detection_report(labels, scores, limit)
    print(f"threshold {limit:.2f}: " + ", ".join(f"{name} {value:.1%}" for name, value in report.items()))
    if args.scores:
        with open(args.scores, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "kind", "score"])
            writer.writerows([path.name, kind, f"{score:.4f}"] for (path, kind), score in zip(images, scores))


if __name__ == "__main__":
    main()
