"""Score metal-nut images for defects with the published kNN model.

Usage:
    python score_images.py path/to/images/ [--threshold 12.0]

Downloads google/vit-base-patch16-224 and the fitted kNN (Sathya77/ViT_MvTec) on first use. Without --threshold,
the mean + 2·std of the scores in this batch is used, as in the notebook.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

from defect_detection.model import cls_embedding, load_feature_extractor
from defect_detection.preprocess import to_tensor
from defect_detection.scoring import anomaly_scores, predict, threshold

HUB_REPO = "Sathya77/ViT_MvTec"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    paths = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not paths:
        raise SystemExit(f"No .png or .jpg images in {args.folder}")
    model = load_feature_extractor()
    knn = joblib.load(hf_hub_download(HUB_REPO, "knn.pkl"))
    embeddings = np.vstack([cls_embedding(model, to_tensor(Image.open(p))).numpy() for p in paths])
    scores = anomaly_scores(knn, embeddings)
    limit = args.threshold if args.threshold is not None else threshold(scores)
    for path, score, label in zip(paths, scores, predict(scores, limit)):
        print(f"{path.name}: score {score:.2f} -> {'DEFECT' if label else 'good'}")
    print(f"threshold {limit:.2f}")


if __name__ == "__main__":
    main()
