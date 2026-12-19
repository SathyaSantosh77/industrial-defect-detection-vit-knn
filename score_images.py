"""Score images of a part for defects, given a folder of good examples of the same part.

Usage:
    python score_images.py path/to/images/ --good path/to/metal_nut/train/ [--threshold 10.0]

The good images are embedded with the 4-channel ViT (google/vit-base-patch16-224 is downloaded on first use) and each
new image is scored by its distance to them. Without --threshold, the limit comes from the good images themselves.

The kNN file on the Hugging Face Hub (knn.pkl) is not used: the notebook that made it did not copy the bias of the
first layer when adding the 4th channel, so its embeddings used a random bias and do not match this model's.
"""
import argparse

from defect_detection.images import embed_images, list_images
from defect_detection.model import load_feature_extractor
from defect_detection.scoring import anomaly_scores, fit_knn, predict, training_threshold


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="images to check")
    parser.add_argument("--good", required=True, help="folder of defect-free images of the same part")
    parser.add_argument("--threshold", type=float, default=None)
    args = parser.parse_args()

    paths, good_paths = list_images(args.folder), list_images(args.good)
    model = load_feature_extractor()
    knn = fit_knn(embed_images(model, good_paths))
    scores = anomaly_scores(knn, embed_images(model, paths))
    limit = args.threshold if args.threshold is not None else training_threshold(knn)
    for path, score, label in zip(paths, scores, predict(scores, limit)):
        print(f"{path.name}: score {score:.2f} -> {'DEFECT' if label else 'good'}")
    print(f"threshold {limit:.2f}")


if __name__ == "__main__":
    main()
