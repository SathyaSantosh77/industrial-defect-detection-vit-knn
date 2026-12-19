"""Finding images in a folder and turning them into embeddings."""
from pathlib import Path

import numpy as np
from PIL import Image

from .model import cls_embedding
from .preprocess import to_tensor

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(folder) -> list[Path]:
    """The images directly inside `folder`, sorted by name."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"Not a folder: {folder}")
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not paths:
        raise SystemExit(f"No images in {folder}")
    return paths


def embed_images(model, paths, batch_size: int = 16) -> np.ndarray:
    """One CLS embedding per image, computed in batches: [number of images, hidden size]."""
    import torch

    vectors = []
    for start in range(0, len(paths), batch_size):
        tensors = []
        for path in paths[start:start + batch_size]:
            with Image.open(path) as image:
                tensors.append(to_tensor(image))
        vectors.append(cls_embedding(model, torch.cat(tensors)).cpu().numpy())
    return np.vstack(vectors)
