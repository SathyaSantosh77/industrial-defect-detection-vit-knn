"""Image preprocessing exactly as in the notebook: 224×224 RGB, per-image standardisation, plus a Canny edge channel."""
import numpy as np
from PIL import Image

SIZE = 224
CANNY_LOW, CANNY_HIGH = 100, 200


def resize(img: Image.Image, size: int = SIZE) -> Image.Image:
    return img.convert("RGB").resize((size, size), resample=Image.BICUBIC)


def to_four_channels(img: Image.Image) -> np.ndarray:
    """(H, W, 4) float32: RGB standardised by the image's own mean/std, then the Canny edge map in [0, 1]."""
    import cv2   # imported here so the rest of the package works without OpenCV

    raw = np.array(img).astype("uint8")
    edges = cv2.Canny(raw, CANNY_LOW, CANNY_HIGH)[..., None].astype("float32") / 255.0
    rgb = raw.astype("float32") / 255.0
    rgb = (rgb - rgb.mean()) / (rgb.std() + 1e-7)
    return np.concatenate([rgb, edges], axis=-1)


def to_tensor(img: Image.Image):
    """A ready model input: [1, 4, 224, 224] float tensor."""
    import torch

    return torch.tensor(to_four_channels(resize(img))).permute(2, 0, 1).unsqueeze(0).float()
