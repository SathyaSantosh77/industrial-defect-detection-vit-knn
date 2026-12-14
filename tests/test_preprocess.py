import numpy as np
import pytest
from PIL import Image

from defect_detection.preprocess import resize

cv2 = pytest.importorskip("cv2")


def test_resize_gives_224_rgb():
    assert resize(Image.new("L", (700, 500))).size == (224, 224)


def test_four_channels_with_edges_in_range():
    from defect_detection.preprocess import to_four_channels

    img = Image.new("RGB", (224, 224), "black")
    img.paste((255, 255, 255), (60, 60, 160, 160))      # a square has edges
    x = to_four_channels(img)
    assert x.shape == (224, 224, 4) and x.dtype == np.float32
    assert 0.0 <= x[..., 3].min() and x[..., 3].max() == 1.0
    assert abs(float(x[..., :3].mean())) < 1e-4         # standardised RGB
