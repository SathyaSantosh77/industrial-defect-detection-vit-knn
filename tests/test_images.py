import numpy as np
import pytest
import torch
from PIL import Image

from defect_detection.images import embed_images, list_images

pytest.importorskip("cv2")


class MeanModel(torch.nn.Module):
    """Stand-in for the ViT: the 'CLS token' is the mean of each of the 4 input channels."""
    def forward(self, pixel_values):
        token = pixel_values.mean(dim=(2, 3))[:, None, :]
        return type("Output", (), {"last_hidden_state": token})()


def save_noise(path, seed):
    pixels = np.random.default_rng(seed).integers(0, 255, (40, 40, 3), dtype="uint8")
    Image.fromarray(pixels).save(path)


def test_only_images_are_listed_in_name_order(tmp_path):
    save_noise(tmp_path / "b.png", 0)
    save_noise(tmp_path / "a.PNG", 1)
    (tmp_path / "notes.txt").write_text("x")
    assert [p.name for p in list_images(tmp_path)] == ["a.PNG", "b.png"]


def test_a_missing_or_empty_folder_gives_a_clear_message(tmp_path):
    with pytest.raises(SystemExit, match="No images in"):
        list_images(tmp_path)
    with pytest.raises(SystemExit, match="Not a folder"):
        list_images(tmp_path / "nowhere")


def test_batching_does_not_change_the_embeddings(tmp_path):
    for i in range(5):
        save_noise(tmp_path / f"{i}.png", i)
    paths = list_images(tmp_path)
    one_by_one, batched = embed_images(MeanModel(), paths, 1), embed_images(MeanModel(), paths, 2)
    assert batched.shape == (5, 4)
    assert np.allclose(one_by_one, batched)
