import torch
from transformers import ViTConfig, ViTModel

from defect_detection.model import cls_embedding, patch_to_four_channels


def tiny_vit():
    """A randomly initialised small ViT, so the test downloads nothing."""
    return ViTModel(ViTConfig(image_size=32, patch_size=16, hidden_size=32, num_hidden_layers=1,
                              num_attention_heads=2, intermediate_size=64))


def test_fourth_channel_is_the_mean_of_rgb_and_rgb_is_kept():
    model = tiny_vit()
    rgb = model.embeddings.patch_embeddings.projection.weight.clone()
    w = patch_to_four_channels(model).embeddings.patch_embeddings.projection.weight
    assert w.shape[1] == 4
    assert torch.allclose(w[:, :3], rgb)
    assert torch.allclose(w[:, 3:4], rgb.mean(dim=1, keepdim=True))


def test_four_channel_input_gives_one_cls_vector_per_image():
    model = patch_to_four_channels(tiny_vit()).eval()
    assert cls_embedding(model, torch.rand(3, 4, 32, 32)).shape == (3, 32)


def test_the_bias_of_the_first_layer_is_kept():
    """Without this the layer keeps a random bias and the embeddings change on every run."""
    model = tiny_vit()
    bias = model.embeddings.patch_embeddings.projection.bias.clone()
    assert torch.equal(patch_to_four_channels(model).embeddings.patch_embeddings.projection.bias, bias)
