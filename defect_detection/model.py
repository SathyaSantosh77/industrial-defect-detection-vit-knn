"""The 4-channel ViT feature extractor."""
import torch
import torch.nn as nn

BASE_MODEL = "google/vit-base-patch16-224"


def patch_to_four_channels(model):
    """Replace the patch-embedding conv with a 4-input-channel copy: RGB weights kept, the 4th channel's weights set
    to the mean of the RGB filters. Returns the same model, changed in place."""
    old = model.embeddings.patch_embeddings.projection
    new = nn.Conv2d(4, old.out_channels, kernel_size=old.kernel_size, stride=old.stride, padding=old.padding)
    with torch.no_grad():
        new.weight[:, :3] = old.weight
        new.weight[:, 3:4] = old.weight.mean(dim=1, keepdim=True)
        new.bias.copy_(old.bias)
    model.embeddings.patch_embeddings.projection = new
    model.config.num_channels = 4
    model.embeddings.patch_embeddings.num_channels = 4
    return model


def load_feature_extractor(base: str = BASE_MODEL):
    from transformers import ViTModel

    return patch_to_four_channels(ViTModel.from_pretrained(base)).eval()


@torch.no_grad()
def cls_embedding(model, pixel_values) -> torch.Tensor:
    """The CLS token of the last layer: [B, hidden]."""
    return model(pixel_values=pixel_values).last_hidden_state[:, 0, :]
