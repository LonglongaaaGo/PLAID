"""Pre-trained feature extractors used by PLAID.

Each extractor returns three feature maps (shallow to deep). PLAID keeps
every ``channel_stride``-th channel of each map before concatenating them.
"""
import torch
import torch.nn as nn
import torchvision

# ImageNet weights used in the paper experiments.
RESNET_URLS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-5c106cde.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-333f7ec4.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-19c8e357.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-5d3b4d8f.pth",
    "resnet152": "https://download.pytorch.org/models/resnet152-b121ed2d.pth",
}

VIT_CHECKPOINTS = {
    "vit_base": "google/vit-base-patch16-224",
    "vit_large": "google/vit-large-patch16-224-in21k",
    "vit_huge": "google/vit-huge-patch14-224-in21k",
}


class ResNetFeatures(nn.Module):
    channel_stride = 16

    def __init__(self, name, pretrained=True):
        super().__init__()
        net = getattr(torchvision.models, name)(weights=None)
        if pretrained:
            net.load_state_dict(torch.hub.load_state_dict_from_url(RESNET_URLS[name], progress=True))
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.layer1, self.layer2, self.layer3 = net.layer1, net.layer2, net.layer3

    def forward(self, x):
        f1 = self.layer1(self.stem(x))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        return [f1, f2, f3]


class DenseNetFeatures(nn.Module):
    channel_stride = 16

    def __init__(self, name, pretrained=True):
        super().__init__()
        net = getattr(torchvision.models, name)(weights="IMAGENET1K_V1" if pretrained else None)
        self.f = net.features

    def forward(self, x):
        f = self.f
        x = f.pool0(f.relu0(f.norm0(f.conv0(x))))
        f1 = f.denseblock1(x)
        f2 = f.denseblock2(f.transition1(f1))
        f3 = f.denseblock3(f.transition2(f2))
        return [f1, f2, f3]


class ConvNeXtFeatures(nn.Module):
    channel_stride = 1

    def __init__(self, name, pretrained=True):
        super().__init__()
        net = getattr(torchvision.models, name)(weights="IMAGENET1K_V1" if pretrained else None)
        self.f = net.features

    def forward(self, x):
        f1 = self.f[0](x)   # stem
        f2 = self.f[1](f1)  # stage 1
        f3 = self.f[2](f2)  # downsampling to stage 2
        return [f1, f2, f3]


class ViTFeatures(nn.Module):
    """Patch tokens after each third of the transformer blocks."""

    channel_stride = 16

    def __init__(self, name, pretrained=True):
        super().__init__()
        from transformers import ViTConfig, ViTModel

        ckpt = VIT_CHECKPOINTS[name]
        if pretrained:
            self.vit = ViTModel.from_pretrained(ckpt, add_pooling_layer=False)
        else:
            self.vit = ViTModel(ViTConfig.from_pretrained(ckpt), add_pooling_layer=False)
        n = self.vit.config.num_hidden_layers
        self.taps = [n // 3, 2 * n // 3, n]

    @staticmethod
    def _to_map(tokens):
        tokens = tokens[:, 1:, :]  # drop [CLS]
        b, n, d = tokens.shape
        h = int(n ** 0.5)
        return tokens.permute(0, 2, 1).reshape(b, d, h, h)

    def forward(self, x):
        # hidden_states[i] is the output of block i (before the final layer norm)
        hidden = self.vit(pixel_values=x, output_hidden_states=True).hidden_states
        return [self._to_map(hidden[i]) for i in self.taps]


BACKBONES = {
    **{k: ResNetFeatures for k in RESNET_URLS},
    "densenet121": DenseNetFeatures,
    "densenet161": DenseNetFeatures,
    "convnext_tiny": ConvNeXtFeatures,
    "convnext_small": ConvNeXtFeatures,
    "convnext_base": ConvNeXtFeatures,
    **{k: ViTFeatures for k in VIT_CHECKPOINTS},
}


def build_backbone(name, pretrained=True):
    if name not in BACKBONES:
        raise ValueError(f"Unknown backbone '{name}'. Choose from {sorted(BACKBONES)}")
    return BACKBONES[name](name, pretrained=pretrained).eval()
