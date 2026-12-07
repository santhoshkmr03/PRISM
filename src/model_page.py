"""Page branch model: ConvNeXt-Tiny (primary) or ResNet-50 (fallback) patch encoder + Attention MIL pooling."""

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as models

from src import config
from src import preprocess


class PatchEncoder(nn.Module):
    """Encode image patches into feature vectors using ConvNeXt-Tiny or ResNet-50."""

    def __init__(self, backbone_name: Optional[str] = None, pretrained: bool = True):
        """Initialise the backbone (removing the classification head)."""
        super().__init__()
        if backbone_name is None:
            backbone_name = config.BACKBONE
        backbone_name = backbone_name.lower()

        if backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=weights)
            self.feature_dim = base.classifier[2].in_features  # 768
            base.classifier = nn.Identity()
            self.backbone = base
        elif backbone_name == "resnet50":
            if pretrained:
                try:
                    base = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
                except Exception:
                    base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            else:
                base = models.resnet50(weights=None)
            self.feature_dim = base.fc.in_features  # 2048
            self.backbone = nn.Sequential(*list(base.children())[:-1])
        else:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Supported backbones: {', '.join(config.SUPPORTED_BACKBONES)}."
            )

        self.backbone_name = backbone_name
        # Replicate single-channel grayscale patch to 3 channels for ImageNet backbones
        self.channel_expand = nn.Conv2d(1, 3, kernel_size=1, bias=False)
        nn.init.constant_(self.channel_expand.weight, 1.0 / 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: (B, 1, 224, 224) → (B, feature_dim)."""
        x = self.channel_expand(x)
        features = self.backbone(x)
        return features.view(features.size(0), -1)


class AttentionMIL(nn.Module):
    """Attention-based multiple-instance learning pooling (Ilse et al., 2018)."""

    def __init__(self, feature_dim: int, attention_dim: Optional[int] = None):
        """Initialise attention MLP."""
        super().__init__()
        if attention_dim is None:
            attention_dim = config.PAGE_ATTENTION_DIM
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
        )

    def forward(self, features: torch.Tensor):
        """Pool instance features via attention. (N, D) → (D,), (N,) weights."""
        attn_logits = self.attention(features)
        attn_weights = torch.softmax(attn_logits, dim=0)
        embedding = (attn_weights * features).sum(dim=0)
        return embedding, attn_weights.squeeze(1)


class PageModel(nn.Module):
    """Full page-level model: patches → encoder → attention pooling → logit."""

    def __init__(
        self,
        backbone_name: Optional[str] = None,
        attention_dim: Optional[int] = None,
        pretrained: bool = True,
    ):
        """Initialise page model components."""
        super().__init__()
        self.encoder = PatchEncoder(backbone_name, pretrained=pretrained)
        self.pooling = AttentionMIL(self.encoder.feature_dim, attention_dim)
        self.head = nn.Linear(self.encoder.feature_dim, 1)

    def forward(self, page_tensor: torch.Tensor):
        """Forward: page tensor (1, H, W) → (logit, attention_weights)."""
        patches = preprocess.extract_patches(page_tensor)
        device = next(self.parameters()).device
        patches = patches.to(device)
        features = self.encoder(patches)
        embedding, attn_weights = self.pooling(features)
        logit = self.head(embedding)
        return logit, attn_weights


def create_page_model(
    backbone_name: Optional[str] = None,
    pretrained: bool = True,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> PageModel:
    """Instantiate a PageModel and move it to the target device."""
    target_device = device or config.DEVICE
    model = PageModel(backbone_name=backbone_name, pretrained=pretrained).to(target_device)
    if verbose:
        n_params = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"PageModel ({model.encoder.backbone_name}) created: "
            f"{n_params:,} params ({n_train:,} trainable) on {target_device}"
        )
    return model
