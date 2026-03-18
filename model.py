# model.py
import torch
import torch.nn as nn
from torchvision import models

# ---------------------------
# Area-Aware Attention Module
# ---------------------------
class AreaAttention(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        A = self.attn(x)          # A = σ(Conv1x1(F_cnn))
        return x * A              # F_area = F_cnn ⊙ A


# ---------------------------
# CNN + Area-Aware Model
# ---------------------------
class CNN_AreaAware(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()

        backbone = models.resnet50(weights="IMAGENET1K_V1")
        self.cnn = nn.Sequential(*list(backbone.children())[:-2])  # feature map
        self.out_channels = 2048

        self.area_attn = AreaAttention(self.out_channels)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.classifier = nn.Sequential(
            nn.Linear(self.out_channels, 512),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        F_cnn = self.cnn(x)            # CNN feature map
        F_area = self.area_attn(F_cnn) # Area-aware attention
        pooled = self.pool(F_area).flatten(1)
        return self.classifier(pooled)
