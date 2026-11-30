import torch
import torch.nn as nn
from torchvision import models


class CNNModel(nn.Module):

    def __init__(self, num_classes=4, pretrained=True):
        super(CNNModel, self).__init__()

        # Load pretrained VGG16
        weights = (
            models.VGG16_Weights.IMAGENET1K_V1
            if pretrained else None
        )

        self.vgg16 = models.vgg16(weights=weights)

        # Replace the original classification layer
        in_features = self.vgg16.classifier[6].in_features

        self.vgg16.classifier[6] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):
        return self.vgg16(x)