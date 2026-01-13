import torch
import torch.nn as nn
from monai.networks.nets import ResNet
from monai.networks.layers import Act, Conv

class BaselineClassifier(nn.Module):
    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 4,
        num_classes: int = 2,
    ):
        super().__init__()
        # Using a lightweight ResNet18 for 3D
        self.encoder = ResNet(
            block="basic",
            layers=[2, 2, 2, 2],
            block_inplanes=[64, 128, 256, 512],
            spatial_dims=spatial_dims,
            n_input_channels=in_channels,
            num_classes=num_classes 
        )
        
    def forward(self, x):
        return self.encoder(x)
