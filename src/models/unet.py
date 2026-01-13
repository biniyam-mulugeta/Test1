import torch
import torch.nn as nn
from monai.networks.nets import UNet

class BaselineUNet(nn.Module):
    def __init__(
        self,
        spatial_dims: int = 3,
        in_channels: int = 4,
        out_channels: int = 4, # Background, Enhancing, Edema, Necrosis
        channels: tuple = (32, 64, 128, 256),
        strides: tuple = (2, 2, 2),
        num_res_units: int = 2,
    ):
        super().__init__()
        self.model = UNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
            norm="INSTANCE"
        )
        
    def forward(self, x):
        return self.model(x)

def get_model(config):
    """Factory function to create model from config dict."""
    return BaselineUNet(
        spatial_dims=3,
        in_channels=config.model.in_channels,
        out_channels=config.model.out_channels,
        channels=(32, 64, 128, 256),
        strides=(2, 2, 2)
    )
