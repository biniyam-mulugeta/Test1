import torch
import torch.nn as nn
import torchvision.models as models

class TileEncoder(nn.Module):
    def __init__(self, backbone: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone
        
        if backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet50(weights=weights)
            # Remove classification head (fc)
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.out_dim = 2048
        elif backbone == "resnet18":
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            resnet = models.resnet18(weights=weights)
            self.features = nn.Sequential(*list(resnet.children())[:-1])
            self.out_dim = 512
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
            
    def forward(self, x):
        """
        x: (B, C, H, W)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return x
