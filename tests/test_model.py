import sys
import os
sys.path.append(os.getcwd())
import torch
from src.models.unet import BaselineUNet
from src.models.classifier import BaselineClassifier

def test_models():
    # Setup
    device = "cpu"
    input_shape = (1, 4, 64, 64, 64) # Batch, C, D, H, W (smaller for speed)
    x = torch.randn(input_shape).to(device)
    
    # 1. Test UNet
    print("Testing UNet...")
    unet = BaselineUNet(
        in_channels=4,
        out_channels=4
    ).to(device)
    
    out_seg = unet(x)
    assert out_seg.shape == input_shape # UNet preserves shape
    print(f"UNet Verified. Output: {out_seg.shape}")
    
    # 2. Test Classifier
    print("Testing Classifier...")
    cls_model = BaselineClassifier(
        in_channels=4,
        num_classes=2
    ).to(device)
    
    out_cls = cls_model(x)
    # ResNet output shape: [Batch, num_classes]
    assert out_cls.shape == (1, 2)
    print(f"Classifier Verified. Output: {out_cls.shape}")

if __name__ == "__main__":
    test_models()
