import torch
import torch.nn as nn
from typing import Dict, Any, Union
import numpy as np
from abc import ABC, abstractmethod

from agentic_pathology.models.encoders import TileEncoder
from agentic_pathology.models.aggregators import GatedAttentionMIL, MeanPooling

class PrimaryModel(ABC):
    @abstractmethod
    def predict(self, x: Any) -> Dict[str, Any]:
        pass
    
    @abstractmethod
    def load(self, path: str):
        pass

class WSIClassifier(nn.Module, PrimaryModel):
    def __init__(self, backbone: str = "resnet50", aggregator: str = "attention", n_classes: int = 2):
        super().__init__()
        self.encoder = TileEncoder(backbone=backbone)
        dim = self.encoder.out_dim
        
        if aggregator == "attention":
            self.aggregator = GatedAttentionMIL(in_features=dim, n_classes=n_classes)
        else:
            self.aggregator = MeanPooling(in_features=dim, n_classes=n_classes)
            
    def forward(self, tiles: torch.Tensor):
        """
        tiles: (B, N, C, H, W) or (N, C, H, W) if B=1
        """
        if tiles.dim() == 5:
            B, N, C, H, W = tiles.shape
            tiles = tiles.view(-1, C, H, W)
            feats = self.encoder(tiles) # (B*N, D)
            feats = feats.view(B, N, -1)
        elif tiles.dim() == 4:
            # Assumes single bag
            feats = self.encoder(tiles) # (N, D)
            feats = feats.unsqueeze(0) # (1, N, D)
            
        return self.aggregator(feats)
        
    def predict(self, tiles: torch.Tensor) -> Dict[str, Any]:
        self.eval()
        with torch.no_grad():
            out = self.forward(tiles)
        return out
        
    def load(self, path: str):
        self.load_state_dict(torch.load(path, map_location='cpu'))

class CytologyClassifier(nn.Module, PrimaryModel):
    def __init__(self, backbone: str = "resnet50", n_classes: int = 2):
        super().__init__()
        self.encoder = TileEncoder(backbone=backbone)
        self.head = nn.Linear(self.encoder.out_dim, n_classes)
        
    def forward(self, img: torch.Tensor):
        """
        img: (B, C, H, W)
        """
        feat = self.encoder(img)
        logits = self.head(feat)
        return {
            "logits": logits,
            "probs": torch.softmax(logits, dim=1),
            "embedding": feat
        }
    
    def predict(self, img: torch.Tensor) -> Dict[str, Any]:
        self.eval()
        with torch.no_grad():
            out = self.forward(img)
        return out
        
    def load(self, path: str):
        self.load_state_dict(torch.load(path, map_location='cpu'))
