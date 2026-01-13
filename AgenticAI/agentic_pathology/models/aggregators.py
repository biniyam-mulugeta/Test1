import torch
import torch.nn as nn
import torch.nn.functional as F

class GatedAttentionMIL(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25, n_classes: int = 2):
        super().__init__()
        self.L = in_features
        self.D = hidden_dim
        self.K = 1

        self.attention_V = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Tanh()
        )

        self.attention_U = nn.Sequential(
            nn.Linear(self.L, self.D),
            nn.Sigmoid()
        )

        self.attention_weights = nn.Linear(self.D, self.K)
        
        self.classifier = nn.Sequential(
            nn.Linear(self.L * self.K, n_classes)
        )
        
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, N, L) - Batch, Num bags (tiles), Features
        Note: Standard MIL assumes batch size 1 usually for variable N, or padded.
        We will assume x is (1, N, L) or we handle batch size > 1 with masking?
        Simplified: x is (N, L) corresponding to one case.
        """
        if x.dim() == 3 and x.size(0) == 1:
            x = x.squeeze(0) # (N, L)
            
        A_V = self.attention_V(x)  # N, D
        A_U = self.attention_U(x)  # N, D
        
        A = self.attention_weights(A_V * A_U) # N, K
        A = torch.transpose(A, 1, 0)  # K, N
        A = F.softmax(A, dim=1)  # softmax over N
        
        M = torch.mm(A, x)  # K, L
        
        Y_prob = self.classifier(M)
        
        return {
            "logits": Y_prob,
            "probs": torch.softmax(Y_prob, dim=1),
            "attention": A,
            "embedding": M
        }

class MeanPooling(nn.Module):
    def __init__(self, in_features: int, n_classes: int = 2):
        super().__init__()
        self.classifier = nn.Linear(in_features, n_classes)
        
    def forward(self, x):
        if x.dim() == 3:
            x = x.mean(dim=1)
        else:
            x = x.mean(dim=0, keepdim=True)
            
        logits = self.classifier(x)
        return {
            "logits": logits,
            "probs": torch.softmax(logits, dim=1),
            "attention": None,
            "embedding": x
        }
