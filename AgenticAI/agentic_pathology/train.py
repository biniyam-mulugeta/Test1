import hydra
from omegaconf import DictConfig
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm

from agentic_pathology.data.case import CaseLoader, Case
from agentic_pathology.data.wsi_utils import WSIUtils
from agentic_pathology.data.cyto_utils import CytoUtils
from agentic_pathology.models.wrapper import WSIClassifier, CytologyClassifier

class AgenticDataset(Dataset):
    def __init__(self, cases, modality, cfg):
        self.cases = cases
        self.modality = modality
        self.cfg = cfg
        
    def __len__(self):
        return len(self.cases)
        
    def __getitem__(self, idx):
        case = self.cases[idx]
        label = int(case.label) if case.label is not None else 0
        
        if self.modality == "wsi":
            # On-the-fly tiling (slow) or pre-extracted? 
            # For this runnable demo, we'll do on-the-fly random crop/tile
            slide_path = case.image_paths[0]
            try:
                slide = WSIUtils.load_slide(slide_path)
                # Randomly sample N tiles
                coords = WSIUtils.get_tile_coordinates(slide, patch_size=self.cfg.tiling.patch_size, 
                                                    target_mpp=self.cfg.tiling.target_mpp,
                                                    tissue_mask=None) # Skip mask for speed/simplicity in on-fly
                if len(coords) == 0:
                     # Dummy tile
                     img = torch.zeros((3, 256, 256))
                else:
                    indices = np.random.choice(len(coords), size=min(len(coords), 10), replace=True)
                    tiles = [WSIUtils.read_tile(slide, coords[i]) for i in indices]
                    tiles_np = np.stack([np.array(t) for t in tiles])
                    img = torch.from_numpy(tiles_np).permute(0, 3, 1, 2).float() / 255.0
            except:
                # Handle missing file
                img = torch.zeros((10, 3, 256, 256))
                
        else:
            path = case.image_paths[0]
            pil = CytoUtils.load_image(path)
            pil = CytoUtils.preprocess_image(pil)
            img = torch.from_numpy(np.array(pil)).permute(2, 0, 1).float() / 255.0
            
        return img, label

@hydra.main(config_path="configs", config_name="base_config", version_base="1.3")
def main(cfg: DictConfig):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting Training on {device}")
    
    # Data
    loader = CaseLoader(cfg.data.dataset_csv, cfg.data.wsi_dir, cfg.data.cytology_dir, cfg.data.modality)
    train_cases = loader.get_cases(split='train')
    val_cases = loader.get_cases(split='val')
    
    if not train_cases:
        print("No training cases found. Exiting.")
        return

    train_ds = AgenticDataset(train_cases, cfg.data.modality, cfg)
    val_ds = AgenticDataset(val_cases, cfg.data.modality, cfg)
    
    train_loader = DataLoader(train_ds, batch_size=cfg.data.batch_size, shuffle=True, collate_fn=None) 
    # Note: custom collate needed for WSI bags of variable size if batch_size > 1
    # For now, batch_size=1 is safest for WSI bags
    
    # Model
    if cfg.data.modality == "wsi":
        model = WSIClassifier(backbone=cfg.primary_model.backbone).to(device)
    else:
        model = CytologyClassifier(backbone=cfg.primary_model.backbone).to(device)
        
    optimizer = optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    criterion = nn.CrossEntropyLoss()
    
    # Loop
    for epoch in range(cfg.training.epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            out = model.forward(x)
            loss = criterion(out['logits'], y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred = out['probs'].argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            
        print(f"Epoch {epoch+1} | Loss: {total_loss/len(train_loader):.4f} | Acc: {correct/total:.4f}")
        
    # Valid
    model.eval()
    # Verification logic...
    
    # Save
    os.makedirs(cfg.output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(cfg.output_dir, "model_final.pth"))

if __name__ == "__main__":
    main()
