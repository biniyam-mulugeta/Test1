import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import os
import sys

# Hack to resolve src if running from root
sys.path.append(os.getcwd())

from src.data.dataset import get_dataloader
from src.data.transforms import get_train_transforms, get_val_transforms
from src.models.unet import get_model as get_seg_model
from src.models.classifier import BaselineClassifier
from src.train.trainer import Trainer

@hydra.main(version_base=None, config_path="../../configs", config_name="defaults")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    
    # Set seed
    torch.manual_seed(cfg.seed)
    
    # device
    device = torch.device(cfg.train.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data
    train_transforms = get_train_transforms()
    val_transforms = get_val_transforms()
    
    train_loader = get_dataloader(
        data_dir=os.path.join(cfg.paths.data_dir, "train"),
        transforms=train_transforms,
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers
    )
    
    val_loader = get_dataloader(
        data_dir=os.path.join(cfg.paths.data_dir, "test"),
        transforms=val_transforms,
        batch_size=1, # Val usually 1
        num_workers=cfg.data.num_workers,
        shuffle=False
    )
    
    # Model
    if cfg.model.name == "multimodal_unet":
        model = get_seg_model(cfg).to(device)
        task = "segmentation"
    else:
        # Fallback for classifier or other
        model = BaselineClassifier(
            in_channels=cfg.model.in_channels,
            num_classes=2 # To be config driven later
        ).to(device)
        task = "classification"
        
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.learning_rate)
    
    # Trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        config=cfg,
        device=device,
        task_type=task
    )
    
    trainer.run()

if __name__ == "__main__":
    main()
