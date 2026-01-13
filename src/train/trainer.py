import os
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from datetime import datetime

class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, config, device, task_type="segmentation"):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.task_type = task_type # "segmentation" or "classification"
        
        # Setup logging
        run_name = f"{config.model.name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.log_dir = os.path.join(config.paths.output_dir, run_name)
        self.writer = SummaryWriter(log_dir=self.log_dir)
        
        # Loss function
        if task_type == "segmentation":
            from monai.losses import DiceCELoss
            self.criterion = DiceCELoss(to_onehot_y=True, softmax=True)
        else:
            self.criterion = nn.CrossEntropyLoss()
            
    def train_epoch(self, epoch):
        self.model.train()
        epoch_loss = 0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch} Train")
        
        for batch in pbar:
            images = batch["image"].to(self.device).float()
            labels = batch["label"].to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            
            # Adjust label format based on task
            if self.task_type == "classification":
                # Assuming label is dict or single int for class
                # This needs custom logic depending on dataset label format for classification 
                # For now assuming compatible shape
                 labels = labels.squeeze(1).long() # [B]
            
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            epoch_loss += loss.item()
            pbar.set_postfix({"loss": loss.item()})
            
        avg_loss = epoch_loss / len(self.train_loader)
        self.writer.add_scalar("Train/Loss", avg_loss, epoch)
        return avg_loss

    def validate(self, epoch):
        self.model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device).float()
                labels = batch["label"].to(self.device)
                
                outputs = self.model(images)
                
                if self.task_type == "classification":
                     labels = labels.squeeze(1).long()
                
                # MONAI DiceCELoss handles channel conversions internally usually
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()
                
        avg_loss = val_loss / len(self.val_loader)
        self.writer.add_scalar("Val/Loss", avg_loss, epoch)
        print(f"Epoch {epoch} Val Loss: {avg_loss:.4f}")
        return avg_loss

    def save_checkpoint(self, epoch, is_best=False):
        path = os.path.join(self.log_dir, f"checkpoint_epoch_{epoch}.pth")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        if is_best:
            torch.save(self.model.state_dict(), os.path.join(self.log_dir, "best_model.pth"))

    def run(self):
        best_val_loss = float("inf")
        for epoch in range(1, self.config.train.epochs + 1):
            self.train_epoch(epoch)
            if epoch % self.config.train.check_val_every_n_epoch == 0:
                val_loss = self.validate(epoch)
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    self.save_checkpoint(epoch, is_best=True)
                else:
                    self.save_checkpoint(epoch, is_best=False)
        
        self.writer.close()
        print(f"Training Complete. Best Val Loss: {best_val_loss}")
