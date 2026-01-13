import glob
import os
from pathlib import Path
from typing import List, Dict

from torch.utils.data import Dataset
from monai.data import CacheDataset, DataLoader

class MedicalDataset:
    def __init__(self, data_dir: str, modalities: List[str] = ["t1", "t1ce", "t2", "flair"]):
        self.data_dir = Path(data_dir)
        self.modalities = modalities
        self.data_dicts = self._create_data_list()

    def _create_data_list(self) -> List[Dict]:
        """Scans data dir and creates list of dicts for MONAI."""
        subjects = [d for d in self.data_dir.iterdir() if d.is_dir()]
        data_list = []
        
        for subj in subjects:
            subj_id = subj.name
            # Gather all modality paths
            image_paths = []
            for mod in self.modalities:
                # Allowing for slight naming variations if needed
                p = list(subj.glob(f"*{mod}.nii.gz"))
                if len(p) == 1:
                    image_paths.append(str(p[0]))
                else:
                    print(f"Warning: Missing or multiple {mod} for {subj_id}")
            
            label_path = list(subj.glob(f"*seg.nii.gz"))
            
            if image_paths:
                item = {
                    "image": image_paths, # MONAI LoadImage can handle list -> stacked channels
                    "label": str(label_path[0]) if label_paths else None,
                    "subject_id": subj_id
                }
                # Fix for label path variable name typo
                if label_path:
                    item["label"] = str(label_path[0])
                else:
                    item["label"] = None # Inference mode
                    
                data_list.append(item)
                
        return data_list

def get_dataloader(
    data_dir: str,
    transforms,
    batch_size: int = 2,
    shuffle: bool = True,
    num_workers: int = 0
):
    ds_helper = MedicalDataset(data_dir)
    # CacheDataset is good for speed if memory allows
    ds = CacheDataset(
        data=ds_helper.data_dicts,
        transform=transforms,
        cache_rate=0.0, # Disable cache for prototype low memory safety
        num_workers=num_workers
    )
    
    loader = DataLoader(
        ds, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers
    )
    return loader
