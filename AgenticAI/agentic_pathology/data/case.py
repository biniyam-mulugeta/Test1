import os
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union
import pandas as pd
from pathlib import Path

@dataclass
class Case:
    case_id: str
    modality: str  # 'wsi' or 'cytology'
    image_paths: List[str]  # List of paths (single WSI or multiple FOVs)
    label: Optional[Union[int, str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        # Validate paths
        for p in self.image_paths:
            if not os.path.exists(p):
                # Warning: Validation might fail if paths are relative but this check expects absolute.
                # In production, use logging.warning instead of print.
                pass 

class CaseLoader:
    def __init__(self, csv_path: str, wsi_dir: str = "", cytology_dir: str = "", modality: str = "wsi"):
        """
        Loader for Cases from a CSV file.
        
        Args:
            csv_path: Path to dataset CSV.
            wsi_dir: Root directory for WSI files.
            cytology_dir: Root directory for Cytology files.
            modality: 'wsi' or 'cytology' (or 'mixed' if column specifies).
        """
        self.csv_path = csv_path
        self.wsi_dir = wsi_dir
        self.cytology_dir = cytology_dir
        self.modality = modality
        self.df = pd.read_csv(csv_path) if csv_path else pd.DataFrame()

    def get_cases(self, split: str = None, split_col: str = "split", id_col: str = "case_id", 
                 label_col: str = "label", path_col: str = "image_path") -> List[Case]:
        
        if split and split_col in self.df.columns:
            subset = self.df[self.df[split_col] == split]
        else:
            subset = self.df

        cases = []
        for _, row in subset.iterrows():
            cid = str(row[id_col])
            lbl = row[label_col] if label_col in row else None
            meta = row.to_dict()
            
            paths = []
            if self.modality == "wsi":
                # Assuming single WSI per case usually, or column has full path or filename
                fname = row[path_col]
                full_path = os.path.join(self.wsi_dir, fname)
                paths.append(full_path)
            elif self.modality == "cytology":
                # Could be a directory of images or a list in the column
                # Simplified: assumes path_col points to a folder OR a specific file
                # If folder, glob all images
                raw_path = row[path_col]
                full_path = os.path.join(self.cytology_dir, raw_path)
                if os.path.isdir(full_path):
                    valid_exts = ('.clean', '.jpg', '.jpeg', '.png', '.tiff', '.tif')
                    paths = [str(p) for p in Path(full_path).glob('*') if p.suffix.lower() in valid_exts]
                else:
                    paths.append(full_path)
            
            case = Case(
                case_id=cid,
                modality=self.modality,
                image_paths=paths,
                label=lbl,
                metadata=meta
            )
            cases.append(case)
            
        return cases
