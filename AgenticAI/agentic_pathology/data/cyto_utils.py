from PIL import Image
import numpy as np
import os
from typing import List, Union

class CytoUtils:
    @staticmethod
    def load_image(path: str) -> Image.Image:
        """
        Load a cytology image (e.g., FOV).
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Image not found: {path}")
        try:
            return Image.open(path).convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Failed to load image {path}: {e}")

    @staticmethod
    def preprocess_image(img: Image.Image, target_size: int = 512) -> Image.Image:
        """
        Simple preprocessing: Resize maintaining aspect ratio then pad or center crop?
        For now: simple resize to match WSI tile output roughly if needed.
        """
        return img.resize((target_size, target_size), Image.LANCZOS)
    
    @staticmethod
    def check_validity(img: Union[Image.Image, np.ndarray]) -> bool:
        """
        Basic check: is it empty, fully black/white?
        """
        arr = np.array(img)
        if arr.mean() < 5 or arr.mean() > 250:
            return False
        return True
