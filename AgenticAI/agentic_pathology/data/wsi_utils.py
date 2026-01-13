import os
import numpy as np
import openslide
from openslide import OpenSlide
from PIL import Image
import cv2
from typing import List, Tuple, Optional

class WSIUtils:
    @staticmethod
    def load_slide(path: str) -> OpenSlide:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Slide not found: {path}")
        return OpenSlide(path)

    @staticmethod
    def get_thumbnail(slide: OpenSlide, size: Tuple[int, int] = (512, 512)) -> Image.Image:
        return slide.get_thumbnail(size)

    @staticmethod
    def segment_tissue(slide: OpenSlide, level: int = -1, threshold: float = 0.1) -> np.ndarray:
        """
        Segment tissue using Otsu's method or simple HSV thresholding on a downsampled version.
        """
        # Get a low res version
        if level < 0:
            level = slide.level_count - 1
        
        img = slide.read_region((0, 0), level, slide.level_dimensions[level])
        img = img.convert('RGB')
        img_np = np.array(img)
        
        # HSV conversion
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        s = hsv[:, :, 1]
        
        # Otsu on saturation
        _, mask = cv2.threshold(s, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Morphology clean up
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        return mask

    @staticmethod
    def get_tile_coordinates(slide: OpenSlide, patch_size: int = 256, target_mpp: float = 0.5, 
                             overlap: float = 0.0, tissue_mask: Optional[np.ndarray] = None) -> List[Tuple[int, int, int, int]]:
        """
        Generate tile coordinates (x, y, w, h) at level 0.
        
        Args:
           slide: OpenSlide object.
           patch_size: Size of patch at target_mpp.
           target_mpp: Microns per pixel.
           tissue_mask: Low-res mask to filter background.
        """
        # Determine level for target_mpp
        # Simplified: assumes level 0 is close to target or handles rescaling downstream
        # In a real rigorous system, we calculate exact level or downsample factor
        
        # Get level 0 dimensions
        w, h = slide.dimensions
        
        coords = []
        step = int(patch_size * (1 - overlap))
        
        # If mask provided, we need to map level 0 coords to mask coords
        mask_scale = 1.0
        if tissue_mask is not None:
            mask_h, mask_w = tissue_mask.shape
            mask_scale_x = mask_w / w
            mask_scale_y = mask_h / h

        for y in range(0, h, step):
            for x in range(0, w, step):
                # Check if this patch is within tissue mask (if provided)
                if tissue_mask is not None:
                    # Map center of patch to mask
                    mx = int((x + patch_size/2) * mask_scale_x)
                    my = int((y + patch_size/2) * mask_scale_y)
                    
                    if mx >= mask_w or my >= mask_h:
                        continue
                        
                    if tissue_mask[my, mx] == 0:
                        continue
                
                # Check boundaries
                if x + patch_size > w or y + patch_size > h:
                    continue
                    
                coords.append((x, y, patch_size, patch_size))
                
        return coords

    @staticmethod
    def read_tile(slide: OpenSlide, coord: Tuple[int, int, int, int], target_size: int = 256) -> Image.Image:
        x, y, w, h = coord
        # Read at level 0
        tile = slide.read_region((x, y), 0, (w, h))
        tile = tile.convert('RGB')
        
        if w != target_size:
            tile = tile.resize((target_size, target_size), Image.LANCZOS)
            
        return tile
