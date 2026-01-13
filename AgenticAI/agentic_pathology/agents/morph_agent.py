import numpy as np
import cv2
from PIL import Image
from skimage.measure import regionprops
from skimage.morphology import disk, opening, closing
from skimage.filters import threshold_otsu
from skimage.segmentation import clear_border
from skimage.color import label2rgb
from typing import Any, Dict, List, Tuple

from agentic_pathology.agents.base_agent import BaseAgent, AgentOutput
from agentic_pathology.data.case import Case

class MorphAgent(BaseAgent):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Fixed H&E OD vectors (normalized) from Ruifrok and Johnston
        self.H_ref = np.array([0.644, 0.717, 0.267])
        self.E_ref = np.array([0.093, 0.954, 0.283])
        self.OD_matrix = np.vstack((self.H_ref, self.E_ref, np.cross(self.H_ref, self.E_ref)))
        self.ref_inv = np.linalg.inv(self.OD_matrix)

    def _deconvolve(self, img: np.ndarray) -> np.ndarray:
        """
        Separate stains using fixed vectors. Returns Hematoxylin channel.
        """
        img_float = img.astype(np.float64) / 255.0
        img_float[img_float == 0] = 1e-6
        OD = -np.log(img_float)
        
        # Project
        C = np.dot(OD.reshape((-1, 3)), self.ref_inv.T)
        H_channel = C[:, 0].reshape(img.shape[:2])
        
        return H_channel

    def _segment_nuclei(self, H_channel: np.ndarray) -> Tuple[np.ndarray, int]:
        """
        Simple classical segmentation: thresholding -> morphology.
        """
        # Normalize H channel for thresholding
        H_norm = (H_channel - H_channel.min()) / (H_channel.max() - H_channel.min() + 1e-6)
        
        try:
            thresh = threshold_otsu(H_norm)
        except ValueError: # All black/white
            return np.zeros_like(H_norm, dtype=int), 0
            
        binary = H_norm > thresh
        
        # Morphology clean up
        binary = opening(binary, disk(2))
        binary = clear_border(binary)
        
        from skimage.measure import label
        labeled = label(binary)
        
        return labeled, labeled.max()

    def run(self, case: Case, inputs: Any) -> AgentOutput:
        img = inputs.get('image')
        if img is None:
            return AgentOutput({}, {}, ['NO_IMAGE_INPUT'], 0.0)
        
        if isinstance(img, Image.Image):
            img = np.array(img)

        # 1. Deconvolution
        H_channel = self._deconvolve(img)
        
        # 2. Segmentation
        labeled, count = self._segment_nuclei(H_channel)
        
        # 3. Features
        props = regionprops(labeled)
        
        features = {}
        flags = []
        confidence = 1.0
        
        if count == 0:
            flags.append('LOW_NUCLEI_DETECTED')
            features = {'nuclei_count': 0, 'mean_area': 0, 'mean_eccentricity': 0, 'density': 0}
        else:
            areas = [p.area for p in props]
            eccs = [p.eccentricity for p in props]
            
            features['nuclei_count'] = count
            features['mean_area'] = float(np.mean(areas))
            features['std_area'] = float(np.std(areas))
            features['mean_eccentricity'] = float(np.mean(eccs))
            features['density'] = count / (img.shape[0] * img.shape[1])
            
            # QC Check
            if features['mean_area'] > 2000: # Arbitrary large value for 256x256 patch
                flags.append('POSSIBLE_CLUMPING')
                confidence = 0.7
                
        metrics = features
        
        # Artifacts
        artifacts = {}
        # Could save segmentation mask overlay if requested
        
        return AgentOutput(
            features=metrics,
            artifacts=artifacts,
            flags=flags,
            confidence=confidence
        )
