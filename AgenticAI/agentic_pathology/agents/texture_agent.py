import numpy as np
import cv2
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from skimage.color import rgb2gray
from skimage import img_as_ubyte
from typing import Any, Dict, List

from agentic_pathology.agents.base_agent import BaseAgent, AgentOutput
from agentic_pathology.data.case import Case

class TextureAgent(BaseAgent):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.gabor_filters = self._build_gabor_filters()

    def _build_gabor_filters(self):
        filters = []
        ksize = 31
        for theta in np.arange(0, np.pi, np.pi / 4):
            for sigma in (1, 3):
                for lam in (10,): # wavelength
                    kern = cv2.getGaborKernel((ksize, ksize), sigma, theta, lam, 0.5, 0, ktype=cv2.CV_32F)
                    filters.append(kern)
        return filters

    def _compute_glcm_features(self, gray: np.ndarray) -> Dict[str, float]:
        # Quantize to fewer levels for speed if needed, but 256 is fine for small patches
        # GLCM at distance 1, angles 0, 45, 90, 135
        glcm = graycomatrix(gray, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4], levels=256, symmetric=True, normed=True)
        
        feats = {}
        for prop in ['contrast', 'dissimilarity', 'homogeneity', 'energy', 'correlation']:
            val = graycoprops(glcm, prop).mean()
            feats[f'glcm_{prop}'] = float(val)
        return feats

    def _compute_gabor_features(self, gray: np.ndarray) -> Dict[str, float]:
        feats = {}
        for i, kern in enumerate(self.gabor_filters):
            fimg = cv2.filter2D(gray, cv2.CV_8UC3, kern)
            feats[f'gabor_{i}_mean'] = float(fimg.mean())
            feats[f'gabor_{i}_var'] = float(fimg.var())
        return feats

    def _check_blur(self, gray: np.ndarray) -> float:
        return cv2.Laplacian(gray, cv2.CV_64F).var()

    def run(self, case: Case, inputs: Any) -> AgentOutput:
        img = inputs.get('image')
        if img is None:
            return AgentOutput({}, {}, ['NO_IMAGE_INPUT'], 0.0)
            
        if isinstance(img, Image.Image):
            img = np.array(img)
            
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # 1. Blur Check
        blur_var = self._check_blur(gray)
        flags = []
        confidence = 1.0
        
        # Threshold depends on image content/resolution, 100 is typical for generic images
        if blur_var < 100: 
            flags.append('POSSIBLE_BLUR')
            confidence = 0.5
            
        # 2. GLCM
        glcm_feats = self._compute_glcm_features(gray)
        
        # 3. Gabor
        gabor_feats = self._compute_gabor_features(gray)
        
        metrics = {'blur_var': float(blur_var)}
        metrics.update(glcm_feats)
        metrics.update(gabor_feats)
        
        return AgentOutput(
            features=metrics,
            artifacts={},
            flags=flags,
            confidence=confidence
        )
