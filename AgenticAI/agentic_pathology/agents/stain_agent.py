import numpy as np
import cv2
from PIL import Image
from sklearn.decomposition import TruncatedSVD    # Explicitly using sklearn to avoid import issues
from scipy.stats import entropy
import os
from typing import Any, Tuple, Dict, List

from agentic_pathology.agents.base_agent import BaseAgent, AgentOutput
from agentic_pathology.data.case import Case

class StainAgent(BaseAgent):
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.target_means, self.target_stds = None, None
        
        # Simple Macenko Init reference (could be loaded from config)
        # These are typical H&E stain vectors for reference
        self.ref_vectors = np.array([[0.644211, 0.716558, 0.266844],  # Hematoxylin
                                     [0.092789, 0.954111, 0.283111]]) # Eosin (approx)
        self.target_max_c = None

    def _get_stain_vectors(self, I: np.ndarray, beta: float = 0.15, alpha: float = 1) -> Tuple[np.ndarray, np.ndarray]:
        """
        Macenko stain vector estimation.
        I: RGB uint8 image.
        """
        I = I.reshape((-1, 3)).astype(np.float64)
        I = (I + 1) / 255.0  # Avoid log(0)
        
        # Optical Density
        OD = -np.log(I)
        
        # Remove transparent pixels
        ODhat = OD[np.all(OD > beta, axis=1)]
        if ODhat.shape[0] < 100:
            return None, None
            
        # PCA/SVD
        U, S, Vh = np.linalg.svd(ODhat.T, full_matrices=False)
        # Plane projection
        # Valid stain vectors should preserve significant energy
        
        # Project ODhat onto the plane defined by Vh[0:2] (vectors corresponding to largest singular values)
        # Note: In Macenko, we project onto the plane spanned by the two largest eigenvectors of the covariance matrix
        # ODhat is (N, 3). ODhat.T is (3, N). U is (3, 3).
        # We want the first two eigenvectors of the covariance of ODhat.
        # U columns are eigenvectors of ODhat.T @ ODhat (Uncentered covariance mostly)
        
        # Macenko specific projection:
        # 1. Project data onto the plane
        eigvecs = U[:, :2]
        Proj = np.dot(ODhat, eigvecs)
        
        # 2. Angle of each point
        phi = np.arctan2(Proj[:, 1], Proj[:, 0])
        
        # 3. Find min/max angles
        min_phi = np.percentile(phi, alpha)
        max_phi = np.percentile(phi, 100 - alpha)
        
        v1 = np.dot(eigvecs, np.array([np.cos(min_phi), np.sin(min_phi)]))
        v2 = np.dot(eigvecs, np.array([np.cos(max_phi), np.sin(max_phi)]))
        
        # Order H&E (H usually has higher R/B absorption? H is blue/purple, E is pink)
        # H absorbs Red (idx 0) more. E absorbs Green (idx 1) more.
        # Heuristic: H vector has largest first component (Red absorption) relative to others?
        # Actually H is blue, absorbs Red. E is pink, absorbs Green.
        
        if v1[0] > v2[0]:
            HE = np.array([v1, v2])
        else:
            HE = np.array([v2, v1])
            
        # Saturations
        Y = np.reshape(OD, (-1, 3)).T
        C = np.linalg.lstsq(HE.T, Y, rcond=None)[0]
        
        max_C = np.percentile(C, 99, axis=1)
        
        return HE, max_C

    def _normalize(self, img: np.ndarray, HE: np.ndarray, max_C: np.ndarray) -> np.ndarray:
        """
        Normalize image using target HE and max concentrations.
        This fits the source image to the target parameters.
        BUT usually we want to fit source to a Canonical Target.
        For now, let's just return stain vectors and a simple re-mapped image if target is set.
        """
        # Placeholder for full normalization logic
        # Ideally we deconvolve source, normalize concentrations, reconvolve with target HE
        return img # Pass through for now, focusing on extraction

    def run(self, case: Case, inputs: Any) -> AgentOutput:
        """
        inputs: dict containing 'image' (PIL or numpy)
        """
        img = inputs.get('image')
        if img is None:
            return AgentOutput({}, {}, ['NO_IMAGE_INPUT'], 0.0)
            
        if isinstance(img, Image.Image):
            img = np.array(img)
            
        # 1. Estimate Stains
        HE, C = self._get_stain_vectors(img)
        
        flags = []
        metrics = {}
        
        if HE is None:
            flags.append('STAIN_ESTIMATION_FAILED')
            confidence = 0.0
            HE_flat = [0]*6
        else:
            confidence = 1.0
            HE_flat = HE.flatten().tolist()
            
            # Check deviation from reference
            # H deviation
            dist_h = np.linalg.norm(HE[0] - self.ref_vectors[0])
            dist_e = np.linalg.norm(HE[1] - self.ref_vectors[1])
            
            metrics['stain_dev_h'] = float(dist_h)
            metrics['stain_dev_e'] = float(dist_e)
            
            if dist_h > 0.3 or dist_e > 0.3:
                flags.append('STAINS_UNUSUAL')
                confidence *= 0.8
                
        metrics['stain_vectors'] = HE_flat
        
        # 2. Histogram QC using LAB
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        metrics['mean_l'] = float(np.mean(l))
        metrics['mean_a'] = float(np.mean(a))
        metrics['mean_b'] = float(np.mean(b))
        metrics['std_l'] = float(np.std(l))
        
        # Flag checks
        if metrics['mean_l'] > 240: # Too bright/white
            flags.append('EMPTY_OR_WHITE')
            confidence = 0.0
        elif metrics['mean_l'] < 10: # Too dark
            flags.append('TOO_DARK')
            confidence = 0.0 # Unusable?
            
        artifacts = {}
        # Could save visual of stain matrix if needed
        
        return AgentOutput(
            features=metrics,
            artifacts=artifacts,
            flags=flags,
            confidence=confidence
        )
