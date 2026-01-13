import os
import numpy as np
import nibabel as nib
from pathlib import Path
from typing import List, Tuple

def generate_synthetic_brain(
    shape: Tuple[int, int, int] = (128, 128, 128),
    num_blobs: int = 5
) -> np.ndarray:
    """Generates a synthetic brain volume with random blobs."""
    vol = np.zeros(shape, dtype=np.float32)
    # Add some background noise
    vol += np.random.normal(0, 0.1, shape)
    
    # Add a "brain" ellipsoid
    x, y, z = np.indices(shape)
    cx, cy, cz = shape[0]//2, shape[1]//2, shape[2]//2
    rx, ry, rz = shape[0]//3, shape[1]//3, shape[2]//3
    brain_mask = ((x-cx)**2/rx**2 + (y-cy)**2/ry**2 + (z-cz)**2/rz**2) <= 1
    vol[brain_mask] += 1.0
    
    return vol, brain_mask

def generate_synthetic_tumor(
    base_vol: np.ndarray,
    brain_mask: np.ndarray,
    num_lesions: int = 2
) -> Tuple[np.ndarray, np.ndarray]:
    """Adds synthetic lesions to the brain volume."""
    tumor_mask = np.zeros_like(base_vol, dtype=np.uint8)
    enhanced_vol = base_vol.copy()
    
    # Get brain indices
    brain_indices = np.argwhere(brain_mask)
    if len(brain_indices) == 0:
        return enhanced_vol, tumor_mask
        
    for _ in range(num_lesions):
        # Pick a random center inside the brain
        idx = np.random.randint(len(brain_indices))
        center = brain_indices[idx]
        
        # Create a small gaussian blob
        x, y, z = np.indices(base_vol.shape)
        sigma = np.random.uniform(3, 8)
        dist = np.sqrt(np.sum((np.stack([x,y,z], axis=-1) - center)**2, axis=-1))
        blob = np.exp(-dist**2 / (2 * sigma**2))
        
        # Add to tumor mask (thresholded)
        current_lesion_mask = blob > 0.5
        tumor_mask[current_lesion_mask] = 1 # Tumor label
        
        # Add to volume (simulating enhancement)
        enhanced_vol += blob * 2.0
        
    return enhanced_vol, tumor_mask

def generate_dataset(
    output_dir: str,
    num_samples: int = 5,
    modalities: List[str] = ["t1", "t1ce", "t2", "flair"],
    shape: Tuple[int, int, int] = (64, 64, 64) # Small for speed
):
    """Generates a full synthetic dataset directory structure."""
    root = Path(output_dir)
    root.mkdir(exist_ok=True, parents=True)
    
    for i in range(num_samples):
        sample_id = f"sub-{i:03d}"
        sample_dir = root / sample_id
        sample_dir.mkdir(exist_ok=True)
        
        # Base brain
        base_vol, brain_mask = generate_synthetic_brain(shape)
        
        # Generate Tumor (Label)
        # We define "truth" first, then modulate modalities
        t1, label = generate_synthetic_tumor(base_vol, brain_mask)
        
        # Save Label
        label_img = nib.Nifti1Image(label, np.eye(4))
        nib.save(label_img, sample_dir / f"{sample_id}_seg.nii.gz")
        
        # Generate Modalities with different characteristics
        for mod in modalities:
            # Vary intensity based on modality
            img_data = t1.copy()
            if mod == "t2":
                img_data *= 0.8 # Darker T2
            elif mod == "flair":
                 img_data *= 1.2 # Brighter Flair
            
            # Add unique noise per channel
            img_data += np.random.normal(0, 0.05, shape)
            
            nifti_img = nib.Nifti1Image(img_data.astype(np.float32), np.eye(4))
            nib.save(nifti_img, sample_dir / f"{sample_id}_{mod}.nii.gz")
            
    print(f"Generated {num_samples} samples in {output_dir}")

if __name__ == "__main__":
    generate_dataset("data/train", num_samples=3)
    generate_dataset("data/test", num_samples=1)
