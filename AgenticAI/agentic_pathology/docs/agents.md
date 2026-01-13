# Agent Documentation

## Agent A: Stain & Color Consistency (`StainAgent`)
**Goal**: Normalize stain appearance and detect domain shifts.
**Method**: 
- Macenko Normalization (SVD on Optical Density).
- QC Metrics: Stain Vector Euclidean Distance from reference.
**Flags**: 
- `STAINS_UNUSUAL`: Low confidence in normalization or vectors deviate > threshold.

## Agent B: Morphology (`MorphAgent`)
**Goal**: Extract interpretable nuclear features.
**Method**: 
- Color Deconvolution (Fixed H&E vectors).
- Otsu Thresholding on H-channel + Morphological Ops.
- Features: Nuclei Count, Mean Area, Eccentricity, Density.
**Flags**: 
- `LOW_NUCLEI_DETECTED`: Count near zero.
- `POSSIBLE_CLUMPING`: Mean area suspiciously high.

## Agent C: Texture (`TextureAgent`)
**Goal**: Characterize tissue texture and focus.
**Method**:
- Gabor Filter Bank.
- GLCM (Contrast, Homogeneity, etc).
- Laplacian Variance for Blur detection.
**Flags**:
- `POSSIBLE_BLUR`: Laplacian variance < threshold.

## Decision Agent
**Goal**: Fuse evidence and produce final diagnosis.
**Method**:
- Aggregates Primary Model probabilities.
- Adjusts confidence based on QC Flags (Gating).
- Uncertainty Estimation (Entropy + Flag penalties).
**Output**: 
- JSON Report + Markdown Summary.
