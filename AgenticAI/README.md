# Agentic Multi-View Computational Pathology System

A modular, agent-based system for feature extraction and evidence-aware decision making in computational pathology. Supports Histopathology (WSI) and Cytology.

## Features
- **Multi-View Agents**:
  - `StainAgent`: Normalization (Macenko) & QC.
  - `MorphAgent`: Nuclei segmentation & morphology stats.
  - `TextureAgent`: GLCM, Gabor filters, blur detection.
- **Primary Models**: ResNet/ViT encoders with MIL aggregation.
- **Decision Agent**: Evidence-aware fusion with uncertainty estimation.
- **Explainable Reports**: Generates JSON and Markdown reports per case.

## Setup
1. Params: `pip install -r requirements.txt`
2. Install OpenSlide binaries (OS dependent).

## Usage

### Inference
Run the agentic inference pipeline on a dataset defined in CSV or directories.
```bash
python -m agentic_pathology.infer experiment_name=demo_experiment data.modality=cytology
```

### Training
Train the primary model (WSI or Cytology).
```bash
python -m agentic_pathology.train training.epochs=10
```

## Configuration
Configs are managed via Hydra in `agentic_pathology/configs/`.
- `base_config.yaml`: Defaults.
- `thyroid_wsi_binary.yaml`: Example experiment.

## Project Structure
- `agents/`: Feature extraction agents.
- `models/`: Neural network backbones & aggregators.
- `data/`: Data loading & Tiling.
- `infer.py` / `train.py`: Main entry points.
