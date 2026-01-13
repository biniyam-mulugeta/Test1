import hydra
from omegaconf import DictConfig, OmegaConf
import os
import torch
import numpy as np
from tqdm import tqdm
from PIL import Image

from agentic_pathology.data.case import CaseLoader, Case
from agentic_pathology.data.wsi_utils import WSIUtils
from agentic_pathology.data.cyto_utils import CytoUtils
from agentic_pathology.agents.stain_agent import StainAgent
from agentic_pathology.agents.morph_agent import MorphAgent
from agentic_pathology.agents.texture_agent import TextureAgent
from agentic_pathology.agents.decision_agent import DecisionAgent
from agentic_pathology.models.wrapper import WSIClassifier, CytologyClassifier

@hydra.main(config_path="configs", config_name="base_config", version_base="1.3")
def main(cfg: DictConfig):
    print(f"Running Inference for Experiment: {cfg.experiment_name}")
    
    # 1. Setup Output
    output_dir = os.path.join(cfg.output_dir, "inference")
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. Init Agents
    agents = {
        "stain_agent": StainAgent(cfg.agents.stain_agent),
        "morph_agent": MorphAgent(cfg.agents.morph_agent),
        "texture_agent": TextureAgent(cfg.agents.texture_agent)
    }
    decision_agent = DecisionAgent(cfg.training)
    
    # 3. Init Primary Model
    if cfg.data.modality == "wsi":
        model = WSIClassifier(backbone=cfg.primary_model.backbone, 
                              aggregator=cfg.primary_model.aggregator)
    else:
        model = CytologyClassifier(backbone=cfg.primary_model.backbone)
        
    # Load weights if path provided
    # if cfg.primary_model.get('checkpoint'):
    #     model.load(cfg.primary_model.checkpoint)
    model.eval()
    
    # 4. Load Data
    loader = CaseLoader(cfg.data.dataset_csv, cfg.data.wsi_dir, cfg.data.cytology_dir, cfg.data.modality)
    cases = loader.get_cases()
    
    # 5. Inference Loop
    for case in tqdm(cases, desc="Processing Cases"):
        case_out_dir = os.path.join(output_dir, case.case_id)
        os.makedirs(case_out_dir, exist_ok=True)
        
        inputs = {} # For agents
        primary_inputs = None # For model
        
        if case.modality == "wsi":
            # WSI Processing
            slide_path = case.image_paths[0]
            slide = WSIUtils.load_slide(slide_path)
            
            # Thumbnail for Agents
            thumb = WSIUtils.get_thumbnail(slide)
            inputs['image'] = thumb
            
            # Tiling for Primary Model
            # Simplified: Extract a few random tiles or grid
            # In real inference, we'd extract all tiles
            mask = WSIUtils.segment_tissue(slide)
            coords = WSIUtils.get_tile_coordinates(slide, patch_size=cfg.tiling.patch_size, 
                                                   target_mpp=cfg.tiling.target_mpp, 
                                                   tissue_mask=mask)
            
            # Limit tiles for demo speed if too many
            if len(coords) > 100:
                coords = coords[:100] # Take first 100
            
            tiles = []
            for c in coords:
                t = WSIUtils.read_tile(slide, c)
                tiles.append(np.array(t))
            
            if tiles:
                # To Tensor
                tiles_np = np.stack(tiles) # N, H, W, C
                tiles_np = np.transpose(tiles_np, (0, 3, 1, 2)) # N, C, H, W
                primary_inputs = torch.from_numpy(tiles_np).float() / 255.0
            
        else:
            # Cytology Processing
            # Load first image
            img_path = case.image_paths[0]
            img = CytoUtils.load_image(img_path)
            inputs['image'] = img
            
            # Prepare for model
            img_np = np.array(img).transpose((2, 0, 1)) # C, H, W
            primary_inputs = torch.from_numpy(img_np).unsqueeze(0).float() / 255.0
            
        # Run Agents
        agent_outputs = {}
        for name, agent in agents.items():
            if cfg.agents.get(name).enabled:
                agent_outputs[name] = agent.run(case, inputs)
                
        # Run Primary Model
        if primary_inputs is not None:
            preds = model.predict(primary_inputs)
        else:
            # Fallback
            preds = {"logits": torch.tensor([[0.0, 0.0]]), "probs": torch.tensor([[0.5, 0.5]])}
            
        # Run Decision Agent
        report = decision_agent.run(case, preds, agent_outputs)
        decision_agent.save_report(report, case_out_dir)

if __name__ == "__main__":
    main()
