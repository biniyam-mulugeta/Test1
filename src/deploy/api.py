from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
import torch
import nibabel as nib
import numpy as np
import os
import shutil
import tempfile
from typing import List, Dict
from src.models.unet import BaselineUNet
from src.data.transforms import get_val_transforms
from monai.inferers import sliding_window_inference

app = FastAPI(title="Clinical AI Inference Service", version="0.1.0")

# Global model holder
model = None
device = "cpu"
CONFIG_PATH = "model_config.yaml" # Placeholder

class ModelMetadata(BaseModel):
    name: str = "multimodal_unet"
    version: str = "v1.0"
    status: str = "ready"

@app.on_event("startup")
async def load_model():
    global model, device
    print("Loading model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # In a real scenario, load weights from a defined path
    # model_path = os.getenv("MODEL_PATH", "outputs/best_model.pth")
    
    # Initialize implementation
    model = BaselineUNet(in_channels=4, out_channels=4).to(device)
    model.eval()
    print("Model loaded.")

@app.get("/health")
def health_check():
    return {"status": "ok", "device": str(device)}

@app.get("/metadata", response_model=ModelMetadata)
def get_metadata():
    return ModelMetadata()

@app.post("/predict/segmentation")
async def predict_segmentation(files: List[UploadFile] = File(...)):
    """
    Accepts 4 NIfTI files (t1, t1ce, t2, flair).
    Returns segmentation result (JSON abstract or file path).
    """
    if len(files) != 4:
        raise HTTPException(status_code=400, detail="Must provide exactly 4 files (t1, t1ce, t2, flair)")

    # 1. Save uploads to temp
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    try:
        for f in files:
            path = os.path.join(temp_dir, f.filename)
            with open(path, "wb") as buffer:
                shutil.copyfileobj(f.file, buffer)
            file_paths.append(path)
            
        # 2. Preprocess
        # Using MONAI LoadImage which handles list of paths -> 4D tensor
        transforms = get_val_transforms()
        data = {"image": file_paths}
        data = transforms(data) # [C, D, H, W]
        
        input_tensor = data["image"].unsqueeze(0).to(device) # [B, C, D, H, W]
        
        # 3. Inference
        with torch.no_grad():
            # Sliding window for large volumes
            output = sliding_window_inference(
                inputs=input_tensor, 
                roi_size=(96, 96, 96), 
                sw_batch_size=1, 
                predictor=model
            )
            output = torch.softmax(output, dim=1)
            pred_mask = torch.argmax(output, dim=1).cpu().numpy()[0] # [D, H, W]
            
        # 4. Save result
        result_path = os.path.join(temp_dir, "segmentation.nii.gz")
        pred_img = nib.Nifti1Image(pred_mask.astype(np.uint8), np.eye(4))
        nib.save(pred_img, result_path)
        
        # In a real API, we'd return the file bytes or a URL. 
        # For this prototype, we return a success msg and some stats.
        unique_labels = np.unique(pred_mask).tolist()
        
        return {
            "status": "success",
            "detected_classes": unique_labels,
            "volume_shape": pred_mask.shape
        }
        
    finally:
        # Cleanup (comment out if you want to inspect)
        shutil.rmtree(temp_dir)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
