import os
import numpy as np
from PIL import Image, ImageDraw
import pandas as pd

def create_demo_data():
    base_dir = "data/demo_cyto"
    cases = ["case_001", "case_002"]
    
    data = []
    
    for case_id in cases:
        case_dir = os.path.join(base_dir, case_id)
        os.makedirs(case_dir, exist_ok=True)
        
        # Create 3 synthetic images per case
        for i in range(3):
            # Create a simplified H&E-like image (Pink background, Purple dots)
            img = Image.new('RGB', (512, 512), color=(240, 230, 240))
            draw = ImageDraw.Draw(img)
            
            # Draw random "nuclei"
            n_nuclei = np.random.randint(10, 50)
            for _ in range(n_nuclei):
                x = np.random.randint(0, 512)
                y = np.random.randint(0, 512)
                r = np.random.randint(5, 15)
                # Purple/Blue nuclei
                draw.ellipse([x-r, y-r, x+r, y+r], fill=(100, 50, 150))
            
            # Add some "artifacts" or texture
            if np.random.random() > 0.8:
                # Blur
                pass # Skipping complex blur logic for simple pillow demo
                
            fname = f"{case_id}_img_{i}.png"
            path = os.path.join(case_dir, fname)
            img.save(path)
            
        data.append({
            "case_id": case_id,
            "image_path": case_dir, # For cytology, path is directory
            "label": np.random.randint(0, 2),
            "split": "train" if case_id == "case_001" else "val"
        })
        
    df = pd.DataFrame(data)
    df.to_csv("data/demo_dataset.csv", index=False)
    print(f"Demo data created in {base_dir} and CSV at data/demo_dataset.csv")

if __name__ == "__main__":
    create_demo_data()
