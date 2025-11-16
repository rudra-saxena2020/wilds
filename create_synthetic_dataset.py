"""
Create a tiny synthetic wildfire dataset for quick testing.
Generates random images in train/val/low/medium/high structure.
"""
import os
import numpy as np
from PIL import Image

def create_synthetic_dataset(output_dir="dataset", images_per_class=10):
    """Create synthetic images for each burn severity class."""
    os.makedirs(output_dir, exist_ok=True)
    
    classes = ["low", "medium", "high"]
    splits = ["train", "val"]
    
    for split in splits:
        for cls in classes:
            class_dir = os.path.join(output_dir, split, cls)
            os.makedirs(class_dir, exist_ok=True)
            
            for i in range(images_per_class):
                # Generate synthetic image (random colors biased toward class)
                if cls == "low":
                    # Green-ish (low burn)
                    img_array = np.random.randint(50, 150, (224, 224, 3), dtype=np.uint8)
                    img_array[:, :, 1] += 50  # boost green
                elif cls == "medium":
                    # Orange-ish (medium burn)
                    img_array = np.random.randint(100, 200, (224, 224, 3), dtype=np.uint8)
                    img_array[:, :, 0] += 30  # boost red
                    img_array[:, :, 1] += 20  # boost green
                else:  # high
                    # Red-ish (high burn)
                    img_array = np.random.randint(150, 255, (224, 224, 3), dtype=np.uint8)
                    img_array[:, :, 0] += 50  # boost red
                
                img = Image.fromarray(img_array.astype('uint8'))
                img.save(os.path.join(class_dir, f"{cls}_{split}_{i:03d}.jpg"))
            
            print(f"Created {images_per_class} images in {class_dir}")
    
    print(f"\nSynthetic dataset created at: {output_dir}")
    print(f"Structure: {output_dir}/{{train,val}}/{{low,medium,high}}")

if __name__ == "__main__":
    create_synthetic_dataset("dataset", images_per_class=15)
