import tensorflow as tf
import os
import json
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load classes
with open("class_indices.json", "r") as f:
    cls_map = json.load(f)
CLASSES = [k for k, v in sorted(cls_map.items(), key=lambda item: item[1])]

def get_best_model():
    candidates = ["ultimate_currency_model.keras", "currency_model_hybrid.keras", "currency_model_v3.h5"]
    for c in candidates:
        if os.path.exists(c):
            return c, 'mobilenet' if 'robust' in c or 'ultimate' in c else 'rescale'
    return None, None

model_path, prep_mode = get_best_model()

if not model_path:
    print("No model found!")
    exit()

print(f"Using model: {model_path} with {prep_mode} preprocessing")
model = tf.keras.models.load_model(model_path, compile=False)

# Check 2 images from each class
dataset_path = "Currency-Note-Dataset/training"
for cls in CLASSES:
    cls_dir = os.path.join(dataset_path, cls)
    if not os.path.exists(cls_dir): continue
    
    files = [f for f in os.listdir(cls_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:2]
    print(f"\n--- Testing Class: {cls} ---")
    for f in files:
        img_path = os.path.join(cls_dir, f)
        img = load_img(img_path, target_size=(224, 224))
        arr = img_to_array(img)
        
        if prep_mode == 'rescale':
            prep = arr / 255.0
        else:
            prep = (arr / 127.5) - 1.0
            
        inp = np.expand_dims(prep, 0)
        p = model.predict(inp, verbose=0)[0]
        idx = np.argmax(p)
        print(f"File: {f} | Predicted: {CLASSES[idx]} ({p[idx]*100:.1f}%) | {'CORRECT' if CLASSES[idx] == cls else 'WRONG'}")
