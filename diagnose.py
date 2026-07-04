# -*- coding: utf-8 -*-
"""
Diagnostic script - finds the best working model.
Run: python diagnose.py
"""
import tensorflow as tf
import numpy as np
import json
import os

# Load class map
with open("class_indices.json", "r") as f:
    cls_map = json.load(f)
CLASSES = [k for k, v in sorted(cls_map.items(), key=lambda item: item[1])]
print("\nClasses from class_indices.json:", CLASSES)
print("Total classes:", len(CLASSES), "\n")

# Models to check in priority order (best first)
MODELS = [
    "currency_model_v3.h5",
    "currency_model_robust.keras",
    "currency_model.keras",
    "currency_note_classifier_enhanced.h5",
    "currency_model.h5",
    "currency_note_classifier.h5",
]

valid_models = []
for m in MODELS:
    if not os.path.exists(m):
        print("NOT FOUND:  ", m)
        continue
    try:
        mdl = tf.keras.models.load_model(m, compile=False)
        out = mdl.output_shape[-1]
        size_mb = os.path.getsize(m) / (1024 * 1024)
        match = "OK" if out == len(CLASSES) else "CLASS MISMATCH (model=%d, classes=%d)" % (out, len(CLASSES))
        print("LOADED: %-50s | outputs=%d | size=%.1fMB | %s" % (m, out, size_mb, match))
        if out == len(CLASSES):
            valid_models.append(m)
    except Exception as e:
        print("ERROR loading %s: %s" % (m, str(e)[:100]))

print("\n--- VALID MODELS (output matches class_indices.json) ---")
for v in valid_models:
    print("  *", v)

if not valid_models:
    print("NO VALID MODEL FOUND! Please retrain.")
else:
    best = valid_models[0]
    print("\nEvaluating best model:", best)
    mdl = tf.keras.models.load_model(best, compile=False)
    # Using 1/255 scaling to match app.py and new train_final.py
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    preds = mdl.predict(dummy, verbose=0)[0]
    idx = int(np.argmax(preds))
    print("Dummy prediction (black image) ->", CLASSES[idx], "(%.2f%%)" % (preds[idx]*100))
    print("Sum of outputs:", round(float(preds.sum()), 4), "(should be ~1.0)")
    print("\nDone - model is ready for testing.")
