import tensorflow as tf
import os
import sys

def check_models():
    models = [
        "currency_model_hybrid.keras",
        "currency_model_v3.h5",
        "currency_model.h5",
        "currency_note_classifier_enhanced.h5",
        "currency_note_classifier.h5",
        "currency_detector.h5",
        "currency_detector_mobilenet.h5"
    ]
    for m in models:
        if os.path.exists(m):
            try:
                model = tf.keras.models.load_model(m, compile=False)
                input_shape = model.input_shape
                output_shape = model.output_shape
                print(f"Model: {m}")
                print(f"  Input Shape: {input_shape}")
                print(f"  Output Shape: {output_shape}")
            except Exception as e:
                print(f"Error loading {m}: {e}")
        else:
            print(f"File not found: {m}")

check_models()
