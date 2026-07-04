import os
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.utils import class_weight

# Parameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
TRAIN_DIR = './Currency-Note-Dataset/training'
VAL_DIR = './Currency-Note-Dataset/validation'

# 1. Data Generators with Robust Augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=40,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.3,
    horizontal_flip=True,
    brightness_range=[0.6, 1.4],
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical'
)

val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False # Keep false for easier index checking if needed
)

# VERIFY CLASS INDICES MATCH
if train_generator.class_indices != val_generator.class_indices:
    print("WARNING: Class indices do not match!")
    print(f"Train: {train_generator.class_indices}")
    print(f"Val: {val_generator.class_indices}")
else:
    print("SUCCESS: Class indices match perfectly.")

# 2. Calculate Class Weights for Imbalance
print("Calculating class weights...")
labels = train_generator.classes
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class weights: {class_weight_dict}")

# Save class mapping
with open('class_indices.json', 'w') as f:
    json.dump(train_generator.class_indices, f)

# 3. Hybrid Architecture
def build_hybrid_model(num_classes):
    # Pre-trained base
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base_model.trainable = False
    
    inputs = layers.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    
    # Custom CNN block to capture spatial details
    # We add a few layers to refine the high-level features from MobileNet
    cnn_branch = layers.Conv2D(128, (3, 3), padding='same')(x)
    cnn_branch = layers.BatchNormalization()(cnn_branch)
    cnn_branch = layers.Activation('relu')(cnn_branch)
    cnn_branch = layers.GlobalAveragePooling2D()(cnn_branch)
    
    # Global average pooling path
    gap_branch = layers.GlobalAveragePooling2D()(x)
    
    # Combine (Hybrid features)
    combined = layers.Concatenate()([cnn_branch, gap_branch])
    
    # Fully connected layers
    x = layers.Dense(512, activation='relu')(combined)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(inputs, outputs)

model = build_hybrid_model(train_generator.num_classes)

# 4. Compile and Train
# Phase 1: Train Top Layers
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-3),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True),
    ModelCheckpoint('currency_model_hybrid.keras', save_best_only=True, monitor='val_accuracy'),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
]

print("Phase 1: Training Classification Head (Fast Hotfix)...")
model.fit(
    train_generator,
    steps_per_epoch=100, # Fast hotfix
    validation_data=val_generator,
    validation_steps=20,
    epochs=5,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

# Phase 2: Fine-Tuning
print("\n" + "="*50)
print("Phase 2: Fine-Tuning Base Model...")
print("="*50)

# Robust unfreezing: find the MobileNetV2 base (it might have different names)
base_found = False
for layer in model.layers:
    if isinstance(layer, tf.keras.Model) or 'mobilenetv2' in layer.name.lower():
        print(f"Unfreezing deep layers of: {layer.name}")
        layer.trainable = True
        # Keep initial layers frozen to preserve basic feature extractors (first 120 layers)
        # MobileNetV2 has ~154 layers total.
        for l in layer.layers[:-30]:
            l.trainable = False
        base_found = True
        break

if not base_found:
    print("Warning: Could not identify base model layer by name/type. Unfreezing last 5 layers of the whole model instead.")
    for layer in model.layers[-5:]:
        layer.trainable = True

model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
    metrics=['accuracy']
)

model.fit(
    train_generator,
    steps_per_epoch=100, # Fast hotfix
    validation_data=val_generator,
    validation_steps=20,
    epochs=5,
    class_weight=class_weight_dict,
    callbacks=callbacks
)

print("✅ Training complete. Model saved as 'currency_model_hybrid.keras'")
