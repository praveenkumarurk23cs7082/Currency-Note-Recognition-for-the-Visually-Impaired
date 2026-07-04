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

# 1. CLEAN DIR
print("Cleaning old model artifacts...")
for f in os.listdir("."):
    if f.startswith("ultimate_") and (f.endswith(".h5") or f.endswith(".keras")):
        os.remove(f)

# 2. DATA GENERATORS (Standardizing on ImageNet Preprocessing)
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=90,           # Full rotation for upside down notes
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    zoom_range=0.4,
    horizontal_flip=True,
    vertical_flip=True,          # Notes can be held upside down
    brightness_range=[0.5, 1.5], # Critical for camera variation
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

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
    shuffle=False
)

# SAVE CLASSES (Critical for app sync)
CLASSES = [k for k, v in sorted(train_generator.class_indices.items(), key=lambda item: item[1])]
with open('class_indices.json', 'w') as f:
    json.dump(train_generator.class_indices, f)
print(f"Validated Classes: {CLASSES}")

# 3. BALANCED TRAINING
labels = train_generator.classes
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(labels),
    y=labels
)
class_weight_dict = dict(enumerate(class_weights))
print(f"Class Weights: {class_weight_dict}")

# 4. ARCHITECTURE
def build_model(num_classes):
    base = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    base.trainable = False
    
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(1024, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    return models.Model(base.input, outputs)

model = build_model(len(CLASSES))

# 5. ULTIMATE TRAINING PLAN
callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=8, restore_best_weights=True, verbose=1),
    ModelCheckpoint('ultimate_currency_model.keras', save_best_only=True, monitor='val_accuracy', verbose=1),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1, min_lr=1e-7)
]

print("\n--- PHASE 1: WARMUP Classification Head ---")
model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

model.fit(train_generator, validation_data=val_generator, epochs=15, 
          class_weight=class_weight_dict, callbacks=callbacks)

print("\n--- PHASE 2: DEEP FINE-TUNING (The entire model) ---")
# Fully unfreeze for maximum precision on currency textures
for layer in model.layers:
    layer.trainable = True

# Very low LR to avoid destroying pre-trained weights
model.compile(optimizer=optimizers.Adam(learning_rate=1e-5), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

model.fit(train_generator, validation_data=val_generator, epochs=25, 
          class_weight=class_weight_dict, callbacks=callbacks)

print("\n--- PHASE 3: FINAL POLISH ---")
model.compile(optimizer=optimizers.Adam(learning_rate=1e-6), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])
model.fit(train_generator, validation_data=val_generator, epochs=5, 
          class_weight=class_weight_dict, callbacks=callbacks)

print("\n✅ ULTIMATE MODEL SAVED AS 'ultimate_currency_model.keras'")
