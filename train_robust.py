import os
import json
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DATA_DIR = './Currency-Note-Dataset/training'

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

print("Initializing Aggressive Data Augmentation for Maximum Robustness...")
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input, # CRITICAL: This matches ImageNet weights perfectly
    rotation_range=40,           # Sufficient rotation
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,             
    zoom_range=0.2,       
    horizontal_flip=True,        
    fill_mode='nearest',
    validation_split=0.2
)

train_generator = datagen.flow_from_directory(
    DATA_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', subset='training'
)
val_generator = datagen.flow_from_directory(
    DATA_DIR, target_size=IMAGE_SIZE, batch_size=BATCH_SIZE, class_mode='categorical', subset='validation'
)

# Save exactly how the model maps folder names to integers 
with open('class_indices.json', 'w') as f:
    json.dump(train_generator.class_indices, f)

print("Building highly robust MobileNetV2 transfer-learning graph...")
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
base_model.trainable = False

# Functional API to prevent Keras Sequential .h5 save corruption bugs
x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.BatchNormalization()(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.5)(x)
predictions = layers.Dense(train_generator.num_classes, activation='softmax')(x)

model = models.Model(inputs=base_model.input, outputs=predictions)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
    ModelCheckpoint('currency_model_robust.keras', save_best_only=True, monitor='val_accuracy')
]

print("Phase 1: Training Classification Head (Fast Training)...")
model.compile(optimizer=optimizers.Adam(learning_rate=1e-3), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_generator, validation_data=val_generator, epochs=10, callbacks=callbacks)

print("Phase 2: Deep Fine-Tuning (Unfreezing top layers to strictly learn currency textures)...")
base_model.trainable = True
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(optimizer=optimizers.Adam(learning_rate=1e-4), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(train_generator, validation_data=val_generator, epochs=15, callbacks=callbacks)

print("✅ SUCCESS! Incredibly robust model saved cleanly as 'currency_model_robust.keras'.")
