import os
import numpy as np
import cv2
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# -------- SETTINGS --------
data_path = "dataset/images"
img_size = 224

labels = ['alert', 'drowsy', 'yawn', 'head_tilt']
label_map = {label: i for i, label in enumerate(labels)}

X = []
y = []

# -------- LOAD DATA --------
for label in labels:
    folder = os.path.join(data_path, label)

    for file in os.listdir(folder):
        img_path = os.path.join(folder, file)

        img = cv2.imread(img_path)
        img = cv2.resize(img, (img_size, img_size))

        X.append(img)
        y.append(label_map[label])

X = np.array(X) / 255.0
y = to_categorical(y, num_classes=4)

print("Dataset Loaded:", X.shape)

# -------- TRAIN-TEST SPLIT --------
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# -------- MODEL --------
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
predictions = Dense(4, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Freeze base model
for layer in base_model.layers:
    layer.trainable = False

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# -------- TRAIN --------
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, batch_size=32)

# -------- SAVE --------
os.makedirs("models", exist_ok=True)
model.save("models/drowsiness_model.h5")

print("Improved Model Saved!")