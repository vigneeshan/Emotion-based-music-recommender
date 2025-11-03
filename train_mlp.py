# train_mlp.py (with Accuracy, Precision, Recall, F1-score)
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Dropout, Input
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

# NEW IMPORTS for metrics
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd # For better displaying classification report
import matplotlib.pyplot as plt # For confusion matrix visualization
import seaborn as sns # For confusion matrix visualization

# --- Constants ---
DATA_PATH = "data_mlp" # <-- Changed data path
NUM_FEATURES = 1020  # 936 (face) + 42 (left hand) + 42 (right hand)
labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(labels)

# --- 1. Load Data ---
X = [] # List for feature vectors
y = [] # List for labels

print("Loading data...")

for label_idx, label in enumerate(labels):
    label_folder = os.path.join(DATA_PATH, label)
    if not os.path.isdir(label_folder):
        continue
        
    for file_name in os.listdir(label_folder):
        if file_name.endswith(".npy"):
            features = np.load(os.path.join(label_folder, file_name))
            
            # Ensure features have correct shape (1020,) for MLP
            if features.shape == (NUM_FEATURES,):
                X.append(features)
                y.append(label)
            else:
                print(f"Skipping {file_name}: incorrect shape {features.shape}")

if not X:
    print(f"No data found in '{DATA_PATH}'! Please run collect_data_mlp.py first.")
    exit()

print(f"Loaded {len(X)} individual frames.")

# --- 2. Preprocess Data ---
print("Preprocessing data...")

# Convert labels to numbers
le = LabelEncoder()
y_encoded = le.fit_transform(y)
y_categorical = to_categorical(y_encoded, num_classes=NUM_CLASSES)

# Convert X to numpy array
X_array = np.array(X)

# Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X_array, y_categorical, test_size=0.2, random_state=42, stratify=y_categorical
)

print(f"Training data shape: {X_train.shape}")
print(f"Testing data shape: {X_test.shape}")

# --- 3. Build MLP Model ---
print("Building MLP model...")

model = Sequential([
    Input(shape=(NUM_FEATURES,)), # Input shape for single frames
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(NUM_CLASSES, activation='softmax') # Output layer for 7 classes
])

model.summary()
model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# --- Callbacks for better training ---
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=5, min_lr=1e-6)

# --- 4. Train Model ---
print("Training model...")

history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping, reduce_lr]
)

# --- 5. Evaluate and Save ---
print("\nEvaluating model...")
loss, accuracy = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")

# --- Calculate and display additional metrics ---

# Get predictions for the test set
y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1) # Predicted classes
y_true = np.argmax(y_test, axis=1)       # True classes

print("\n--- Classification Report ---")
# Generate and print the classification report
report = classification_report(y_true, y_pred, target_names=labels, output_dict=True)
df_report = pd.DataFrame(report).transpose()
print(df_report)

print("\n--- Confusion Matrix ---")
# Generate and print the confusion matrix
cm = confusion_matrix(y_true, y_pred)
print(cm)

# Optional: Visualize Confusion Matrix (requires matplotlib and seaborn)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show() # This will open a plot window

# Save the model
MODEL_NAME = 'model.h5' # <-- Overwrites your existing model if you use this name
model.save(MODEL_NAME)
print(f"Model saved as {MODEL_NAME}")

# (Optional: Plot training history - for report graphs)
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.show() # This will open a plot window