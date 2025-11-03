# AI-Based Emotion and Context-Aware Music Recommender System

This project is a real-time web application that detects a user's emotion from their webcam and recommends a music playlist based on both their mood and their current activity.

The application uses a custom-trained deep learning model with **99.3% accuracy** to classify emotions and a smart, context-aware routing system to select the perfect playlist.

---

## Features

* **Real-Time Emotion Detection:** Classifies 7 different emotions (Happy, Sad, Angry, Fear, Disgust, Surprise, Neutral) live from a webcam feed.
* **Context-Aware Logic:** Recommends *different* music for the *same* emotion based on the user's activity (e.g., "Happy" + "Gym" = high-energy, "Happy" + "Studying" = chill beats).
* **Time-Aware:** Automatically detects the time of day (Morning, Evening, etc.) as an additional context.
* **Full AI Pipeline:** Includes scripts to collect data, train the model, and run the final application.

---

## How It Works: System Architecture

1.  **Webcam Input:** The application starts by capturing the user's webcam feed using `streamlit-webrtc`.
2.  **Feature Extraction:** **MediaPipe** is used to detect and extract 1020 key landmarks (x, y coordinates) from the user's face and hands in real-time.
3.  **Emotion Prediction (Inference):** This 1020-point feature vector is fed into our custom-trained Keras/TensorFlow model (`model.h5`), which instantly predicts the user's emotion.
4.  **Context Gathering:** The app combines the predicted emotion with user-selected context (e.g., "Studying," "Relaxing") and the auto-detected time of day.
5.  **Recommendation:** A `choose_playlist` function uses fallback logic to find the most specific playlist URL for the user's complete situation, then opens it in a new browser tab.

---

## Model Training & Results

The core of this project is a custom-trained Multi-Layer Perceptron (MLP) model.

### Training Process
1.  **Data Collection (`collect_data_mlp.py`):** A custom Streamlit app was used to capture and save over 2,100 landmark feature vectors (`.npy` files) for all 7 emotions.
2.  **Model Training (`train_mlp.py`):** A `Sequential` Keras model was trained on 80% of this data. The model's architecture consists of:
    * Input Layer (1020 features)
    * Hidden Layer 1 (128 neurons, `relu` activation) + `Dropout(0.2)`
    * Hidden Layer 2 (64 neurons, `relu` activation) + `Dropout(0.2)`
    * Output Layer (7 neurons, `softmax` activation)
3.  **Regularization:** The model uses **Dropout** and **Early Stopping** to prevent overfitting, which resulted in excellent generalization.

### Performance Results

The model was evaluated on a 20% "test set" (data it had never seen before) and achieved outstanding results:

* **Test Accuracy: 99.3%** (417 out of 420 test samples correct)

#### Accuracy & Loss Graphs

The graphs show that the validation (orange) and training (blue) lines are closely aligned, proving the model is not overfitting and generalizes well.



#### Confusion Matrix

The confusion matrix shows near-perfect classification. The strong diagonal line shows correct predictions, with only 3 minor misclassifications out of 420 samples.

!
---

## Tech Stack

* **Python 3.11**
* **Streamlit:** For the web interface.
* **Keras (TensorFlow):** For building and training the deep learning model.
* **MediaPipe:** For real-time facial and hand landmark detection.
* **OpenCV:** For video processing.
* **scikit-learn:** For data splitting and performance metrics (Accuracy, F1-Score, etc.).
* **Pandas & Seaborn:** For reporting metrics.

---

## How to Run This Project

### 1. Installation

**Prerequisite:** You must have Python 3.11 installed.

```bash
# 1. Clone this repository
git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
cd your-repo-name

# 2. Create and activate a virtual environment
# On Windows:
python -m venv venv
.\venv\Scripts\activate

# On macOS/Linux:
python3 -m venv venv
source venv/bin/activate

# 3. Install all required libraries
pip install -r requirements.txt
