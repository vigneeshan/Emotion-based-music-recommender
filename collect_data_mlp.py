# collect_data_mlp.py
import cv2
import numpy as np
import os
import streamlit as st
import mediapipe as mp
import time

# Setup MediaPipe
holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()
drawing = mp.solutions.drawing_utils

# --- Feature Extractor Function (from your app) ---
def extract_features(res):
    lst = []
    
    # Face
    anchor_face = res.face_landmarks.landmark[1]
    for i in res.face_landmarks.landmark:
        lst.extend([i.x - anchor_face.x, i.y - anchor_face.y])
    
    # Left Hand
    if res.left_hand_landmarks:
        anchor_l = res.left_hand_landmarks.landmark[8]
        for i in res.left_hand_landmarks.landmark:
            lst.extend([i.x - anchor_l.x, i.y - anchor_l.y])
    else:
        lst.extend([0.0] * 42)
        
    # Right Hand
    if res.right_hand_landmarks:
        anchor_r = res.right_hand_landmarks.landmark[8]
        for i in res.right_hand_landmarks.landmark:
            lst.extend([i.x - anchor_r.x, i.y - anchor_r.y])
    else:
        lst.extend([0.0] * 42)
        
    return np.array(lst, dtype=np.float32)
# --------------------------------------------------

st.title("MLP Data Collector (Single Frame)")
st.write("Collects individual frames for MLP model training. Aim for 200-500 frames per emotion.")

# --- Constants ---
DATA_PATH = "data_mlp" # <-- Changed data path
labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# --- UI ---
selected_label = st.selectbox("1. Select Emotion to Record:", labels)
num_frames_to_record = st.number_input("2. Number of Frames to Record:", min_value=10, value=200, step=10)
# This will save files like 'Happy_1.npy', 'Happy_2.npy' etc.
start_index = st.number_input("3. Starting File Index (to avoid overwriting):", min_value=0, value=0, step=1)

# Create folder if it doesn't exist
label_folder = os.path.join(DATA_PATH, selected_label)
os.makedirs(label_folder, exist_ok=True)

if st.button("4. Start Recording", type="primary"):
    
    st.write(f"Recording {num_frames_to_record} frames for {selected_label}...")
    
    cap = cv2.VideoCapture(0) # Start webcam
    if not cap.isOpened():
        st.error("Cannot open webcam.")
        st.stop()

    frame_placeholder = st.empty()
    status_placeholder = st.empty()
    
    recorded_frames_count = 0
    file_index = start_index

    while recorded_frames_count < num_frames_to_record:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture frame.")
            break
            
        frame = cv2.flip(frame, 1)
        res = holis.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        if res.face_landmarks:
            features = extract_features(res)
            
            # Save each frame's features individually
            file_name = os.path.join(label_folder, f"{selected_label}_{file_index}.npy")
            np.save(file_name, features)
            
            recorded_frames_count += 1
            file_index += 1
            status_placeholder.write(f"Recorded Frame {recorded_frames_count} / {num_frames_to_record} ({selected_label})")
            
            # Draw landmarks (optional, but good for feedback)
            drawing.draw_landmarks(
                frame, res.face_landmarks, holistic.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing.DrawingSpec(color=(0, 0, 255), thickness=-1, circle_radius=1),
                connection_drawing_spec=drawing.DrawingSpec(thickness=1)
            )
            drawing.draw_landmarks(frame, res.left_hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
            drawing.draw_landmarks(frame, res.right_hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS)
        else:
            status_placeholder.write("No face detected. Skipping frame.")
        
        cv2.putText(frame, f"Recording: {selected_label}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        frame_placeholder.image(frame, channels="BGR")
        
        # Small delay to prevent recording too fast
        time.sleep(0.01)

    cap.release()
    if recorded_frames_count == num_frames_to_record:
        st.success(f"Successfully recorded {num_frames_to_record} frames for {selected_label}!")
    else:
        st.error(f"Recording stopped. Only {recorded_frames_count} frames were recorded.")