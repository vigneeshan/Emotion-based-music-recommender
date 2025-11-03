# app.py
# ------------------------------------------------------------
# Emotion + Context Music Recommender
# - Uses your existing Mediapipe + Keras emotion detector
# - Adds context-aware playlist routing:
#     emotion + activity (+ time bucket, + optional weather)
# - Graceful fallbacks if some signals are missing
# ------------------------------------------------------------

import os
import av
import cv2
import numpy as np
import streamlit as st
from keras.models import load_model
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import webbrowser
import datetime
from typing import Optional, Dict

# ============== CONFIG & SETUP ==============
st.set_page_config(page_title="Emotion + Context Music Recommender", page_icon="🎵", layout="wide")

# ---- Load model ----
MODEL_PATH = "model.h5"
if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found! Make sure '{MODEL_PATH}' is in the same directory.")
    st.stop()
model = load_model(MODEL_PATH)


# ---- Labels ----
labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

# ---- Base playlists by emotion (fallbacks) ----
PLAYLISTS = {
    "Happy": "https://open.spotify.com/playlist/37i9dQZF1DXdPec7aJc1uA",
    "Sad": "https://open.spotify.com/playlist/37i9dQZF1DX7qK8ma5wgG1",
    "Angry": "https://open.spotify.com/playlist/37i9dQZF1DX9qNs32fujYe",
    "Neutral": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO",
    "Surprise": "https://open.spotify.com/playlist/37i9dQZF1DWVl5gPCRkquk",
    "Fear": "https://open.spotify.com/playlist/37i9dQZF1DX4GKffIBd_bJ",
    "Disgust": "https://open.spotify.com/playlist/37i9dQZF1DX66m4icL86St"
}

# ---- Context-aware mapping (emotion -> activity -> playlist) ----
CONTEXT_PLAYLISTS: Dict[str, Dict[str, str]] = {
    "Happy": {
        "Gym": "https://open.spotify.com/playlist/37i9dQZF1DX76Wlfdnj7AP",      # High-energy EDM
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DWZeKCadgRdKQ", # Chill beats
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DX4WYpdgoIcn6", # Calm chill
        "Night": "https://open.spotify.com/playlist/37i9dQZF1DX2GL0HNGyS6A",    # Party vibes
        "Morning": "https://open.spotify.com/playlist/37i9dQZF1DXc5e2b9Oq1E4"    # Coffee beats
    },
    "Sad": {
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DX889U0CL85jj",  # Lo-fi uplifting
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DWV7EzJMK2FUI",  # Comforting acoustic
        "Night": "https://open.spotify.com/playlist/37i9dQZF1DXa1rZf8gLd2e",      # Soft acoustic night
        "Morning": "https://open.spotify.com/playlist/37i9dQZF1DXb1IUaS6t7y7"      # Gentle wake-up
    },
    "Angry": {
        "Gym": "https://open.spotify.com/playlist/37i9dQZF1DX0hWmn8dI09Y",       # Aggressive motivation
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DXa9xHlDa5fc6",  # De-escalate to calm
        "Night": "https://open.spotify.com/playlist/37i9dQZF1DX0pH2SQMRG36"      # Release energy
    },
    "Neutral": {
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DX8Uebhn9wzrS",
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO",
        "Morning": "https://open.spotify.com/playlist/37i9dQZF1DXc5e2b9Oq1E4",
        "Night": "https://open.spotify.com/playlist/37i9dQZF1DXaxIqwkE6udY"
    },
    "Surprise": {
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DWUvQoIOFMFUT",
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DWTUnr3ABt0m2",
        "Night": "https://open.spotify.com/playlist/37i9dQZF1DXa2AitmIY23b"
    },
    "Fear": {
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DWU0ScTcjJBdj",  # Soothing
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DWZeKCadgRdKQ"
    },
    "Disgust": {
        "Relaxing": "https://open.spotify.com/playlist/37i9dQZF1DXa9xHlDa5fc6",
        "Studying": "https://open.spotify.com/playlist/37i9dQZF1DWZeKCadgRdKQ"
    }
}

# ---- Time-of-day modifiers ----
TIME_BUCKET_PLAYLISTS = {
    "Morning": "https://open.spotify.com/playlist/37i9dQZF1DXc5e2b9Oq1E4",
    "Afternoon": "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO",
    "Evening": "https://open.spotify.com/playlist/37i9dQZF1DXa2AitmIY23b",
    "Night": "https://open.spotify.com/playlist/37i9dQZF1DXa1rZf8gLd2e"
}

# ---- Weather-aware nudges ----
WEATHER_PLAYLIST_HINTS = {
    "Rain": "https://open.spotify.com/playlist/37i9dQZF1DX2pSTOxoPbx9", "Clear": "https://open.spotify.com/playlist/37i9dQZF1DX4VvfRBFCltG", "Clouds": "https://open.spotify.com/playlist/37i9dQZF1DX1s9knjP51Oa",
    "Drizzle": "https://open.spotify.com/playlist/37i9dQZF1DXdCsscAsaHk6", "Thunderstorm": "https://open.spotify.com/playlist/37i9dQZF1DX1s5N32vT37P", "Snow": "https://open.spotify.com/playlist/37i9dQZF1DX4H7qNYkodXM"
}

# ============== MEDIAPIPE SETUP ==============
holistic = mp.solutions.holistic
hands = mp.solutions.hands
holis = holistic.Holistic()
drawing = mp.solutions.drawing_utils

# ============== HELPERS ==============
def get_time_bucket(now: Optional[datetime.datetime] = None) -> str:
    if now is None:
        now = datetime.datetime.now()
    hour = now.hour
    if 5 <= hour < 12: return "Morning"
    elif 12 <= hour < 17: return "Afternoon"
    elif 17 <= hour < 22: return "Evening"
    else: return "Night"

def choose_playlist(emotion: str, activity: Optional[str], time_bucket: str, weather_hint: Optional[str] = None) -> Optional[str]:
    # 1. Try most specific: Emotion + Activity
    if activity and emotion in CONTEXT_PLAYLISTS and activity in CONTEXT_PLAYLISTS[emotion]:
        return CONTEXT_PLAYLISTS[emotion][activity]
    
    # 2. Fallback: Just Emotion
    if emotion in PLAYLISTS:
        return PLAYLISTS[emotion]
    
    # 3. Fallback: Just Time
    if time_bucket in TIME_BUCKET_PLAYLISTS:
        return TIME_BUCKET_PLAYLISTS[time_bucket]
    
    # 4. Fallback: Just Weather
    if weather_hint and weather_hint in WEATHER_PLAYLIST_HINTS:
        return WEATHER_PLAYLIST_HINTS[weather_hint]
    
    # 5. No match found
    return None

# ============== UI ==============
st.title("🎵 Emotion + Context Music Recommendation")
st.caption("Detect emotion via camera → add context → get a smart playlist.")

with st.sidebar:
    st.header("Context")
    # This list cleverly mixes activities and time-of-day overrides
    activity_options = ["Studying", "Gym", "Relaxing", "Morning", "Afternoon", "Evening", "Night", "None"]
    activity = st.selectbox("What are you doing?", activity_options, index=0)
    
    time_bucket = get_time_bucket()
    
    # Logic to handle user overriding the time
    if activity in ["Morning", "Afternoon", "Evening", "Night"]:
        time_bucket = activity # User override
        activity = None # It's not an "activity"
    elif activity == "None":
        activity = None

    st.markdown("---")
    use_weather = st.toggle("Use a manual weather hint?", value=False)
    weather_hint = None
    if use_weather:
        weather_hint = st.selectbox("Weather", ["Clear", "Clouds", "Rain", "Drizzle", "Thunderstorm", "Snow"])
    st.markdown("---")
    st.write(f"**Auto-detected time**: `{time_bucket}`")

# ============== VIDEO PROCESSOR (BUG FIX APPLIED) ==============
class EmotionDetector(VideoProcessorBase):
    def __init__(self):
        self.emotion = None

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)

        res = holis.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # All processing logic now happens INSIDE this block
        # This correctly prevents crashes when no face is detected
        if res.face_landmarks:
            lst = []
            
            # 1. Feature Extraction
            anchor_face = res.face_landmarks.landmark[1]
            for i in res.face_landmarks.landmark:
                lst.extend([i.x - anchor_face.x, i.y - anchor_face.y])
            
            if res.left_hand_landmarks:
                anchor_l = res.left_hand_landmarks.landmark[8]
                for i in res.left_hand_landmarks.landmark:
                    lst.extend([i.x - anchor_l.x, i.y - anchor_l.y])
            else:
                # Pad with zeros if hand not visible
                lst.extend([0.0] * 42)

            if res.right_hand_landmarks:
                anchor_r = res.right_hand_landmarks.landmark[8]
                for i in res.right_hand_landmarks.landmark:
                    lst.extend([i.x - anchor_r.x, i.y - anchor_r.y])
            else:
                # Pad with zeros if hand not visible
                lst.extend([0.0] * 42)

            lst = np.array(lst, dtype=np.float32).reshape(1, -1)
            
            # 2. Prediction
            try:
                pred = model.predict(lst, verbose=0)
                pred_label = labels[int(np.argmax(pred))]
                self.emotion = pred_label
                cv2.putText(img, f"Emotion: {pred_label}", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            except Exception as e:
                cv2.putText(img, "Prediction error", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            # 3. Drawing Landmarks (Now safely inside the check)
            drawing.draw_landmarks(
                img, res.face_landmarks, holistic.FACEMESH_TESSELATION,
                landmark_drawing_spec=drawing.DrawingSpec(color=(0, 0, 255), thickness=-1, circle_radius=1),
                connection_drawing_spec=drawing.DrawingSpec(thickness=1)
            )
            drawing.draw_landmarks(img, res.left_hand_landmarks, hands.HAND_CONNECTIONS)
            drawing.draw_landmarks(img, res.right_hand_landmarks, hands.HAND_CONNECTIONS)
        
        # The frame is returned every time, even if no face is detected
        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ============== CAMERA / WEBRTC ==============
ctx = webrtc_streamer(
    key="mood_context_key",
    video_processor_factory=EmotionDetector,
    media_stream_constraints={"video": True, "audio": False},
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
)

# ============== MAIN ACTIONS ==============
col1, col2 = st.columns([1, 1])
with col1:
    st.subheader("How to Use")
    st.write("• Allow camera access and look at the camera.")
    st.write("• Click **Recommend Music** to get a playlist for your mood.")
with col2:
    if st.button("Recommend Music", use_container_width=True, type="primary"):
        # This is a very robust check
        if ctx.state.playing and ctx.video_processor and hasattr(ctx.video_processor, 'emotion') and ctx.video_processor.emotion:
            emotion = ctx.video_processor.emotion
            display_activity = activity if activity else '—'
            display_weather = f" | Weather: **{weather_hint}**" if weather_hint else ""
            
            st.success(f"Detected Emotion: **{emotion}** | Activity: **{display_activity}** | Time: **{time_bucket}**{display_weather}")
            
            url = choose_playlist(emotion=emotion, activity=activity, time_bucket=time_bucket, weather_hint=weather_hint)
            
            if url:
                webbrowser.open(url, new=2)
                st.markdown(f"##### ▶️ [Open recommended playlist]({url})")
            
            # --- START OF LOGIC FIX ---
            # The original 'else' block here was redundant because choose_playlist()
            # already checks the base PLAYLISTS. If 'url' is None, it means
            # no playlist matched any rule (context, emotion, time, or weather).
            else:
                st.error(f"Could not find any matching playlist for your context (Emotion: {emotion}, Activity: {display_activity}, Time: {time_bucket}).")
            # --- END OF LOGIC FIX ---
                
        else:
            st.warning("No emotion detected. Please ensure the camera is running and your face is visible.")

# ============== FOOTER / EXPLANATIONS ==============
st.markdown("---")
with st.expander("How It Works: Key Machine Learning Concepts", expanded=False):
    st.markdown("""
    This app uses a pre-trained Keras model (`model.h5`) to recognize emotions. Here’s how the concepts you asked about fit into a project like this:

    #### 1. Empirical Risk Minimization (ERM)
    **This is the core principle behind training the model.**
    - **What it is:** ERM is the process of finding a model that minimizes the *loss* (or error) on the training data. We assume that if the model performs well on the data it has seen, it will also perform well on new, unseen data.
    - **In this app:** The `model.h5` file is the result of ERM. It was trained on a dataset of face/hand landmarks, and the training algorithm adjusted the model's internal parameters to minimize a loss function (like 'categorical cross-entropy'), thereby reducing the difference between its predictions and the true emotion labels.

    ---
    #### 2. Convolutional Neural Networks (CNNs)
    **An alternative, powerful approach for this task.**
    - **What it is:** CNNs are a class of deep neural networks designed specifically for processing grid-like data, such as images. They use layers like convolution and pooling to automatically learn spatial hierarchies of features (from simple edges to complex shapes like eyes or a mouth).
    - **How it would improve this app:** Instead of relying on MediaPipe to first extract landmark coordinates, a CNN could work *directly on the raw pixel data* of the video frames. This could potentially capture more subtle textures and features that landmarks might miss, possibly leading to a more robust emotion detector.

    ---
    #### 3. Long Short-Term Memory (LSTM) Networks
    **For understanding emotions over time.**
    - **What it is:** LSTMs are a type of Recurrent Neural Network (RNN) designed to recognize patterns in *sequences* of data. They have an internal memory, allowing them to retain information from previous steps in a sequence.
    - **How it would improve this app:** Emotion is often dynamic. A smile develops, a frown deepens. Instead of predicting emotion from a single frame, an LSTM could analyze a sequence of landmark data (from the last 10-15 frames, for example). This would allow it to understand the *temporal dynamics* of an expression, helping it differentiate between a brief, surprised gasp and a long, sustained happy expression.

    ---
    #### 4. Sigmoid Activation Function
    **A building block for neural networks.**
    - **What it is:** A sigmoid function is a mathematical function that squashes any input value into a range between 0 and 1.
    - **Its role:**
        - **Binary Classification:** It's often used as the final activation in a model that makes a "yes/no" or "A/B" decision. For example, a model to detect only "Happy" vs. "Not Happy" would use a single output neuron with a sigmoid activation.
        - **Gating in LSTMs:** Sigmoid functions are crucial components inside an LSTM cell, acting as "gates" that control how much information is remembered or forgotten at each step in the sequence.
    - **In this app:** The current multi-class model (with 7 emotions) likely uses a **Softmax** function in its final layer, which is a generalization of sigmoid for more than two classes. Softmax also outputs probabilities, but ensures they all sum to 1.
    """)

with st.expander("Advanced Tips & Customization"):
    st.markdown("""
- **Extend the mapping:** Add more activities (e.g., *Commute, Cooking, Coding, Reading, Yoga*).
- **Per-user personalization:** Log which playlists users skip/like and bias the router.
- **Weather API:** Replace the manual weather hint by calling a free weather API and mapping its output.
- **Therapeutic arcs:** Instead of one playlist, build a progression (e.g., Angry → Calm) by chaining multiple lists.
- **A/B testing:** Randomize between 2–3 candidate playlists for a given context and collect feedback to learn better routes.
""")