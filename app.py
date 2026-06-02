import time
from collections import deque
from pathlib import Path
import tempfile

import av
import cv2
import joblib
import mediapipe as mp
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer


# ================================
# Config
# ================================
CLASSES = [
    "BasketballDunk",
    "BenchPress",
    "BoxingSpeedBag",
    "HandstandPushups",
    "HandstandWalking",
    "JumpingJack",
    "JumpRope",
    "Lunges",
    "PullUps",
    "PushUps",
    "WallPushups",
]

NUM_CLASSES = len(CLASSES)

SEQ_LEN = 30
INPUT_SIZE = 132

# Must match your updated training model
HIDDEN_SIZE = 256
FC_SIZE = 128
DROPOUT = 0.4

CONFIDENCE_THRESHOLD = 0.35

ARTIFACTS_DIR = Path("artifacts")

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils


# ================================
# GRU model definition
# ================================
class PoseGRUModel(nn.Module):
    def __init__(
        self,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        fc_size=FC_SIZE,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
    ):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )

        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.dropout1 = nn.Dropout(dropout)

        self.fc1 = nn.Linear(hidden_size, fc_size)
        self.relu = nn.ReLU()

        self.dropout2 = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc_size, num_classes)

    def forward(self, x, lengths=None):
        if lengths is not None:
            lengths = lengths.cpu()
            packed = nn.utils.rnn.pack_padded_sequence(
                x,
                lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            _, hidden = self.gru(packed)
        else:
            _, hidden = self.gru(x)

        x = hidden[-1]
        x = self.batch_norm(x)
        x = self.dropout1(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout2(x)
        logits = self.fc2(x)

        return logits


# ================================
# Load model once
# ================================
@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = ARTIFACTS_DIR / "best_pose_gru.pt"
    label_map_path = ARTIFACTS_DIR / "label_map.pkl"

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if not label_map_path.exists():
        raise FileNotFoundError(f"Label map file not found: {label_map_path}")

    label_map = joblib.load(label_map_path)

    model = PoseGRUModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    return model, label_map, device


# ================================
# Landmark extraction
# ================================
def extract_landmarks_from_result(pose_result):
    if not pose_result.pose_landmarks:
        return None

    landmarks = []

    for lm in pose_result.pose_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])

    landmarks = np.array(landmarks, dtype=np.float32)

    if landmarks.shape[0] != INPUT_SIZE:
        return None

    return landmarks


# ================================
# Draw skeleton + bounding box
# ================================
def draw_pose_and_box(frame_bgr, pose_result):
    h, w, _ = frame_bgr.shape

    if not pose_result.pose_landmarks:
        return frame_bgr, False

    mp_drawing.draw_landmarks(
        frame_bgr,
        pose_result.pose_landmarks,
        mp_pose.POSE_CONNECTIONS,
    )

    xs = []
    ys = []

    for lm in pose_result.pose_landmarks.landmark:
        if lm.visibility > 0.4:
            xs.append(int(lm.x * w))
            ys.append(int(lm.y * h))

    if len(xs) == 0 or len(ys) == 0:
        return frame_bgr, False

    x1 = max(min(xs) - 20, 0)
    y1 = max(min(ys) - 20, 0)
    x2 = min(max(xs) + 20, w)
    y2 = min(max(ys) + 20, h)

    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 3)

    return frame_bgr, True


# ================================
# Prediction helper
# ================================
def predict_from_landmarks(landmark_buffer, model, label_map, device):
    sequence = np.array(landmark_buffer, dtype=np.float32)

    if sequence.shape != (SEQ_LEN, INPUT_SIZE):
        return "Invalid sequence", 0.0, np.zeros(NUM_CLASSES, dtype=np.float32)

    if np.all(sequence == 0):
        return "No pose detected", 0.0, np.zeros(NUM_CLASSES, dtype=np.float32)

    x = torch.tensor(sequence, dtype=torch.float32).unsqueeze(0).to(device)
    lengths = torch.tensor([SEQ_LEN], dtype=torch.long).to(device)

    model.eval()

    with torch.inference_mode():
        logits = model(x, lengths)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_idx = int(np.argmax(probs))
    pred_label = label_map[pred_idx]
    confidence = float(probs[pred_idx])

    return pred_label, confidence, probs


# ================================
# Long uploaded-video processor
# ================================
def process_long_video_with_sliding_predictions(video_path, output_path):
    model, label_map, device = load_model()

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return None

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = str(output_path)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    landmark_buffer = deque(maxlen=SEQ_LEN)
    previous_landmarks = np.zeros(INPUT_SIZE, dtype=np.float32)
    prob_history = deque(maxlen=5)

    current_label = "Waiting..."
    current_confidence = 0.0

    frame_count = 0
    predict_every_n_frames = 5

    prediction_log = []

    progress_bar = st.progress(0)
    status_text = st.empty()

    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            frame_count += 1
            timestamp_sec = frame_count / fps

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pose_result = pose.process(rgb)

            frame, person_found = draw_pose_and_box(frame, pose_result)
            landmarks = extract_landmarks_from_result(pose_result)

            if landmarks is not None:
                previous_landmarks = landmarks
                landmark_buffer.append(landmarks)
            else:
                if np.any(previous_landmarks != 0):
                    landmark_buffer.append(previous_landmarks.copy())

            if (
                len(landmark_buffer) == SEQ_LEN
                and frame_count % predict_every_n_frames == 0
            ):
                pred_label, confidence, probs = predict_from_landmarks(
                    list(landmark_buffer),
                    model,
                    label_map,
                    device,
                )

                if probs is not None and probs.shape[0] == NUM_CLASSES and np.sum(probs) > 0:
                    prob_history.append(probs)

                    avg_probs = np.mean(np.stack(prob_history, axis=0), axis=0)
                    pred_idx = int(np.argmax(avg_probs))
                    best_conf = float(avg_probs[pred_idx])

                    if best_conf < CONFIDENCE_THRESHOLD:
                        current_label = "Uncertain"
                        current_confidence = best_conf
                    else:
                        current_label = label_map[pred_idx]
                        current_confidence = best_conf

                    prediction_log.append(
                        {
                            "time_sec": round(timestamp_sec, 2),
                            "exercise": current_label,
                            "confidence": round(current_confidence, 4),
                        }
                    )

            cv2.putText(
                frame,
                f"Exercise: {current_label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Confidence: {current_confidence:.2%}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
            )

            if not person_found:
                cv2.putText(
                    frame,
                    "No person detected",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            writer.write(frame)

            if total_frames > 0:
                progress = min(frame_count / total_frames, 1.0)
                progress_bar.progress(progress)
                status_text.write(f"Processing frame {frame_count}/{total_frames}")

    cap.release()
    writer.release()

    progress_bar.progress(1.0)
    status_text.write("Processing complete.")

    return {
        "output_path": output_path,
        "prediction_log": prediction_log,
    }


# ================================
# Live camera processor
# ================================
class LiveExerciseProcessor(VideoProcessorBase):
    def __init__(self):
        self.model, self.label_map, self.device = load_model()

        self.landmark_buffer = deque(maxlen=SEQ_LEN)
        self.previous_landmarks = np.zeros(INPUT_SIZE, dtype=np.float32)
        self.prob_history = deque(maxlen=5)

        self.current_label = "Waiting..."
        self.current_confidence = 0.0

        self.frame_count = 0
        self.predict_every_n_frames = 5

        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.last_time = time.time()
        self.fps = 0.0

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        self.frame_count += 1

        now = time.time()
        elapsed = now - self.last_time
        if elapsed > 0:
            self.fps = 1.0 / elapsed
        self.last_time = now

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pose_result = self.pose.process(rgb)

        img, person_found = draw_pose_and_box(img, pose_result)
        landmarks = extract_landmarks_from_result(pose_result)

        if landmarks is not None:
            self.previous_landmarks = landmarks
            self.landmark_buffer.append(landmarks)
        else:
            if np.any(self.previous_landmarks != 0):
                self.landmark_buffer.append(self.previous_landmarks.copy())

        if (
            len(self.landmark_buffer) == SEQ_LEN
            and self.frame_count % self.predict_every_n_frames == 0
        ):
            pred_label, confidence, probs = predict_from_landmarks(
                list(self.landmark_buffer),
                self.model,
                self.label_map,
                self.device,
            )

            if probs is not None and probs.shape[0] == NUM_CLASSES and np.sum(probs) > 0:
                self.prob_history.append(probs)

                avg_probs = np.mean(np.stack(self.prob_history, axis=0), axis=0)
                pred_idx = int(np.argmax(avg_probs))
                best_conf = float(avg_probs[pred_idx])

                if best_conf < CONFIDENCE_THRESHOLD:
                    self.current_label = "Uncertain"
                    self.current_confidence = best_conf
                else:
                    self.current_label = self.label_map[pred_idx]
                    self.current_confidence = best_conf

        cv2.putText(
            img,
            f"Exercise: {self.current_label}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
        )

        cv2.putText(
            img,
            f"Confidence: {self.current_confidence:.2%}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            img,
            f"FPS: {self.fps:.1f}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 0),
            2,
        )

        if not person_found:
            cv2.putText(
                img,
                "No person detected",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2,
            )

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ================================
# Streamlit UI
# ================================
st.set_page_config(
    page_title="Exercise Classification",
    layout="wide",
)

st.title("Exercise Classification with Sliding Window Predictions")
st.write(
    "This app supports uploaded merged-video prediction and live webcam prediction. "
    "It uses MediaPipe pose landmarks and a GRU model trained on 30-frame landmark sequences."
)

st.sidebar.subheader("Classes")
for cls in CLASSES:
    st.sidebar.write(f"- {cls}")

mode = st.sidebar.radio(
    "Choose mode",
    ["Upload Merged Video", "Live Camera"],
)

if mode == "Upload Merged Video":
    st.header("Upload Merged Video with Sliding Predictions")

    uploaded_file = st.file_uploader(
        "Upload merged exercise video",
        type=["mp4", "avi", "mov"],
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.read())
            temp_video_path = tmp.name

        st.subheader("Original Uploaded Video")
        st.video(temp_video_path)

        if st.button("Process Full Video with Live Predictions"):
            output_path = "annotated_output.mp4"

            with st.spinner("Processing full video. This may take a few minutes..."):
                result = process_long_video_with_sliding_predictions(
                    temp_video_path,
                    output_path,
                )

            if result is None:
                st.error("Could not process video.")
            else:
                st.subheader("Annotated Output Video")
                st.video(result["output_path"])

                st.subheader("Prediction Timeline")

                if len(result["prediction_log"]) == 0:
                    st.warning("No predictions generated.")
                else:
                    st.dataframe(result["prediction_log"])

                with open(result["output_path"], "rb") as f:
                    st.download_button(
                        label="Download Annotated Video",
                        data=f,
                        file_name="annotated_output.mp4",
                        mime="video/mp4",
                    )

elif mode == "Live Camera":
    st.header("Live Camera Exercise Classification")
    st.write("Allow camera permission when your browser asks.")

    webrtc_streamer(
        key="live-exercise-camera",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=LiveExerciseProcessor,
        media_stream_constraints={
            "video": True,
            "audio": False,
        },
        async_processing=True,
    )