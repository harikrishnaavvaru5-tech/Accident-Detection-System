import streamlit as st
import cv2
from ultralytics import YOLO
import os
import pygame
import tempfile

# Initialize pygame alarm
pygame.mixer.init()
ALARM_FILE = "alarm.wav"
alarm_sound = pygame.mixer.Sound(ALARM_FILE)

# Load YOLOv8 model
model = YOLO(r"./best.pt")

st.title("🚨 Real-Time Accident Detection")

# Upload video file option
uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi"])

# Output folder
OUTPUT_FOLDER = os.path.join(".", "runs", "detect", "outputs")
CROPS_FOLDER = os.path.join(OUTPUT_FOLDER, "crops")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(CROPS_FOLDER, exist_ok=True)

# Start Detection
if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    cap = cv2.VideoCapture(tfile.name)

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    output_video_path = os.path.join(OUTPUT_FOLDER, "streamlit_output.avi")
    out = cv2.VideoWriter(output_video_path, fourcc, 20.0, (frame_width, frame_height))

    stframe = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO detection
        results = model(frame)[0]
        accident_detected = False

        for i, box in enumerate(results.boxes):
            conf = float(box.conf[0])
            if conf > 0.5:
                accident_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                crop_img = frame[y1:y2, x1:x2]
                crop_filename = os.path.join(CROPS_FOLDER, f"accident_{i}.jpg")
                cv2.imwrite(crop_filename, crop_img)

        annotated_frame = results.plot()

        if accident_detected and not pygame.mixer.get_busy():
            alarm_sound.play()

        out.write(annotated_frame)

        # Display frame in Streamlit
        stframe.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
    out.release()
    st.success("✅ Detection Finished. Video saved in runs/detect/outputs/")
