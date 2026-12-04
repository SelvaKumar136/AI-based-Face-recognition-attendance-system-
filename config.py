"""
Central configuration for the FaceAttend Campus Attendance System.
"""

import os
import cv2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Institutional branding (customizable for any school/college)
INSTITUTE_NAME = "Campus Institute of Technology"
APP_TITLE = "FaceAttend — Campus Attendance Portal"
TEACHER_PIN = os.environ.get("FACEATTEND_TEACHER_PIN", "1234")

DATASET_DIR = os.path.join(BASE_DIR, "dataset")      # captured face images, per student
TRAINER_DIR = os.path.join(BASE_DIR, "trainer")      # trained model + embeddings + label map
EXPORTS_DIR = os.path.join(BASE_DIR, "exports")      # CSV exports from the dashboard
MODELS_DIR = os.path.join(BASE_DIR, "models")        # ONNX models for YuNet + SFace
DB_PATH = os.path.join(BASE_DIR, "attendance.db")

# Modern CV engine: YuNet (detector) + SFace (128-D recognizer)
YUNET_MODEL_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

# Trained artifacts
EMBEDDINGS_PATH = os.path.join(TRAINER_DIR, "embeddings.npz")
TRAINER_MODEL_PATH = os.path.join(TRAINER_DIR, "trainer.yml")  # LBPH fallback
LABELS_PATH = os.path.join(TRAINER_DIR, "labels.json")

# Legacy Haar Cascade fallback (bundled with opencv-python)
HAAR_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# Registration capture settings
SAMPLES_PER_STUDENT = 40
CAPTURE_INTERVAL_SEC = 0.25  # throttle capture so frames have varied angles/expressions

# Recognition thresholds
# SFace uses cosine similarity (HIGHER = better match; OpenCV baseline >= 0.363,
# 0.45 provides stricter separation including legacy grayscale crops)
SFACE_SIMILARITY_THRESHOLD = 0.45
# LBPH fallback uses distance (LOWER = better match)
CONFIDENCE_THRESHOLD = 75

# Standard crop sizes
SFACE_FACE_SIZE = (112, 112)
FACE_SIZE = (200, 200)

for d in (DATASET_DIR, TRAINER_DIR, EXPORTS_DIR, MODELS_DIR):
    os.makedirs(d, exist_ok=True)
