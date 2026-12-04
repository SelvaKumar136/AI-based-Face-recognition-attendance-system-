"""
register_student.py

Enroll a new student (or capture additional samples for an existing student).
Uses YuNet + SFace alignment when ONNX models are available, or falls back to
Haar Cascade grayscale crops. Captures are throttled by CAPTURE_INTERVAL_SEC so
slight head movement yields diverse angles rather than duplicate frames.

Usage:
    python register_student.py
"""

import os
import time
import cv2

from config import DATASET_DIR, SAMPLES_PER_STUDENT, CAPTURE_INTERVAL_SEC
from database import init_db, add_student, get_student_by_roll
from face_utils import (
    sface_models_available,
    create_yunet_detector,
    create_sface_recognizer,
    detect_faces_yunet,
    detect_faces,
    preprocess_face,
)


def _next_sample_index(student_dir):
    """Return the next numeric filename index so new captures never overwrite existing ones."""
    existing = []
    for fname in os.listdir(student_dir):
        stem, ext = os.path.splitext(fname)
        if ext.lower() in (".jpg", ".png") and stem.isdigit():
            existing.append(int(stem))
    return max(existing, default=0)


def _pose_hint(captured, target):
    ratio = captured / max(1, target)
    if ratio < 0.33:
        return "Look straight at the camera"
    if ratio < 0.66:
        return "Turn head slightly left & right"
    return "Tilt slightly up/down & smile"


def register_student():
    init_db()

    roll_no = input("Enter Roll Number: ").strip()
    if not roll_no:
        print("Roll number is required.")
        return

    existing = get_student_by_roll(roll_no)
    if existing:
        label_id, roll_no, name = existing
        print(f"\nFound existing student: {name} ({roll_no}) with label_id={label_id}")
    else:
        name = input("Enter Full Name: ").strip()
        if not name:
            print("Name is required for new registration.")
            return
        label_id = add_student(roll_no, name)
        print(f"\nRegistered new student {name} ({roll_no}) with label_id={label_id}")

    student_dir = os.path.join(DATASET_DIR, f"{label_id}_{roll_no}")
    os.makedirs(student_dir, exist_ok=True)

    use_sface = sface_models_available()
    detector = create_yunet_detector() if use_sface else None
    sface = create_sface_recognizer() if use_sface else None
    engine_label = "YuNet + SFace (color aligned)" if use_sface else "Haar Cascade (grayscale)"

    next_idx = _next_sample_index(student_dir)
    captured = 0

    print(f"Engine: {engine_label}")
    print(f"Capturing {SAMPLES_PER_STUDENT} varied samples (every {CAPTURE_INTERVAL_SEC}s).")
    print("Move your head gently for better recognition across angles. Press 'q' to stop early.\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not access webcam. Check your camera connection/permissions.")
        return

    last_capture_time = 0.0
    while captured < SAMPLES_PER_STUDENT:
        ok, frame = cap.read()
        if not ok:
            break

        now = time.monotonic()
        hint = _pose_hint(captured, SAMPLES_PER_STUDENT)

        if use_sface:
            faces = detect_faces_yunet(detector, frame)
            if len(faces) > 0:
                face_row = faces[0]
                x, y, w, h = [int(v) for v in face_row[:4]]
                if now - last_capture_time >= CAPTURE_INTERVAL_SEC:
                    aligned = sface.alignCrop(frame, face_row)
                    next_idx += 1
                    captured += 1
                    cv2.imwrite(os.path.join(student_dir, f"{next_idx}.jpg"), aligned)
                    last_capture_time = now

                cv2.rectangle(frame, (x, y), (x + w, y + h), (22, 163, 74), 2)
                cv2.putText(
                    frame,
                    f"Samples: {captured}/{SAMPLES_PER_STUDENT}",
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (22, 163, 74),
                    2,
                )
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray)
            if len(faces) > 0:
                box = faces[0]
                x, y, w, h = box
                if now - last_capture_time >= CAPTURE_INTERVAL_SEC:
                    face = preprocess_face(gray, box)
                    next_idx += 1
                    captured += 1
                    cv2.imwrite(os.path.join(student_dir, f"{next_idx}.jpg"), face)
                    last_capture_time = now

                cv2.rectangle(frame, (x, y), (x + w, y + h), (22, 163, 74), 2)
                cv2.putText(
                    frame,
                    f"Samples: {captured}/{SAMPLES_PER_STUDENT}",
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (22, 163, 74),
                    2,
                )

        cv2.putText(frame, hint, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("Registering Face - press q to stop", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nDone. Captured {captured} new samples for {name} (saved in {student_dir}).")
    print("Next step: run `python train_model.py` to update the recognition model.")


if __name__ == "__main__":
    register_student()
