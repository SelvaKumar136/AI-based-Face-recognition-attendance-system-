"""
train_model.py

Builds face recognition artifacts from dataset/<label_id>_<roll_no>/*:
- Primary:  trainer/embeddings.npz  (unit-normalized 128-D SFace centroids)
- Fallback: trainer/trainer.yml     (LBPH model for environments without ONNX)
- Labels:   trainer/labels.json     (label_id -> student name)

Usage:
    python train_model.py
"""

import os
import cv2
import numpy as np

from config import DATASET_DIR, FACE_SIZE, TRAINER_MODEL_PATH, DB_PATH
from database import init_db, get_all_students
from face_utils import (
    sface_models_available,
    create_yunet_detector,
    create_sface_recognizer,
    extract_aligned_face,
    extract_sface_embedding,
    save_embeddings,
    create_recognizer,
    save_label_map,
)


def train_model(dataset_dir=DATASET_DIR, db_path=DB_PATH, verbose=True, detector=None, sface=None):
    """Train SFace embeddings (or LBPH fallback if ONNX models are absent) for all enrolled students."""
    init_db(db_path=db_path)
    students = get_all_students(db_path=db_path)
    if not students:
        msg = "No students registered yet. Enroll a student first."
        if verbose:
            print(msg)
        return {"ok": False, "students": 0, "images": 0, "engine": None, "message": msg}

    use_sface = sface_models_available()
    detector = (detector or create_yunet_detector(input_size=(200, 200), score_threshold=0.5)) if use_sface else None
    sface = (sface or create_sface_recognizer()) if use_sface else None

    centroids_by_label = {}
    lbph_faces = []
    lbph_labels = []
    label_to_name = {}
    total_images = 0

    for label_id, roll_no, name, _ in students:
        student_dir = os.path.join(dataset_dir, f"{label_id}_{roll_no}")
        if not os.path.isdir(student_dir):
            if verbose:
                print(f"Warning: no captured images found for {name} ({roll_no}), skipping.")
            continue

        student_embeddings = []
        image_count = 0

        for filename in sorted(os.listdir(student_dir)):
            if not filename.lower().endswith((".jpg", ".png")):
                continue
            img_path = os.path.join(student_dir, filename)
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Prepare grayscale crop for LBPH fallback
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if gray.shape != FACE_SIZE:
                gray = cv2.resize(gray, FACE_SIZE)
                gray = cv2.equalizeHist(gray)
            lbph_faces.append(gray)
            lbph_labels.append(label_id)

            # Prepare 128-D embedding for SFace primary engine
            if use_sface:
                aligned = extract_aligned_face(sface, img, detector=detector)
                if aligned is not None:
                    emb = extract_sface_embedding(sface, aligned)
                    student_embeddings.append(emb)

            image_count += 1

        if image_count > 0:
            label_to_name[label_id] = name
            total_images += image_count
            if use_sface and student_embeddings:
                centroid = np.mean(np.vstack(student_embeddings), axis=0, keepdims=True)
                norm = np.linalg.norm(centroid)
                if norm > 0:
                    centroid = centroid / norm
                centroids_by_label[label_id] = centroid.astype(np.float32)

        if verbose:
            print(f"Loaded {image_count} samples for {name} ({roll_no})")

    if total_images == 0:
        msg = "No face samples found across any student. Nothing to train."
        if verbose:
            print(msg)
        return {"ok": False, "students": 0, "images": 0, "engine": None, "message": msg}

    # Always save label map
    save_label_map(label_to_name)

    engine_used = "lbph"
    if use_sface and centroids_by_label:
        save_embeddings(centroids_by_label)
        engine_used = "sface"
    else:
        lbph = create_recognizer()
        lbph.train(lbph_faces, np.array(lbph_labels))
        lbph.write(TRAINER_MODEL_PATH)

    msg = f"Training complete ({engine_used.upper()}): {total_images} images across {len(label_to_name)} student(s)."
    if verbose:
        print(f"\n{msg}")
        if engine_used == "sface":
            print("Saved SFace embeddings + LBPH fallback + label map.")
        else:
            print(f"Model saved to {TRAINER_MODEL_PATH}")

    return {
        "ok": True,
        "students": len(label_to_name),
        "images": total_images,
        "engine": engine_used,
        "message": msg,
    }


if __name__ == "__main__":
    train_model()
