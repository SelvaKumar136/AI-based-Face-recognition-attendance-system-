"""
face_utils.py

Shared computer-vision helpers supporting two engines:
1. Primary (Modern): YuNet (FaceDetectorYN) + SFace (FaceRecognizerSF, 128-D embeddings)
2. Fallback (Legacy): Haar Cascade + LBPH (if ONNX models are not downloaded)
"""

import os
import json
import cv2
import numpy as np

from config import (
    HAAR_CASCADE_PATH,
    FACE_SIZE,
    SFACE_FACE_SIZE,
    TRAINER_MODEL_PATH,
    EMBEDDINGS_PATH,
    LABELS_PATH,
    YUNET_MODEL_PATH,
    SFACE_MODEL_PATH,
    SFACE_SIMILARITY_THRESHOLD,
    CONFIDENCE_THRESHOLD,
)

_face_detector = None


def _get_haar_detector():
    """Lazy-load Haar Cascade only when the legacy fallback is invoked."""
    global _face_detector
    if _face_detector is None:
        _face_detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    return _face_detector


# ── Engine Availability ───────────────────────────────────────────────────────

def sface_models_available():
    """Return True if OpenCV DNN face APIs and both ONNX model files exist."""
    has_apis = hasattr(cv2, "FaceDetectorYN") and hasattr(cv2, "FaceRecognizerSF")
    has_files = (
        os.path.exists(YUNET_MODEL_PATH)
        and os.path.exists(SFACE_MODEL_PATH)
        and os.path.getsize(YUNET_MODEL_PATH) > 10_000
        and os.path.getsize(SFACE_MODEL_PATH) > 10_000
    )
    return has_apis and has_files


# ── YuNet + SFace Helpers ─────────────────────────────────────────────────────

def create_yunet_detector(input_size=(640, 480), score_threshold=0.70):
    if not sface_models_available():
        return None
    return cv2.FaceDetectorYN.create(
        YUNET_MODEL_PATH,
        "",
        input_size,
        score_threshold=score_threshold,
        nms_threshold=0.3,
        top_k=5000,
    )


def create_sface_recognizer():
    if not sface_models_available():
        return None
    return cv2.FaceRecognizerSF.create(SFACE_MODEL_PATH, "")


def resize_max_dim(bgr_frame, max_dim=960):
    """Downscale high-resolution mobile photos so detection stays fast and memory-safe."""
    if bgr_frame is None:
        return None
    h, w = bgr_frame.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return bgr_frame
    scale = max_dim / float(largest)
    return cv2.resize(bgr_frame, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def detect_faces_yunet(detector, bgr_frame):
    """Detect faces + 5 facial landmarks in a BGR frame. Returns Nx15 float array or empty list."""
    if detector is None or bgr_frame is None:
        return []
    h, w = bgr_frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr_frame)
    if faces is None:
        return []
    return faces


def extract_aligned_face(sface, bgr_frame, face_row=None, detector=None):
    """
    Return a 112x112 aligned BGR face crop ready for SFace feature extraction.
    Works both on live webcam frames (via face_row) and saved dataset images.
    """
    if bgr_frame is None:
        return None
    if len(bgr_frame.shape) == 2:
        bgr_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_GRAY2BGR)

    if face_row is not None:
        return sface.alignCrop(bgr_frame, face_row)

    # For saved dataset images: if already 112x112 aligned crop, use directly;
    # otherwise try detecting landmarks first (e.g. legacy 200x200 crops)
    if bgr_frame.shape[:2] == SFACE_FACE_SIZE:
        return bgr_frame

    if detector is not None:
        faces = detect_faces_yunet(detector, bgr_frame)
        if len(faces) > 0:
            return sface.alignCrop(bgr_frame, faces[0])

    return cv2.resize(bgr_frame, SFACE_FACE_SIZE)


def extract_sface_embedding(sface, aligned_bgr_face):
    """Compute a unit-L2-normalized 128-D SFace embedding."""
    feat = sface.feature(aligned_bgr_face).astype(np.float32)
    norm = np.linalg.norm(feat)
    if norm > 0:
        feat = feat / norm
    return feat


def save_embeddings(centroids_by_label, path=EMBEDDINGS_PATH):
    """Save {label_id: (1, 128) centroid} dictionary to a compressed .npz archive."""
    if not centroids_by_label:
        return
    labels = np.array(sorted(centroids_by_label.keys()), dtype=np.int32)
    embeddings = np.vstack([centroids_by_label[lid].reshape(1, -1) for lid in labels]).astype(np.float32)
    np.savez(path, labels=labels, embeddings=embeddings)


def load_embeddings(path=EMBEDDINGS_PATH):
    """Load saved (labels, embeddings) arrays or return (None, None)."""
    if not os.path.exists(path):
        return None, None
    data = np.load(path)
    return data["labels"], data["embeddings"]


def match_sface_embedding(sface, query_feat, gallery_labels, gallery_embeddings, threshold=SFACE_SIMILARITY_THRESHOLD):
    """
    Compare query_feat against gallery centroids using cosine similarity.
    Returns (best_label_id, best_score) if best_score >= threshold else (None, best_score).
    """
    if gallery_labels is None or gallery_embeddings is None or len(gallery_labels) == 0:
        return None, 0.0

    best_score = -1.0
    best_label = None
    for idx, label_id in enumerate(gallery_labels):
        score = float(sface.match(query_feat, gallery_embeddings[idx:idx + 1], cv2.FaceRecognizerSF_FR_COSINE))
        if score > best_score:
            best_score = score
            best_label = int(label_id)

    if best_score >= threshold:
        return best_label, best_score
    return None, best_score


# ── Legacy Haar Cascade + LBPH Fallback ───────────────────────────────────────

def detect_faces(gray_frame):
    """Return a list of (x, y, w, h) bounding boxes for faces found in a grayscale frame."""
    return _get_haar_detector().detectMultiScale(
        gray_frame,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(80, 80),
    )


def preprocess_face(gray_frame, box):
    x, y, w, h = box
    face = gray_frame[y:y + h, x:x + w]
    face = cv2.resize(face, FACE_SIZE)
    face = cv2.equalizeHist(face)
    return face


def create_recognizer():
    return cv2.face.LBPHFaceRecognizer_create()


def load_recognizer(model_path=TRAINER_MODEL_PATH):
    if not os.path.exists(model_path):
        return None
    recognizer = create_recognizer()
    recognizer.read(model_path)
    return recognizer


# ── Label Map & Formatting ────────────────────────────────────────────────────

def save_label_map(label_to_name, path=LABELS_PATH):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(label_to_name, f, indent=2)


def load_label_map(path=LABELS_PATH):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return {int(k): v for k, v in json.load(f).items()}


def format_confidence(confidence, engine="sface"):
    """Format confidence score cleanly based on which recognition engine logged it."""
    if confidence is None:
        return "—"
    if engine == "sface":
        return f"{confidence * 100:.0f}% match"
    return f"Dist {confidence:.1f}"


def _annotate_frame(bgr_frame, box, label_text, color):
    annotated = bgr_frame.copy()
    x, y, w, h = [int(v) for v in box]
    cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
    cv2.putText(
        annotated,
        label_text,
        (x, max(24, y - 10)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        color,
        2,
    )
    return annotated


def recognize_face_in_frame(
    bgr_frame,
    detector=None,
    sface=None,
    gallery_labels=None,
    gallery_embeddings=None,
    lbph=None,
    label_map=None,
):
    """
    Detect and recognize the primary face in a single BGR image/frame.
    Shared by both browser snapshot check-in and tests.
    """
    if bgr_frame is None:
        return {"status": "no_face", "label_id": None, "name": None, "score": None, "engine": None, "box": None, "annotated_bgr": None}

    bgr_frame = resize_max_dim(bgr_frame, max_dim=960)

    if label_map is None:
        label_map = load_label_map()

    if gallery_labels is None or gallery_embeddings is None:
        gallery_labels, gallery_embeddings = load_embeddings()

    use_sface = (
        sface_models_available()
        and gallery_labels is not None
        and gallery_embeddings is not None
        and len(gallery_labels) > 0
    )

    if use_sface:
        detector = detector or create_yunet_detector(score_threshold=0.6)
        sface = sface or create_sface_recognizer()
        faces = detect_faces_yunet(detector, bgr_frame)
        if len(faces) == 0:
            return {"status": "no_face", "label_id": None, "name": None, "score": None, "engine": "sface", "box": None, "annotated_bgr": bgr_frame.copy()}

        # Pick largest detected face
        face_row = max(faces, key=lambda r: float(r[2]) * float(r[3]))
        box = tuple(int(v) for v in face_row[:4])
        aligned = extract_aligned_face(sface, bgr_frame, face_row=face_row)
        query_feat = extract_sface_embedding(sface, aligned)
        label_id, score = match_sface_embedding(
            sface,
            query_feat,
            gallery_labels,
            gallery_embeddings,
            threshold=SFACE_SIMILARITY_THRESHOLD,
        )

        if label_id is not None and label_id in label_map:
            name = label_map[label_id]
            annotated = _annotate_frame(bgr_frame, box, f"{name} ({score * 100:.0f}%)", (74, 163, 22))
            return {"status": "matched", "label_id": label_id, "name": name, "score": score, "engine": "sface", "box": box, "annotated_bgr": annotated}

        annotated = _annotate_frame(bgr_frame, box, "Unknown", (38, 38, 220))
        return {"status": "unknown", "label_id": None, "name": None, "score": score, "engine": "sface", "box": box, "annotated_bgr": annotated}

    # LBPH fallback
    lbph = lbph or load_recognizer()
    if lbph is None:
        return {"status": "no_model", "label_id": None, "name": None, "score": None, "engine": None, "box": None, "annotated_bgr": bgr_frame.copy()}

    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if len(faces) == 0:
        return {"status": "no_face", "label_id": None, "name": None, "score": None, "engine": "lbph", "box": None, "annotated_bgr": bgr_frame.copy()}

    box = tuple(int(v) for v in max(faces, key=lambda b: int(b[2]) * int(b[3])))
    face = preprocess_face(gray, box)
    label_id, distance = lbph.predict(face)

    if distance < CONFIDENCE_THRESHOLD and label_id in label_map:
        name = label_map[label_id]
        annotated = _annotate_frame(bgr_frame, box, name, (74, 163, 22))
        return {"status": "matched", "label_id": label_id, "name": name, "score": float(distance), "engine": "lbph", "box": box, "annotated_bgr": annotated}

    annotated = _annotate_frame(bgr_frame, box, "Unknown", (38, 38, 220))
    return {"status": "unknown", "label_id": None, "name": None, "score": float(distance), "engine": "lbph", "box": box, "annotated_bgr": annotated}


def save_face_sample_from_frame(bgr_frame, dest_dir, sample_idx, detector=None, sface=None):
    """
    Detect the primary face in a BGR image and save a cropped sample to dest_dir.
    Returns (saved: bool, message: str).
    """
    if bgr_frame is None:
        return False, "Empty image frame."

    bgr_frame = resize_max_dim(bgr_frame, max_dim=960)
    os.makedirs(dest_dir, exist_ok=True)
    out_path = os.path.join(dest_dir, f"{sample_idx}.jpg")

    if sface_models_available():
        detector = detector or create_yunet_detector(score_threshold=0.6)
        sface = sface or create_sface_recognizer()
        faces = detect_faces_yunet(detector, bgr_frame)
        if len(faces) == 0:
            return False, "No face detected in photo. Face the camera clearly with good lighting."
        face_row = max(faces, key=lambda r: float(r[2]) * float(r[3]))
        aligned = sface.alignCrop(bgr_frame, face_row)
        cv2.imwrite(out_path, aligned)
        return True, out_path

    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces(gray)
    if len(faces) == 0:
        return False, "No face detected in photo. Face the camera clearly with good lighting."
    box = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    face = preprocess_face(gray, box)
    cv2.imwrite(out_path, face)
    return True, out_path
