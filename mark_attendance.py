"""
mark_attendance.py

Live webcam attendance entry point.
Uses YuNet + SFace (128-D cosine similarity) when trained embeddings and ONNX
models are available, or automatically falls back to Haar Cascade + LBPH.
Each recognized student is logged at most once per day.

Usage:
    python mark_attendance.py
"""

import cv2

from config import CONFIDENCE_THRESHOLD, SFACE_SIMILARITY_THRESHOLD
from database import init_db, mark_attendance
from face_utils import (
    sface_models_available,
    create_yunet_detector,
    create_sface_recognizer,
    detect_faces_yunet,
    extract_aligned_face,
    extract_sface_embedding,
    load_embeddings,
    match_sface_embedding,
    detect_faces,
    preprocess_face,
    load_recognizer,
    load_label_map,
)


def run_attendance():
    init_db()
    label_map = load_label_map()

    gallery_labels, gallery_embeddings = load_embeddings()
    use_sface = (
        sface_models_available()
        and gallery_labels is not None
        and gallery_embeddings is not None
        and len(gallery_labels) > 0
    )

    if use_sface:
        detector = create_yunet_detector()
        sface = create_sface_recognizer()
        engine_name = "sface"
        print("Engine: YuNet + SFace (128-D embeddings)")
    else:
        lbph = load_recognizer()
        if lbph is None:
            print("No trained model found. Run register_student.py then train_model.py first.")
            return
        engine_name = "lbph"
        print("Engine: Haar Cascade + LBPH (fallback)")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not access webcam. Check your camera connection/permissions.")
        return

    print("Attendance system running. Press 'q' to quit.\n")
    marked_this_session = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if use_sface:
            faces = detect_faces_yunet(detector, frame)
            for face_row in faces:
                x, y, w, h = [int(v) for v in face_row[:4]]
                aligned = extract_aligned_face(sface, frame, face_row=face_row)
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
                    color = (74, 163, 22)
                    status_text = f"{name} ({score * 100:.0f}%)"

                    if label_id not in marked_this_session:
                        was_new = mark_attendance(label_id, score, engine=engine_name)
                        marked_this_session.add(label_id)
                        if was_new:
                            print(f"Attendance marked: {name} (SFace similarity={score:.3f})")
                        else:
                            print(f"{name} already marked present today.")
                else:
                    color = (38, 38, 220)
                    status_text = "Unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    status_text,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2,
                )
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = detect_faces(gray)
            for box in faces:
                x, y, w, h = box
                face = preprocess_face(gray, box)
                label_id, distance = lbph.predict(face)

                if distance < CONFIDENCE_THRESHOLD and label_id in label_map:
                    name = label_map[label_id]
                    color = (74, 163, 22)
                    status_text = name

                    if label_id not in marked_this_session:
                        was_new = mark_attendance(label_id, distance, engine=engine_name)
                        marked_this_session.add(label_id)
                        if was_new:
                            print(f"Attendance marked: {name} (LBPH distance={distance:.1f})")
                        else:
                            print(f"{name} already marked present today.")
                else:
                    color = (38, 38, 220)
                    status_text = "Unknown"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(
                    frame,
                    status_text,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2,
                )

        cv2.imshow("FaceAttend - Live Attendance (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_attendance()
