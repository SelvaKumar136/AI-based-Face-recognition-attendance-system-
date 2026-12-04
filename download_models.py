"""
download_models.py

Downloads the official OpenCV Zoo ONNX models used by the upgraded CV engine:
- YuNet (face_detection_yunet_2023mar.onnx)   ~230 KB
- SFace (face_recognition_sface_2021dec.onnx) ~37 MB

Usage:
    python download_models.py
"""

import os
import urllib.request

from config import MODELS_DIR, YUNET_MODEL_PATH, SFACE_MODEL_PATH, YUNET_URL, SFACE_URL


def _download_file(url, dest_path, label):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 10_000:
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"[OK] {label} already exists ({size_mb:.2f} MB): {dest_path}")
        return True

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    tmp_path = dest_path + ".part"
    print(f"[Downloading] {label} from {url} ...")

    def _progress(block_num, block_size, total_size):
        if total_size > 0:
            pct = min(100.0, block_num * block_size * 100.0 / total_size)
            print(f"\r  Progress: {pct:5.1f}%", end="", flush=True)

    try:
        urllib.request.urlretrieve(url, tmp_path, reporthook=_progress)
        print()
        if os.path.getsize(tmp_path) < 10_000:
            raise ValueError("Downloaded file is unexpectedly small.")
        os.replace(tmp_path, dest_path)
        size_mb = os.path.getsize(dest_path) / (1024 * 1024)
        print(f"[Saved] {label} ({size_mb:.2f} MB) -> {dest_path}")
        return True
    except Exception as exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"\n[Warning] Could not download {label}: {exc}")
        return False


def ensure_models():
    """Ensure both YuNet and SFace ONNX models are present locally."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    ok_yunet = _download_file(YUNET_URL, YUNET_MODEL_PATH, "YuNet Face Detector")
    ok_sface = _download_file(SFACE_URL, SFACE_MODEL_PATH, "SFace Face Recognizer")
    return ok_yunet and ok_sface


if __name__ == "__main__":
    success = ensure_models()
    if success:
        print("\nAll ONNX models ready. YuNet + SFace engine is active.")
    else:
        print("\nFallback mode: Haar Cascade + LBPH will be used until models are downloaded.")
