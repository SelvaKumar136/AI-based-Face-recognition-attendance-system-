# FaceAttend — AI Face Recognition Attendance System

A real-time face recognition attendance system and **Campus Attendance Portal** built with **OpenCV YuNet + SFace**, **SQLite**, and **Streamlit**.

## How It Works (Pipeline)

```
Webcam Frame
   │
   ▼
1. Face Detection   → YuNet CNN (cv2.FaceDetectorYN)
   │                  finds face bounding box + 5 facial landmarks
   ▼
2. Face Alignment   → SFace alignCrop (112×112 aligned BGR face)
   ▼
3. Feature Matching → SFace 128-D embeddings (cv2.FaceRecognizerSF)
   │                  cosine similarity against trained student centroids
   │                  (automatic Haar Cascade + LBPH fallback if ONNX absent)
   ▼
4. Decision         → if similarity >= 0.45 → Recognized Student
   │                  else → "Unknown"
   ▼
5. Attendance Log   → SQLite with UNIQUE(label_id, date) constraint
   ▼
6. Campus Portal    → Academic Light Streamlit dashboard + CSV export
```

## Tech Stack

| Component        | Tool / Library                                      |
|------------------|-----------------------------------------------------|
| Face detection   | OpenCV **YuNet** (`face_detection_yunet_2023mar.onnx`) |
| Face recognition | OpenCV **SFace** (`face_recognition_sface_2021dec.onnx`) |
| Legacy fallback  | OpenCV Haar Cascade + LBPH                          |
| Database         | SQLite (`attendance.db`)                            |
| Dashboard        | Streamlit + Pandas (Academic Light theme)           |

## Project Structure

```
face_attendance_system/
├── config.py               # Paths, branding, thresholds, capture settings
├── download_models.py      # Downloads YuNet & SFace ONNX models into models/
├── database.py             # SQLite schema, migrations, CRUD & queries
├── face_utils.py           # YuNet + SFace engine & Haar + LBPH fallback
├── register_student.py     # CLI: timed diverse face capture per student
├── train_model.py          # Computes SFace centroids + LBPH fallback model
├── mark_attendance.py      # Live webcam attendance marking
├── ui_components.py        # Modular Academic Light UI components
├── app.py                  # Streamlit Campus Attendance Portal
├── .streamlit/config.toml  # Light theme configuration
├── tests/                  # Unit tests (unittest)
├── models/                 # Downloaded ONNX models (git-ignored)
├── dataset/                # Captured face images per student (git-ignored)
├── trainer/                # embeddings.npz, trainer.yml, labels.json (git-ignored)
└── exports/                # Optional CSV snapshots (git-ignored)
```

## Setup

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the YuNet & SFace ONNX models (~37 MB total):
   ```bash
   python download_models.py
   ```

> Note: Webcam scripts (`register_student.py`, `mark_attendance.py`) require a camera connected to your local machine.

## Usage

**1. Register a student:**
```bash
python register_student.py
```
Enter roll number and full name, then move your head slightly while it captures 40 varied samples (spaced 0.25s apart).

**2. Train the recognition model:**
```bash
python train_model.py
```
Generates `trainer/embeddings.npz` (SFace centroids), `trainer/trainer.yml` (LBPH fallback), and `trainer/labels.json`.

**3. Run live attendance:**
```bash
python mark_attendance.py
```
Recognized faces are labeled in green with their match score; unrecognized faces are boxed in red as `Unknown`. Press `q` to quit.

**4. Launch the Campus Portal (Student + Teacher Portals):**
```bash
streamlit run app.py
```
- **Student Portal:**
  - **Face Check-In:** Snap a photo in the browser (`st.camera_input` or upload) to verify Face ID and mark today's attendance.
  - **My Attendance:** Look up personal check-in history and attendance rate by Roll Number.
- **Teacher Portal** *(PIN-protected; default demo PIN `1234`, override via `FACEATTEND_TEACHER_PIN`)*:
  - **Overview / Today's Attendance / History & Reports:** KPI summary, 14-day attendance trend chart, search/date filters, and CSV exports.
  - **Enroll & Manage:** Register students directly from browser snapshots/uploads, edit/delete enrollments, and retrain the model in one click.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
