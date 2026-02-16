# Face Recognition Attendance System

A Streamlit-based student attendance application that uses OpenCV face recognition (LBPH) to automate daily attendance marking through a webcam.

## Overview

This project provides a simple end-to-end flow for:
- Registering students with face capture
- Training a local LBPH face recognition model
- Automatically scanning faces from webcam for daily attendance
- Viewing and exporting daily/monthly attendance reports from an admin dashboard

The app stores all data locally in CSV files and image/model artifacts.

## Key Features

- Student registration with webcam photo capture (`st.camera_input`)
- Automatic face detection and preprocessing
- LBPH face recognizer training with basic image augmentation
- Automatic daily attendance marking (once per student per day)
- Duplicate prevention for student registration by registration number
- Admin dashboard with:
  - Daily matrix view (`P` per date)
  - Monthly attendance summary
  - CSV download buttons for daily and monthly reports

## Tech Stack

- Python 3.9+
- Streamlit
- OpenCV (`opencv-contrib-python` required for `cv2.face`)
- NumPy
- Pandas

## Project Structure

```text
face_attendance/
|-- app.py                  # Main Streamlit application
|-- students.csv            # Student master data (Name, RegNo, Photo)
|-- attendance.csv          # Attendance log (Name, RegNo, Date, Time)
|-- label_map.csv           # Mapping from model labels -> student identity
|-- face_model.yml          # Trained LBPH model
|-- student_images/         # Stored preprocessed face images per student
|-- temp_reg.jpg            # Temporary image used during registration
```

## How It Works

### 1. Student Registration

1. User opens **Student Registration**.
2. Enters student name and registration number.
3. Captures a photo from webcam.
4. App detects the largest face in image.
5. Face is preprocessed and saved to `student_images/<RegNo>.jpg`.
6. Student record is added to `students.csv` (if RegNo is unique).
7. Model retraining runs immediately after successful registration.

### 2. Face Model Training

- Model type: OpenCV LBPH (`cv2.face.LBPHFaceRecognizer_create`)
- Input: grayscale/equalized face images resized to `200x200`
- Augmentations used:
  - Original
  - Horizontal flip
  - Slight brightness/contrast increase
  - Slight brightness/contrast decrease
- Model saved to `face_model.yml`
- Label mapping saved to `label_map.csv`

### 3. Daily Attendance Flow

1. User opens **Daily Attendance**.
2. Webcam starts automatic scanning.
3. Faces are detected frame-by-frame.
4. Recognizer predicts label and confidence.
5. Prediction is accepted if confidence is <= threshold (`80.0`).
6. Best match per student is retained.
7. Attendance is marked for current date only if not already marked.

### 4. Admin Dashboard

- Requires admin login.
- Shows:
  - **Daily Attendance Sheet**: one row per student, one column per date, `P` where present.
  - **Monthly Attendance**: present days, total days, attendance percentage.
- Both reports can be downloaded as CSV.

## Data Files and Formats

### `students.csv`

Columns:
- `Name`
- `RegNo`
- `Photo`

### `attendance.csv`

Columns:
- `Name`
- `RegNo`
- `Date` (format: `DD-MM-YYYY`)
- `Time` (format: `HH:MM:SS`)

### `label_map.csv`

Columns:
- `Label` (integer model label)
- `Name`
- `RegNo`

## Prerequisites

- Webcam connected and accessible
- Python installed
- OS camera permissions granted for the app/browser

## Installation

1. Create and activate virtual environment (recommended):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install streamlit opencv-contrib-python numpy pandas
```

> Important: `opencv-contrib-python` is mandatory. Standard `opencv-python` does not include `cv2.face`.

## Run the Application

```powershell
streamlit run app.py
```

Then open the local URL shown in terminal (usually `http://localhost:8501`).

## Default Admin Credentials

- Username: `admin`
- Password: `admin123`

These are hardcoded in `app.py` and should be changed for production-like usage.

## Configuration (from `app.py`)

- `FACE_SIZE = (200, 200)`
- `RECOG_THRESHOLD = 80.0`
- `MODEL_FILE = "face_model.yml"`
- `LABEL_FILE = "label_map.csv"`
- `IMAGE_DIR = "student_images"`

## Common Issues and Fixes

1. Error: OpenCV face module missing
- Cause: Installed `opencv-python` instead of contrib build.
- Fix: `pip install --upgrade opencv-contrib-python`

2. Webcam not opening
- Cause: Camera unavailable or permission blocked.
- Fix: Close other camera apps; allow camera access in OS/browser settings.

3. Face not detected during registration
- Cause: Poor lighting, occlusion, or face too small.
- Fix: Improve lighting, keep face centered, remove heavy occlusions.

4. False negatives during attendance
- Cause: Confidence too high for current data quality.
- Fix: Re-register clearer face photos; retrain model; optionally tune threshold.

5. Student already registered
- Cause: Same RegNo already exists in `students.csv`.
- Fix: Use unique registration number.

## Security Notes

- Admin credentials are plaintext/hardcoded.
- CSV files are not encrypted.
- No role-based authorization beyond basic admin login.
- This app is best suited for local/internal demo or small lab use.

For stronger security, use hashed credentials, proper user management, and secure storage.

## Limitations

- Single-image registration per student
- Local file-based storage only (no DB)
- No liveness detection (photo spoofing risk)
- No multi-camera/device support
- Accuracy depends heavily on image quality and lighting

## Suggested Improvements

- Move credentials to environment variables and hash passwords
- Replace CSV with SQLite/PostgreSQL
- Add liveness detection and anti-spoof checks
- Add retraining controls in admin UI
- Add audit logs and attendance correction workflow
- Add unit tests for attendance/report utilities

## Quick Start Checklist

1. Install dependencies (including `opencv-contrib-python`)
2. Run `streamlit run app.py`
3. Register all students
4. Open daily attendance and scan faces
5. Login as admin to review/download reports

## License

No license file is currently included. Add a `LICENSE` file if you plan to distribute this project.
