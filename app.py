import os
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# ================= CONFIG =================
st.set_page_config(page_title="Student Attendance System", layout="wide")

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

STUDENT_FILE = "students.csv"
ATT_FILE = "attendance.csv"
IMAGE_DIR = "student_images"
MODEL_FILE = "face_model.yml"
LABEL_FILE = "label_map.csv"
FACE_SIZE = (200, 200)
RECOG_THRESHOLD = 80.0

os.makedirs(IMAGE_DIR, exist_ok=True)


# ================= FILE FUNCTIONS =================
def load_students():
    if not os.path.exists(STUDENT_FILE) or os.path.getsize(STUDENT_FILE) == 0:
        df = pd.DataFrame(columns=["Name", "RegNo", "Photo"])
        df.to_csv(STUDENT_FILE, index=False)
        return df
    return pd.read_csv(STUDENT_FILE)


def save_student(name, regno, photo_path):
    df = load_students()
    if regno in df["RegNo"].astype(str).values:
        return False

    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [{"Name": name, "RegNo": str(regno), "Photo": photo_path}]
            ),
        ],
        ignore_index=True,
    )

    df.to_csv(STUDENT_FILE, index=False)
    return True


def load_attendance():
    if not os.path.exists(ATT_FILE) or os.path.getsize(ATT_FILE) == 0:
        df = pd.DataFrame(columns=["Name", "RegNo", "Date", "Time"])
        df.to_csv(ATT_FILE, index=False)
        return df
    return pd.read_csv(ATT_FILE)


def mark_attendance(name, regno):
    df = load_attendance()
    regno = str(regno)
    if not df.empty:
        df["RegNo"] = df["RegNo"].astype(str)
    today = datetime.now().strftime("%d-%m-%Y")

    if df[(df["RegNo"] == regno) & (df["Date"] == today)].empty:
        now = datetime.now()
        df.loc[len(df)] = [name, regno, today, now.strftime("%H:%M:%S")]
        df.to_csv(ATT_FILE, index=False)
        return True
    return False


# ================= FACE FUNCTIONS =================
def _has_lbph():
    return hasattr(cv2, "face") and hasattr(cv2.face, "LBPHFaceRecognizer_create")


def get_face_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )


def preprocess_face(face):
    face = cv2.resize(face, FACE_SIZE)
    face = cv2.equalizeHist(face)
    return face


def extract_single_face(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = get_face_cascade()
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(80, 80))

    if len(faces) == 0:
        return None

    x, y, w, h = sorted(faces, key=lambda b: b[2] * b[3], reverse=True)[0]
    face = gray[y : y + h, x : x + w]
    return preprocess_face(face)


def detect_faces_for_attendance_frame(frame):
    img = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = get_face_cascade()
    faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=6, minSize=(80, 80))

    face_imgs = []
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        face = gray[y : y + h, x : x + w]
        face_imgs.append(preprocess_face(face))

    return img, face_imgs


def train_face_model():
    students = load_students()
    if students.empty or not _has_lbph():
        return False

    train_faces = []
    labels = []
    label_rows = []

    for label, row in students.reset_index(drop=True).iterrows():
        img = cv2.imread(str(row["Photo"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        base = preprocess_face(img)
        variants = [
            base,
            cv2.flip(base, 1),
            cv2.convertScaleAbs(base, alpha=1.08, beta=8),
            cv2.convertScaleAbs(base, alpha=0.92, beta=-8),
        ]

        for v in variants:
            train_faces.append(v)
            labels.append(label)

        label_rows.append(
            {"Label": label, "Name": row["Name"], "RegNo": str(row["RegNo"])}
        )

    if not train_faces:
        return False

    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(train_faces, np.array(labels))
    recognizer.write(MODEL_FILE)
    pd.DataFrame(label_rows).to_csv(LABEL_FILE, index=False)
    return True


def recognize_faces(face_images):
    if not face_images or not _has_lbph():
        return []

    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABEL_FILE):
        if not train_face_model():
            return []

    label_df = pd.read_csv(LABEL_FILE)
    if label_df.empty:
        return []

    label_map = {
        int(row["Label"]): (row["Name"], str(row["RegNo"]))
        for _, row in label_df.iterrows()
    }

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    recognized = []
    for face in face_images:
        label, confidence = recognizer.predict(face)
        if label in label_map and confidence <= RECOG_THRESHOLD:
            name, regno = label_map[label]
            recognized.append((name, regno, confidence))

    best_by_reg = {}
    for name, regno, conf in recognized:
        if regno not in best_by_reg or conf < best_by_reg[regno][2]:
            best_by_reg[regno] = (name, regno, conf)

    return list(best_by_reg.values())


def run_auto_attendance_scan(max_frames=120):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return [], "Camera not available. Check webcam permission."

    preview = st.empty()
    status = st.empty()
    matched = []

    try:
        for _ in range(max_frames):
            ret, frame = cap.read()
            if not ret:
                continue

            vis, faces = detect_faces_for_attendance_frame(frame)
            preview.image(vis, channels="BGR")
            status.info("Auto scanning face... Keep your face in front of camera.")

            matched = recognize_faces(faces)
            if matched:
                break

            time.sleep(0.05)
    finally:
        cap.release()

    preview.empty()
    status.empty()

    if not matched:
        return [], "No matching face found."

    return matched, None


# ================= ADMIN REPORTS =================
def build_daily_matrix():
    students = load_students()
    attendance = load_attendance()

    if students.empty or attendance.empty:
        return pd.DataFrame()

    dates = sorted(attendance["Date"].unique())
    rows = []

    for i, stu in students.iterrows():
        row = {"Sl No": i + 1, "Reg No": stu["RegNo"], "Name": stu["Name"]}

        present = 0
        for d in dates:
            if not attendance[
                (attendance["RegNo"].astype(str) == str(stu["RegNo"]))
                & (attendance["Date"] == d)
            ].empty:
                row[d] = "P"
                present += 1
            else:
                row[d] = ""

        row["Attendance %"] = round((present / len(dates)) * 100, 2)
        rows.append(row)

    return pd.DataFrame(rows)


def build_monthly_attendance(month, year):
    students = load_students()
    attendance = load_attendance()

    if students.empty:
        return pd.DataFrame()

    if attendance.empty:
        return pd.DataFrame(
            [
                {
                    "Sl No": i + 1,
                    "Reg No": stu["RegNo"],
                    "Name": stu["Name"],
                    "Present Days": 0,
                    "Total Days": 0,
                    "Attendance %": 0,
                }
                for i, stu in students.iterrows()
            ]
        )

    attendance["DateObj"] = pd.to_datetime(attendance["Date"], format="%d-%m-%Y", errors="coerce")
    m_att = attendance[
        (attendance["DateObj"].dt.month == month) & (attendance["DateObj"].dt.year == year)
    ]

    rows = []
    for i, stu in students.iterrows():
        total = m_att["Date"].nunique()
        present = m_att[m_att["RegNo"].astype(str) == str(stu["RegNo"])]["Date"].nunique()
        percent = round((present / total) * 100, 2) if total else 0

        rows.append(
            {
                "Sl No": i + 1,
                "Reg No": stu["RegNo"],
                "Name": stu["Name"],
                "Present Days": present,
                "Total Days": total,
                "Attendance %": percent,
            }
        )

    return pd.DataFrame(rows)


# ================= SESSION =================
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "admin" not in st.session_state:
    st.session_state.admin = False
if "daily_auto_ran" not in st.session_state:
    st.session_state.daily_auto_ran = False


# ================= HOME =================
if st.session_state.page == "Home":
    st.title("Student Attendance System")
    c1, c2, c3 = st.columns(3)

    if c1.button("Student Registration"):
        st.session_state.page = "Register"
        st.rerun()
    if c2.button("Daily Attendance"):
        st.session_state.page = "Daily"
        st.session_state.daily_auto_ran = False
        st.rerun()
    if c3.button("Admin Login"):
        st.session_state.page = "AdminLogin"
        st.rerun()


# ================= REGISTRATION =================
if st.session_state.page == "Register":
    st.subheader("Student Registration")

    name = st.text_input("Student Name")
    regno = st.text_input("Registration Number")
    photo = st.camera_input("Capture Photo")

    if st.button("Register"):
        if name and regno and photo:
            temp = "temp_reg.jpg"
            with open(temp, "wb") as f:
                f.write(photo.getbuffer())

            face = extract_single_face(temp)
            if face is None:
                st.error("Face not detected properly")
            else:
                path = f"{IMAGE_DIR}/{regno}.jpg"
                cv2.imwrite(path, face)
                if save_student(name, regno, path):
                    if train_face_model():
                        st.success("Registration successful and model trained")
                    else:
                        st.warning("Registration saved, but model training failed")
                else:
                    st.error("Student already registered")
        else:
            st.error("Please fill all fields and capture photo")

    if st.button("Back"):
        st.session_state.page = "Home"
        st.rerun()


# ================= DAILY ATTENDANCE =================
if st.session_state.page == "Daily":
    st.subheader("Daily Attendance")
    st.caption("Face match is automatic. No Take Photo click is required.")

    if not _has_lbph():
        st.error("OpenCV-contrib is required. Install: pip install opencv-contrib-python")
    else:
        if not os.path.exists(MODEL_FILE) or not os.path.exists(LABEL_FILE):
            train_face_model()

        if not st.session_state.daily_auto_ran:
            st.session_state.daily_auto_ran = True
            with st.spinner("Starting automatic face scan..."):
                students, err = run_auto_attendance_scan()

            if err:
                st.warning(err)
            else:
                for name, regno, _ in students:
                    if mark_attendance(name, regno):
                        st.success(f"Today attendance marked: {name}")
                    else:
                        st.info(f"Today attendance already marked: {name}")

    c1, c2 = st.columns(2)
    if c1.button("Scan Next Student"):
        st.session_state.daily_auto_ran = False
        st.rerun()
    if c2.button("Back"):
        st.session_state.page = "Home"
        st.session_state.daily_auto_ran = False
        st.rerun()


# ================= ADMIN LOGIN =================
if st.session_state.page == "AdminLogin" and not st.session_state.admin:
    st.subheader("Admin Login")

    u = st.text_input("Username")
    p = st.text_input("Password", type="password")

    if st.button("Login"):
        if u == ADMIN_USERNAME and p == ADMIN_PASSWORD:
            st.session_state.admin = True
            st.session_state.page = "Admin"
            st.rerun()
        else:
            st.error("Invalid credentials")


# ================= ADMIN DASHBOARD =================
if st.session_state.page == "Admin" and st.session_state.admin:
    st.subheader("Admin Dashboard")

    st.markdown("### Daily Attendance Sheet")
    daily_df = build_daily_matrix()
    st.dataframe(daily_df, width="stretch")
    st.download_button("Download Daily Sheet", daily_df.to_csv(index=False), "daily_attendance.csv")

    st.markdown("### Monthly Attendance")
    month = st.selectbox("Month", range(1, 13))
    year = st.selectbox("Year", range(2024, datetime.now().year + 1))

    monthly_df = build_monthly_attendance(month, year)
    st.dataframe(monthly_df, width="stretch")
    st.download_button(
        "Download Monthly Sheet",
        monthly_df.to_csv(index=False),
        f"monthly_{month}_{year}.csv",
    )

    if st.button("Logout"):
        st.session_state.admin = False
        st.session_state.page = "Home"
        st.rerun()
