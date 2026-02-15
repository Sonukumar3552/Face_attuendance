import streamlit as st
import pandas as pd
import os
import cv2
import numpy as np
from datetime import datetime

# ================= CONFIG =================
st.set_page_config(page_title="Student Attendance System", layout="wide")

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

STUDENT_FILE = "students.csv"
ATT_FILE = "attendance.csv"
IMAGE_DIR = "student_images"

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

    df = pd.concat([df, pd.DataFrame([{
        "Name": name,
        "RegNo": regno,
        "Photo": photo_path
    }])], ignore_index=True)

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
    today = datetime.now().strftime("%d-%m-%Y")

    if df[(df["RegNo"] == regno) & (df["Date"] == today)].empty:
        now = datetime.now()
        df.loc[len(df)] = [name, regno, today, now.strftime("%H:%M:%S")]
        df.to_csv(ATT_FILE, index=False)
        return True
    return False

# ================= FACE FUNCTIONS =================

def extract_single_face(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        return None
    x, y, w, h = faces[0]
    face = gray[y:y+h, x:x+w]
    return cv2.resize(face, (200, 200))

def detect_faces_for_attendance(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, 1.3, 5)
    face_imgs = []

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))
        face_imgs.append(face)

    return img, face_imgs

def recognize_faces(face_images):
    students = load_students()
    if students.empty:
        return []

    train_faces, labels = [], []

    for i, row in students.iterrows():
        img = cv2.imread(row["Photo"], 0)
        if img is not None:
            train_faces.append(cv2.resize(img, (200, 200)))
            labels.append(i)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(train_faces, np.array(labels))

    recognized = []
    for face in face_images:
        label, confidence = recognizer.predict(face)
        if confidence < 120:
            recognized.append(
                (students.iloc[label]["Name"], students.iloc[label]["RegNo"])
            )
    return recognized

# ================= ADMIN REPORTS =================

def build_daily_matrix():
    students = load_students()
    attendance = load_attendance()

    if students.empty or attendance.empty:
        return pd.DataFrame()

    dates = sorted(attendance["Date"].unique())
    rows = []

    for i, stu in students.iterrows():
        row = {
            "Sl No": i + 1,
            "Reg No": stu["RegNo"],
            "Name": stu["Name"]
        }

        present = 0
        for d in dates:
            if not attendance[
                (attendance["RegNo"] == stu["RegNo"]) &
                (attendance["Date"] == d)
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

    attendance["DateObj"] = pd.to_datetime(attendance["Date"], format="%d-%m-%Y")
    m_att = attendance[
        (attendance["DateObj"].dt.month == month) &
        (attendance["DateObj"].dt.year == year)
    ]

    rows = []
    for i, stu in students.iterrows():
        total = m_att["Date"].nunique()
        present = m_att[m_att["RegNo"] == stu["RegNo"]]["Date"].nunique()
        percent = round((present / total) * 100, 2) if total else 0

        rows.append({
            "Sl No": i + 1,
            "Reg No": stu["RegNo"],
            "Name": stu["Name"],
            "Present Days": present,
            "Total Days": total,
            "Attendance %": percent
        })

    return pd.DataFrame(rows)

# ================= SESSION =================
if "page" not in st.session_state:
    st.session_state.page = "Home"
if "admin" not in st.session_state:
    st.session_state.admin = False

# ================= HOME =================
if st.session_state.page == "Home":
    st.title("🎓 Student Attendance System")
    c1, c2, c3 = st.columns(3)

    if c1.button("🎓 Student Registration"):
        st.session_state.page = "Register"
        st.rerun()
    if c2.button("📸 Daily Attendance"):
        st.session_state.page = "Daily"
        st.rerun()
    if c3.button("👑 Admin Login"):
        st.session_state.page = "AdminLogin"
        st.rerun()

# ================= REGISTRATION =================
if st.session_state.page == "Register":
    st.subheader("🎓 Student Registration")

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
                st.error("❌ Face not detected properly")
            else:
                path = f"{IMAGE_DIR}/{regno}.jpg"
                cv2.imwrite(path, face)
                if save_student(name, regno, path):
                    st.success("✅ Registration Successful")
                else:
                    st.error("❌ Student already registered")

    if st.button("⬅️ Back"):
        st.session_state.page = "Home"
        st.rerun()

# ================= DAILY ATTENDANCE =================
if st.session_state.page == "Daily":
    st.subheader("📸 Daily Attendance")

    photo = st.camera_input("Camera ON")

    if photo:
        temp = "temp_att.jpg"
        with open(temp, "wb") as f:
            f.write(photo.getbuffer())

        img, face_imgs = detect_faces_for_attendance(temp)
        st.image(img, channels="BGR")

        students = recognize_faces(face_imgs)
        if students:
            for name, regno in students:
                if mark_attendance(name, regno):
                    st.success(f"✅ Attendance Marked: {name}")
                else:
                    st.warning(f"⚠️ Today attendance already marked for {name}")
        else:
            st.error("❌ Faces detected but no match found")

    if st.button("⬅️ Back"):
        st.session_state.page = "Home"
        st.rerun()

# ================= ADMIN LOGIN =================
if st.session_state.page == "AdminLogin" and not st.session_state.admin:
    st.subheader("🔐 Admin Login")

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
    st.subheader("👑 Admin Dashboard")

    st.markdown("### 📊 Daily Attendance Sheet")
    daily_df = build_daily_matrix()
    st.dataframe(daily_df, width="stretch")
    st.download_button("⬇️ Download Daily Sheet",
                       daily_df.to_csv(index=False),
                       "daily_attendance.csv")

    st.markdown("### 📅 Monthly Attendance")
    month = st.selectbox("Month", range(1, 13))
    year = st.selectbox("Year", range(2024, datetime.now().year + 1))

    monthly_df = build_monthly_attendance(month, year)
    st.dataframe(monthly_df, width="stretch")
    st.download_button("⬇️ Download Monthly Sheet",
                       monthly_df.to_csv(index=False),
                       f"monthly_{month}_{year}.csv")

    if st.button("Logout"):
        st.session_state.admin = False
        st.session_state.page = "Home"
        st.rerun() 
