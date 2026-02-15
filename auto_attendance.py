import cv2
import pandas as pd
import numpy as np
import os
from datetime import datetime

STUDENT_FILE = "students.csv"
ATT_FILE = "attendance.csv"

def load_students():
    return pd.read_csv(STUDENT_FILE)

def load_attendance():
    if not os.path.exists(ATT_FILE):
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
        print(f"[MARKED] {name}")

students = load_students()

faces = []
labels = []
label_map = {}

for i, row in students.iterrows():
    img = cv2.imread(row["Photo"], 0)
    if img is not None:
        faces.append(cv2.resize(img, (200, 200)))
        labels.append(i)
        label_map[i] = (row["Name"], row["RegNo"])

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)
print("📸 Auto Attendance Running | Press Q to Exit")

marked = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces_detected = cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces_detected:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (200, 200))

        label, confidence = recognizer.predict(face)

        if confidence < 120:
            name, regno = label_map[label]
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)
            cv2.putText(frame, name, (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            key = f"{regno}_{datetime.now().strftime('%d-%m-%Y')}"
            if key not in marked:
                mark_attendance(name, regno)
                marked.add(key)
        else:
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,0,255), 2)
            cv2.putText(frame, "Unknown", (x,y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,0,255), 2)

    cv2.imshow("Auto Attendance System", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
