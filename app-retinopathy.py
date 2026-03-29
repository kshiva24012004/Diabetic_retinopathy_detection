from flask import Flask, render_template, request, send_file, send_from_directory
import tensorflow as tf
import numpy as np
import pandas as pd
import cv2
import os
from datetime import datetime
import sqlite3

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ---------------- DATABASE INITIALIZATION ----------------
def init_db():

    conn = sqlite3.connect("patients.db")
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_name TEXT,
        age INTEGER,
        gender TEXT,
        duration INTEGER,
        image_name TEXT,
        severity TEXT,
        confidence REAL,
        date_time TEXT
    )
    """)

    conn.commit()
    conn.close()

init_db()


# ---------------- LOAD MODEL ----------------
model = tf.keras.models.load_model("dr_5class_model.keras", compile=False)

class_labels = ['Mild', 'Moderate', 'No_DR', 'Proliferate_DR', 'Severe']


# ---------------- HOME PAGE ----------------
@app.route("/", methods=["GET", "POST"])
def index():

    result = None
    severity = None
    confidence = None
    image_path = None

    if request.method == "POST":

        patient_name = request.form["patient_name"]
        age = request.form["age"]
        gender = request.form["gender"]
        duration = request.form["duration"]

        file = request.files["image"]

        if file:

            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            img = cv2.imread(filepath)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (224,224))

            image = img / 255.0
            image = np.expand_dims(image, axis=0)

            prediction = model.predict(image)

            class_index = np.argmax(prediction)
            confidence = round(float(np.max(prediction) * 100), 2)
            severity = class_labels[class_index]

            if severity == "No_DR":
                result = "No Diabetic Retinopathy Detected"
            else:
                result = "Diabetic Retinopathy Detected"


            # -------- SAVE TO DATABASE --------
            conn = sqlite3.connect("patients.db")
            cursor = conn.cursor()

            cursor.execute("""
            INSERT INTO patients
            (patient_name, age, gender, duration, image_name, severity, confidence, date_time)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                patient_name,
                age,
                gender,
                duration,
                file.filename,
                severity,
                confidence,
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))

            conn.commit()
            conn.close()

            image_path = file.filename


    return render_template(
        "index.html",
        result=result,
        severity=severity,
        confidence=confidence,
        image_path=image_path
    )


# ---------------- VIEW HISTORY ----------------
@app.route("/history")
def history():

    conn = sqlite3.connect("patients.db")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM patients ORDER BY id DESC")
    rows = cursor.fetchall()

    conn.close()

    return render_template("history.html", rows=rows)


# ---------------- DOWNLOAD CSV ----------------
@app.route("/download")
def download():

    conn = sqlite3.connect("patients.db")

    df = pd.read_sql_query("SELECT * FROM patients", conn)

    conn.close()

    file_path = "prediction_history.csv"
    df.to_csv(file_path, index=False)

    return send_file(file_path, as_attachment=True)


# ---------------- DISPLAY UPLOADED IMAGE ----------------
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


if __name__ == "__main__":
    app.run(debug=True)