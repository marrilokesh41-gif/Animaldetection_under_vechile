from flask import Flask, jsonify
import cv2
from ultralytics import YOLO
from playsound import playsound
import threading
import os

ALARM_PATH = r"C:\Users\marri\OneDrive\Desktop\animal_detection_project\emergency-alarm-69780.mp3"
YOLO_MODEL_PATH = "yolov8n.pt"  
ANIMALS = ["cat", "dog", "cow", "elephant", "bird", "horse"]

if not os.path.exists(ALARM_PATH):
    print("❌ Alarm file not found:", ALARM_PATH)
    exit()

model = YOLO(YOLO_MODEL_PATH)
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

app = Flask(__name__)
def play_alarm():
    threading.Thread(target=lambda: playsound(ALARM_PATH)).start()

@app.route("/detect", methods=["GET"])
def detect_animal():
    ret, frame = cap.read()
    if not ret:
        return jsonify({"status": "No frame from camera"})

    results = model(frame)
    detected_animals = []

    for r in results:
        for c in r.boxes.cls:
            label = model.names[int(c)]
            if label in ANIMALS:
                detected_animals.append(label)

    if detected_animals:
        play_alarm()
        return jsonify({"status": f"Animal detected! Alarm triggered 🚨", "animals": detected_animals})
    else:
        return jsonify({"status": "No animals detected ✅"})

if __name__ == "__main__":
    print("🚀 Starting Animal Detection Server...")
    app.run(host="0.0.0.0", port=5000)  
