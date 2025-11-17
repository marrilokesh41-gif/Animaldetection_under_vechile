import cv2
from ultralytics import YOLO
from playsound import playsound
import threading
import os
from flask import Flask, jsonify
ALARM_PATH = r"C:\Users\marri\OneDrive\Desktop\animal_detection_project\emergency-alarm-69780.mp3"

if not os.path.exists(ALARM_PATH):
    print("❌ Alarm file not found at:", ALARM_PATH)
    exit()
animals = ["cat", "dog", "cow", "elephant", "bird", "horse"]
model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    print("❌ Error: Cannot open webcam")
    exit()
app = Flask(__name__)
animal_detected_flag = False
@app.route('/')
def home():
    return jsonify(message="Animal Detection Server is Running ✅")

@app.route('/detect')
def detect_animal():
    """
    Endpoint accessed by MIT App Inventor.
    Returns whether an animal is detected.
    """
    global animal_detected_flag
    if animal_detected_flag:
        return jsonify(status="success", message="Animal detected! 🚨")
    else:
        return jsonify(status="success", message="No animal detected ✅")

def play_alarm():
    """
    Play alarm sound in a separate thread to avoid blocking.
    """
    def _play():
        try:
            playsound(ALARM_PATH)
        except Exception as e:
            print("⚠️ Error playing sound:", e)
    threading.Thread(target=_play, daemon=True).start()
def run_server():
    app.run(host="0.0.0.0", port=5000, debug=False)

threading.Thread(target=run_server, daemon=True).start()

print("🚀 Animal detection system started. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame.")
        break

    results = model(frame)
    detected = []

    for r in results:
        for c in r.boxes.cls:
            label = model.names[int(c)]
            if label in animals:
                detected.append(label)

    animal_detected_flag = bool(detected)

    if detected:
        print(f"⚠️ Animal detected: {detected}")
        play_alarm()
    else:
        print("✅ No animal detected")

    cv2.imshow("Animal Detection", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
print("🛑 Detection stopped.")
