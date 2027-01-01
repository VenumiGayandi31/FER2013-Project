"""Webcam inference entry point."""
import cv2
from collections import deque
from src.face_detection import detect_faces
from src.preprocessing import prepare_face
from src.inference import load_model, predict_face
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: could not open the webcam. Close other camera apps and try again.")
    raise SystemExit(1)

model, cfg = load_model()
history = deque(maxlen=5)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: could not read from the webcam. It may be in use by another app.")
        break
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces (gray)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        face_tensor = prepare_face(gray, x, y, w, h, cfg)
        if len(faces) != 1:
            history.clear()
        label, confidence = predict_face(model, face_tensor, cfg,history)
        text = f"{label} {confidence:.0%}"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()

cv2.destroyAllWindows()