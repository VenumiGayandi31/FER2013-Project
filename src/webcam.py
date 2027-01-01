"""Webcam inference entry point."""
import cv2
from src.face_detection import detect_faces
from src.preprocessing import load_config,prepare_face
cap = cv2.VideoCapture(0)
print(cap.isOpened())

cfg = load_config()


while True:
    ret, frame = cap.read()
    if not ret:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detect_faces (gray)
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        face_tensor = prepare_face(gray, x, y, w, h, cfg)
        print(face_tensor.shape)
        label, confidence = "happy", 0.80  # TEMP: replace with real model
        text = f"{label} {confidence:.0%}"
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Webcam", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()

cv2.destroyAllWindows()