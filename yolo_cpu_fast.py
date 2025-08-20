import cv2
import time
from ultralytics import YOLO

# Load smallest YOLO model for speed
model = YOLO("yolov8m.pt")

# Reduce resolution for faster processing (e.g., 320x320)
IMG_SIZE = 320

# Open webcam with lower resolution capture
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)   # Capture at smaller res
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 780)

prev_time = time.time()
frame_skip = 1   # Process every frame (increase to 2 or 3 to skip frames for more FPS)
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    if frame_count % frame_skip != 0:
        continue
    


    # Flip horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    # Resize for model input
    resized_frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))

    # Run inference without plotting for speed
    results = model.predict(resized_frame, imgsz=IMG_SIZE, verbose=False, device="cpu")

    # Draw detections manually (only boxes & labels)
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = box.conf[0]
        cls = int(box.cls[0])
        label = f"{model.names[cls]} {conf:.2f}"

        cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(resized_frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # FPS counter
    now = time.time()
    fps = 1 / (now - prev_time)
    prev_time = now
    cv2.putText(resized_frame, f"FPS: {fps:.1f}", (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    cv2.imshow("YOLO CPU Fast", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

