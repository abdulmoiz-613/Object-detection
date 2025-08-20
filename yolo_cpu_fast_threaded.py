import cv2
import time
import threading
from ultralytics import YOLO

# Threaded video capture class
class WebcamStream:
    def __init__(self, src=0, width=1280, height=720):
        self.stream = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        self.stream.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.stream.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        (self.grabbed, self.frame) = self.stream.read()
        self.stopped = False
        self.lock = threading.Lock()

    def start(self):
        threading.Thread(target=self.update, daemon=True).start()
        return self

    def update(self):
        while not self.stopped:
            grabbed, frame = self.stream.read()
            with self.lock:
                self.grabbed = grabbed
                self.frame = frame
        self.stream.release()

    def read(self):
        with self.lock:
            frame = self.frame.copy()
        return frame

    def stop(self):
        self.stopped = True

# Load smallest YOLO model for speed
model = YOLO("yolov8s.pt")



IMG_SIZE = 480  # lower size for CPU speed
frame_skip = 2  # process every frame (set to 2/3 to skip frames)

# Start webcam stream
cap = WebcamStream(src=0).start()

prev_time = time.time()
frame_count = 0

while True:
    frame = cap.read()
    if frame is None:
        continue

    frame_count += 1
    if frame_count % frame_skip != 0:
        continue

    # Resize for YOLO input
    # Flip horizontally for mirror effect
    flipped_frame = cv2.flip(frame, 1)
    resized_frame = cv2.resize(flipped_frame, (IMG_SIZE, IMG_SIZE))


    # Run inference on CPU without plotting
    results = model.predict(resized_frame, imgsz=IMG_SIZE, verbose=False, device="cpu")

    # Draw detections manually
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

    cv2.imshow("YOLO CPU Fast Threaded", resized_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.stop()
cv2.destroyAllWindows()
