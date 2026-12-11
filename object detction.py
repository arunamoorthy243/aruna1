import cv2
from ultralytics import YOLO

# 1. Load YOLOv8 model (pre-trained on COCO dataset)
model = YOLO("yolov8n.pt")      # small, fast model; downloads automatically first time

# 2. Open the laptop webcam
cap = cv2.VideoCapture(0)       # 0 = default built-in camera

if not cap.isOpened():
    print("❌ Could not access camera")
    exit()

print("✅ Press q to quit")

# 3. Main loop
while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # 4. Run YOLO on the frame
    results = model(frame, verbose=False)

    # 5. Draw detections
    annotated_frame = results[0].plot()

    # 6. Display
    cv2.imshow("YOLOv8 Real-Time Detection", annotated_frame)

    # 7. Exit on pressing q
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 8. Clean-up
cap.release()
cv2.destroyAllWindows()
