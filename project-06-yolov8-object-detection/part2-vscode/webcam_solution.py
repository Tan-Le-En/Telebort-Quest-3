# Project 06: YOLOv8 Object Detection - Part 2 (Webcam Detection)
# Complete Solution

from ultralytics import YOLO
import cv2 as cv
import math
print("✅ Libraries imported!")

# Load custom trained model
model = YOLO(model="content/runs/detect/train/weights/best.pt")
class_names = model.names
print(f"✅ Model loaded! Classes: {class_names}")

# Initialize webcam
webcam = cv.VideoCapture(0)
if not webcam.isOpened():
    print("Error: Could not open webcam!")
    exit()
print("✅ Webcam started... Press 'Q' to quit")

# Detection loop
while True:
    # Read frame
    success, frame = webcam.read()
    if not success:
        print("Error: Could not read frame")
        break

    # Run detection
    results = model(frame)

    # Draw bounding boxes
    for result in results:
        boxes = result.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cls = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = class_names[cls]

            # Draw box (green)
            cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            label = f"{class_name} {conf:.2f}"
            cv.putText(frame, label, (x1, y1 - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

    # Display frame
    cv.imshow('YOLOv8 Live Detection', frame)

    # Quit on 'Q' key
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
webcam.release()
cv.destroyAllWindows()
print("✅ Detection stopped. Goodbye!")
