# Project 06: YOLOv8 Object Detection - Part 2 (Image Detection)
# Student Template - Completed

# ============================================
# Phase 1: Imports
# ============================================
from ultralytics import YOLO
import cv2 as cv
import math

print("✅ Libraries imported!")

# ============================================
# Phase 2: Load Model
# ============================================
model = YOLO(model="content/weights/best.pt")
class_names = model.names

print(f"✅ Model loaded! Classes: {class_names}")

# ============================================
# Phase 3: Load and Process Image
# ============================================
img = cv.imread('image1.jpg')
if img is None:
    print("Error: Could not load image. Make sure 'image1.jpg' exists.")
    exit()

img = cv.resize(img, (1280, 720))
print(f"✅ Image loaded and resized to: {img.shape}")

# ============================================
# Phase 4: Run Detection
# ============================================
results = model(img)

for result in results:
    boxes = result.boxes
    for box in boxes:
        # Get coordinates
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # Get class and confidence
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        class_name = class_names[cls]

        # Draw bounding box
        cv.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw label
        label = f"{class_name} {conf:.2f}"
        cv.putText(img, label, (x1, y1 - 10),
                   cv.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        print(f"Detected: {class_name} ({conf:.2f})")

# ============================================
# Phase 5: Display Results
# ============================================
cv.imshow('YOLOv8 Object Detection', img)
print("Press any key to close...")
cv.waitKey(0)
cv.destroyAllWindows()

print("\n✅ Object detection complete!")