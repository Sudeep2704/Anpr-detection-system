import cv2
import numpy as np
import easyocr
from ultralytics import YOLO

# --------------------------------
# Load YOLO Vehicle Model
# --------------------------------
vehicle_model = YOLO("yolov8s.pt")

# --------------------------------
# Load OCR
# --------------------------------
reader = easyocr.Reader(['en'])

# --------------------------------
# Load Image
# --------------------------------
image_path = "image.png"   # Your image file
frame = cv2.imread(image_path)

if frame is None:
    print("❌ Image not found.")
    exit()

print("✅ Image Loaded")

# --------------------------------
# Detect Vehicle
# --------------------------------
results = vehicle_model(frame, verbose=False)

vehicle_boxes = []

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        # COCO class 2 = car
        if cls == 2 and conf > 0.4:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            vehicle_boxes.append((x1, y1, x2, y2))

if len(vehicle_boxes) == 0:
    print("⚠️ No vehicle detected.")
    cv2.imwrite("output.jpg", frame)
    exit()

print("🚗 Vehicle detected.")

# --------------------------------
# Plate Detection using Contours
# --------------------------------
plate_detected = False

for (x1, y1, x2, y2) in vehicle_boxes:

    vehicle = frame[y1:y2, x1:x2]

    gray = cv2.cvtColor(vehicle, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 100, 200)

    contours, _ = cv2.findContours(
        edged.copy(),
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:15]

    for contour in contours:

        approx = cv2.approxPolyDP(contour, 10, True)

        if len(approx) == 4:

            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / float(h)
            area = w * h

            # Indian plate typical filtering
            if 2 < aspect_ratio < 6 and 3000 < area < 50000:

                plate_region = vehicle[y:y+h, x:x+w]

                # ----------------------------
                # OCR Preprocessing
                # ----------------------------
                plate_region = cv2.resize(
                    plate_region,
                    None,
                    fx=2,
                    fy=2
                )

                plate_gray = cv2.cvtColor(
                    plate_region,
                    cv2.COLOR_BGR2GRAY
                )

                plate_gray = cv2.bilateralFilter(
                    plate_gray,
                    11,
                    17,
                    17
                )

                thresh = cv2.adaptiveThreshold(
                    plate_gray,
                    255,
                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY,
                    11,
                    2
                )

                thresh = cv2.bitwise_not(thresh)

                # ----------------------------
                # OCR
                # ----------------------------
                result = reader.readtext(
                    thresh,
                    detail=1,
                    paragraph=False
                )

                plate_text = ""

                for (bbox, text, prob) in result:
                    if prob > 0.3:
                        cleaned = ''.join(
                            filter(str.isalnum, text)
                        )
                        plate_text += cleaned + " "

                plate_text = plate_text.strip()

                if len(plate_text) >= 6:

                    print("🚘 Detected Plate:", plate_text)

                    # Draw plate box
                    cv2.rectangle(
                        frame,
                        (x1 + x, y1 + y),
                        (x1 + x + w, y1 + y + h),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        plate_text,
                        (x1 + x, y1 + y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )

                    plate_detected = True
                    break

    if plate_detected:
        break

if not plate_detected:
    print("⚠️ Plate detected but OCR failed.")

# --------------------------------
# Save Output
# --------------------------------
cv2.imwrite("output.jpg", frame)
print("✅ Output saved as output.jpg")