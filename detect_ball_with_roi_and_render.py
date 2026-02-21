import cv2
import csv
import matplotlib.pyplot as plt
from ultralytics import YOLO
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SCATTER_PATH = os.path.join(PROJECT_ROOT, "scatter.png")

print("Working dir:", os.getcwd())
print("Script dir:", os.path.dirname(os.path.abspath(__file__)))


VIDEO_PATH = "ball1.mp4"
MODEL_PATH = "yolov8x.pt"
OUTPUT_VIDEO = "output_video.mp4"

CONF = 0.05
FRAME_SKIP = 2

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
names = model.model.names

cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()

if not ret:
    print("Cannot open video")
    exit()

instruction = """
INSTRUCTIONS:

1. Drag a box around the cricket pitch area
2. Press ENTER to confirm
3. Press C to cancel

Tip: Include full ball trajectory area.
"""

print(instruction)

# # Show message on frame
# frame_copy = frame.copy()
# cv2.putText(
#     frame_copy,
#     "Drag ROI around pitch and press ENTER",
#     (30, 80),
#     cv2.FONT_HERSHEY_SIMPLEX,
#     1.6,        # font scale (bigger)
#     (0, 255, 0),
#     4,          # thickness (bolder)
#     cv2.LINE_AA
# )

# cv2.imshow("ROI Instructions", frame_copy)
# cv2.waitKey(2000)   # show for 2 seconds
# cv2.destroyAllWindows()

ret, frame = cap.read()

# ---- SHOW ROI INSTRUCTIONS WITH BIG TEXT ----
frame_copy = frame.copy()

text = "Drag ROI around pitch and press ENTER"
font = cv2.FONT_HERSHEY_SIMPLEX
scale = 1.8
thickness = 4

(text_w, text_h), _ = cv2.getTextSize(text, font, scale, thickness)

# background box
cv2.rectangle(
    frame_copy,
    (30, 40),
    (30 + text_w + 20, 40 + text_h + 20),
    (0, 0, 0),
    -1
)

# bold text
cv2.putText(
    frame_copy,
    text,
    (40, 40 + text_h),
    font,
    scale,
    (0, 255, 0),
    thickness,
    cv2.LINE_AA
)

cv2.imshow("Instructions", frame_copy)
cv2.waitKey(2000)
cv2.destroyAllWindows()

# ---- NOW ASK USER FOR ROI ----
roi = cv2.selectROI("Select Pitch ROI", frame, False)



#print("\nSelect ROI around pitch and press ENTER")
#roi = cv2.selectROI("ROI", frame, False)
cv2.destroyAllWindows()

x, y, w, h = roi
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

fps = cap.get(cv2.CAP_PROP_FPS)
SLOW_FACTOR = 1
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

out = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps/SLOW_FACTOR,
    (width, height)
)

positions = []
frame_id = 0

print("Running detection...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_id += 1



    if frame_id % FRAME_SKIP != 0:
        out.write(frame)
        continue

    crop = frame[y:y+h, x:x+w]
    results = model(crop, imgsz=1280, conf=CONF, verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:
            cls = int(box.cls[0])
            if names[cls] != "sports ball":
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            cx = (x1 + x2) // 2 + x
            cy = (y1 + y2) // 2 + y

            positions.append((frame_id, cx, cy))

            # Draw bounding box
            cv2.rectangle(frame, (x1+x, y1+y), (x2+x, y2+y), (0,255,0), 4)
            cv2.putText(frame, "BALL", (x1+x, y1+y-10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            cv2.circle(frame, (cx, cy), 4, (0,0,255), -1)

    REPEAT = 3
    for _ in range(REPEAT):
        out.write(frame)

    

cap.release()
out.release()




print("Raw detections:", len(positions))

if len(positions) == 0:
    print("No detections found.")
    exit()

# Save CSV
with open("positions.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["frame","x","y"])
    writer.writerows(positions)

print("Saved positions.csv")

# Scatter plot
xs = [p[1] for p in positions]
ys = [p[2] for p in positions]

plt.figure(figsize=(10,6))

plt.scatter(xs, ys)
plt.gca().invert_yaxis()

plt.title("Raw Cricket Ball Detections")
plt.xlabel("X")
plt.ylabel("Y")

plt.xlim(min(xs)-10, max(xs)+10)
plt.ylim(max(ys)+10, min(ys)-10)

plt.tight_layout()
plt.savefig(SCATTER_PATH, dpi=200)

print("Saved scatter.png")
plt.show()



print("Saved video:", OUTPUT_VIDEO)
