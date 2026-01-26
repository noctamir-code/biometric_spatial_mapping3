import cv2
import numpy as np
from insightface.app import FaceAnalysis
import warnings

# Suppress that pesky FutureWarning from insightface
warnings.filterwarnings("ignore", category=FutureWarning)

DET_SIZE = (320, 320)
SCALE = 0.5  # Processing at 320x240
FRAME_SKIP = 3

app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=DET_SIZE, det_thresh=0.6)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# Optional: lower resolution at the hardware level for even more speed
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

faces = []
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
        
    frame = cv2.flip(frame, 1)
    
    # Resize for inference speed
    small = cv2.resize(frame, (0, 0), fx=SCALE, fy=SCALE)

    if frame_id % FRAME_SKIP == 0:
        # InsightFace detects on the 'small' frame
        faces = app.get(small)

    for face in faces:
        # Scale the coordinates back up to the original frame size
        # bbox is [x1, y1, x2, y2]
        box = face.bbox / SCALE
        x1, y1, x2, y2 = box.astype(int)
        
        # Draw Bounding Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Optional: Draw Landmarks for Spatial Mapping
        if hasattr(face, 'kps'):
            for kp in face.kps:
                kp_scaled = (kp / SCALE).astype(int)
                cv2.circle(frame, tuple(kp_scaled), 1, (0, 0, 255), -1)

    cv2.imshow("SCRFD Fast", frame)

    # Standard way to handle window closing
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q") or cv2.getWindowProperty("SCRFD Fast", cv2.WND_PROP_VISIBLE) < 1:
        break

    frame_id += 1

cap.release()
cv2.destroyAllWindows()