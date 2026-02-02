import cv2
import numpy as np
from insightface.app import FaceAnalysis
from numpy.linalg import norm
import os
import time
import threading
from queue import Queue
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

SIM_THRESHOLD = 0.45
SCALE = 0.5
FRAME_SKIP = 3
DET_SIZE = (320, 320)

ATTENDANCE_COOLDOWN = 60  # seconds
AUTO_ATTENDANCE = True


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_DIR = os.path.join(SCRIPT_DIR, "known_faces")

def cosine_sim_matrix(emb, known_embs):
    return np.dot(known_embs, emb) / (
        np.linalg.norm(known_embs, axis=1) * norm(emb)
    )

last_attendance = {}
attendance_queue = Queue()

def attendance_worker():
    while True:
        name = attendance_queue.get()
        if name is None:
            break
        print(f"[ATTENDANCE] Recorded for {name}")
        attendance_queue.task_done()

worker = threading.Thread(target=attendance_worker, daemon=True)
worker.start()

def record_attendance(name):
    now = time.time()
    if name in last_attendance and now - last_attendance[name] < ATTENDANCE_COOLDOWN:
        return
    last_attendance[name] = now
    attendance_queue.put(name)

app = FaceAnalysis(
    name="buffalo_s",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
app.prepare(ctx_id=0, det_size=DET_SIZE)

known_embeddings = []
known_names = []

for file in os.listdir(KNOWN_DIR):
    path = os.path.join(KNOWN_DIR, file)
    name = os.path.splitext(file)[0]

    img = cv2.imread(path)
    if img is None:
        continue

    faces = app.get(img)
    if not faces:
        print(f"[WARN] No face in {file}")
        continue

    known_embeddings.append(faces[0].embedding)
    known_names.append(name)
    print(f"[OK] Loaded {name}")

known_embeddings = np.array(known_embeddings)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

faces = []
frame_id = 0

fps = 0.0
fps_counter = 0
fps_timer = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    small = cv2.resize(frame, None, fx=SCALE, fy=SCALE)

    if frame_id % FRAME_SKIP == 0:
        faces = app.get(small)

    for face in faces:
        x1, y1, x2, y2 = (face.bbox / SCALE).astype(int)

        label = "Unknown"
        color = (0, 0, 255)

        if len(known_embeddings) > 0:
            sims = cosine_sim_matrix(face.embedding, known_embeddings)
            best = np.argmax(sims)

            if sims[best] > SIM_THRESHOLD:
                label = known_names[best]
                color = (0, 255, 0)
                if AUTO_ATTENDANCE:
                    record_attendance(label)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    fps_counter += 1
    if fps_counter >= 10:
        now = time.time()
        fps = fps_counter / (now - fps_timer)
        fps_timer = now
        fps_counter = 0

    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    cv2.imshow("Face Recognition Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_id += 1

cap.release()
cv2.destroyAllWindows()
attendance_queue.put(None)
