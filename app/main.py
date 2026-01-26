import cv2
import numpy as np
from insightface.app import FaceAnalysis
from numpy.linalg import norm
import os


KNOWN_DIR = "known_faces"
SIM_THRESHOLD = 0.4
SCALE = 0.5
FRAME_SKIP = 3
DET_SIZE = (320, 320)

def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))

app = FaceAnalysis(
    name="buffalo_s",
    providers=["CPUExecutionProvider"]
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
    if len(faces) == 0:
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

        name = "Unknown"
        if len(known_embeddings) > 0:
            sims = [cosine_similarity(face.embedding, e) for e in known_embeddings]
            best = np.argmax(sims)
            if sims[best] > SIM_THRESHOLD:
                name = known_names[best]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    cv2.imshow("Face Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_id += 1

cap.release()
cv2.destroyAllWindows()
