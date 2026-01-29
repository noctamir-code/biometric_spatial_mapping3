import cv2
import numpy as np
from insightface.app import FaceAnalysis
from numpy.linalg import norm
import os
import time
import logging
import threading
from queue import Queue
import warnings

# Suppress FutureWarnings from InsightFace
warnings.filterwarnings('ignore', category=FutureWarning)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
KNOWN_DIR = os.path.join(SCRIPT_DIR, "known_faces")

SIM_THRESHOLD = 0.4
SCALE = 0.5
FRAME_SKIP = 3
DET_SIZE = (320, 320)

# Attendance settings
ATTENDANCE_COOLDOWN = 60  # Seconds between attendance records for same person
AUTO_ATTENDANCE = True     # Automatically record attendance on recognition

def cosine_similarity(a, b):
    return np.dot(a, b) / (norm(a) * norm(b))


# Initialize Odoo client
odoo_client = None
try:
    from odoo_config import (
        ODOO_URL, ODOO_DATABASE, ODOO_USERNAME, ODOO_API_KEY,
        EMPLOYEE_MAPPING, ODOO_ENABLED
    )
    if ODOO_ENABLED:
        from odoo_client import OdooAttendanceClient
        odoo_client = OdooAttendanceClient(
            url=ODOO_URL,
            db=ODOO_DATABASE,
            username=ODOO_USERNAME,
            password=ODOO_API_KEY,
            employee_mapping=EMPLOYEE_MAPPING
        )
        logger.info("Odoo client initialized")
    else:
        logger.info("Odoo integration disabled in config")
except ImportError as e:
    logger.warning(f"Odoo integration not available: {e}")
except Exception as e:
    logger.error(f"Failed to initialize Odoo client: {e}")

# Track last attendance time for each person (cooldown)
last_attendance: dict[str, float] = {}
pending_attendance: set = set()  # Names currently being processed

# Background queue for attendance API calls
attendance_queue: Queue = Queue()


def attendance_worker():
    """Background worker to process attendance API calls without blocking."""
    while True:
        name = attendance_queue.get()
        if name is None:  # Shutdown signal
            break
        
        try:
            # Use check_in directly (creates hr.attendance record)
            success, message = odoo_client.check_in(name)
            if success:
                logger.info(f"✓ {message}")
            else:
                # If already checked in, that's fine
                if "already checked in" in message.lower():
                    logger.info(f"ℹ {message}")
                else:
                    logger.warning(f"✗ {message}")
        except Exception as e:
            logger.error(f"Attendance error for {name}: {e}")
        finally:
            pending_attendance.discard(name)
            attendance_queue.task_done()


# Start background worker thread
if odoo_client:
    worker_thread = threading.Thread(target=attendance_worker, daemon=True)
    worker_thread.start()


def record_attendance(name: str) -> None:
    """Queue attendance recording (non-blocking)."""
    if not odoo_client or not AUTO_ATTENDANCE:
        return
    
    # Skip if already pending
    if name in pending_attendance:
        return
    
    current_time = time.time()
    
    # Check cooldown (skip if recently recorded)
    if name in last_attendance:
        elapsed = current_time - last_attendance[name]
        if elapsed < ATTENDANCE_COOLDOWN:
            return
    
    # Mark as pending and update cooldown immediately to prevent spam
    pending_attendance.add(name)
    last_attendance[name] = current_time
    
    # Queue for background processing
    attendance_queue.put(name)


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

cap = cv2.VideoCapture(0)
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
        color = (0, 0, 255)  # Red for unknown
        
        if len(known_embeddings) > 0:
            sims = [cosine_similarity(face.embedding, e) for e in known_embeddings]
            best = np.argmax(sims)
            if sims[best] > SIM_THRESHOLD:
                name = known_names[best]
                color = (0, 255, 0)  # Green for recognized
                
                # Record attendance
                record_attendance(name)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            name,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

    # Display status info
    status = "Odoo: Connected" if odoo_client else "Odoo: Disabled"
    cv2.putText(frame, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(frame, "Q: Quit | C: Check-in | O: Check-out", (10, frame.shape[0] - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

    cv2.imshow("Face Recognition Attendance", frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c") and odoo_client:
        # Manual check-in for last recognized face
        for face in faces:
            if len(known_embeddings) > 0:
                sims = [cosine_similarity(face.embedding, e) for e in known_embeddings]
                best = np.argmax(sims)
                if sims[best] > SIM_THRESHOLD:
                    name = known_names[best]
                    success, msg = odoo_client.check_in(name)
                    logger.info(f"Manual check-in: {msg}")
                    break
    elif key == ord("o") and odoo_client:
        # Manual check-out for last recognized face
        for face in faces:
            if len(known_embeddings) > 0:
                sims = [cosine_similarity(face.embedding, e) for e in known_embeddings]
                best = np.argmax(sims)
                if sims[best] > SIM_THRESHOLD:
                    name = known_names[best]
                    success, msg = odoo_client.check_out(name)
                    logger.info(f"Manual check-out: {msg}")
                    break

    frame_id += 1

cap.release()
cv2.destroyAllWindows()

# Shutdown background worker
if odoo_client:
    attendance_queue.put(None)  # Signal to stop

logger.info("Application closed")