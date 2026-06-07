from mediapipe.tasks.python import vision as _vis
from mediapipe.tasks import python as _py
from flask import Flask, Response, render_template, request, jsonify
import cv2
from ultralytics import YOLO
import mediapipe as mp
import numpy as np
from scipy.spatial import distance as dist
import time
import pyttsx3
import os
import urllib.request
import threading
from collections import deque
import json

app = Flask(__name__)

model = YOLO("best.pt")
video_path = None

# ─────────────────────────────────────────────
# 📥  FACE LANDMARK MODEL
# ─────────────────────────────────────────────
FACE_MODEL_PATH = "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
if not os.path.exists(FACE_MODEL_PATH):
    print("Downloading face landmarker model...")
    urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)


BaseOptions = _py.BaseOptions
FaceLandmarker = _vis.FaceLandmarker
FaceLandmarkerOptions = _vis.FaceLandmarkerOptions

landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_MODEL_PATH),
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
)

# ─────────────────────────────────────────────
# 🔊  VOICE ENGINE  (non-blocking thread)
# ─────────────────────────────────────────────
_voice_queue: list[str] = []
_voice_lock = threading.Lock()
_voice_busy = False


def _voice_worker():
    global _voice_busy
    engine = pyttsx3.init()
    engine.setProperty("rate", 165)
    while True:
        with _voice_lock:
            msg = _voice_queue.pop(0) if _voice_queue else None
        if msg:
            _voice_busy = True
            engine.say(msg)
            engine.runAndWait()
            _voice_busy = False
        else:
            time.sleep(0.05)


threading.Thread(target=_voice_worker, daemon=True).start()


def speak(text: str):
    """Queue a voice message; drops duplicate if same text already queued."""
    with _voice_lock:
        if text not in _voice_queue:
            _voice_queue.append(text)


# ─────────────────────────────────────────────
# 🚦  TRAFFIC SIGN CONFIG
# ─────────────────────────────────────────────
SIGN_MESSAGES = {
    "doNotEnter":         "Warning — Do Not Enter",
    "pedestrianCrossing": "Pedestrian crossing ahead — slow down",
    "speedLimit15":       "Speed limit Sign Detected",
    "speedLimit25":       "Speed limit Sign Detected",
    "speedLimit30":       "Speed limit Sign Detected",
    "speedLimit35":       "Speed limit Sign Detected",
    "speedLimit40":       "Speed limit Sign Detected",
    "speedLimit45":       "Speed limit Sign Detected",
    "speedLimit50":       "Speed limit Sign Detected",
    "speedLimit65":       "Speed limit Sign Detected",
    "stop":               "Stop sign ahead",
    "yield":              "Yield ahead",
}

SIGN_COLORS = {
    "doNotEnter":         (0,   0,   220),
    "stop":               (0,   0,   200),
    "pedestrianCrossing": (0,  180,  255),
    "yield":              (0,  200,  255),
}

SIGN_CONF_THRESHOLD = 0.65   # minimum confidence to consider detection valid
SIGN_CONFIRM_FRAMES = 4      # must appear for N frames before announcing
SIGN_COOLDOWN_SEC = 10.0   # seconds before re-announcing same sign

# Per-sign runtime state
sign_confirm: dict[str, int] = {k: 0 for k in SIGN_MESSAGES}
sign_last_spoken: dict[str, float] = {k: 0.0 for k in SIGN_MESSAGES}

# ─────────────────────────────────────────────
# 😴  DROWSINESS PARAMETERS
# ─────────────────────────────────────────────
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]
MOUTH_IDX = [61,  291,  39, 181, 0,   17, 269, 405]   # for yawn detection

EAR_THRESH = 0.22   # below → eyes closing
MAR_THRESH = 0.65   # above → yawn
EAR_BUFFER_LEN = 20     # rolling smooth window
PERCLOS_WINDOW = 90     # frames for PERCLOS (% eye closure)
PERCLOS_THRESH = 0.30   # >30 % of recent frames closed → drowsy
DROWSY_FRAMES_MIN = 20     # consecutive low-EAR frames → instant alert
YAWN_FRAMES_MIN = 15     # consecutive high-MAR frames → yawn alert

ear_buffer = deque(maxlen=EAR_BUFFER_LEN)
perclos_buf = deque(maxlen=PERCLOS_WINDOW)   # 1 = closed, 0 = open
consec_closed = 0
consec_yawn = 0
drowsy_alerted = False
yawn_alerted = False
DROWSY_COOLDOWN = 6.0
last_drowsy_alert = 0.0
last_yawn_alert = 0.0

# ─────────────────────────────────────────────
# 📡  SHARED LIVE STATUS  (read by /status endpoint)
# ─────────────────────────────────────────────
live_status: dict = {
    "ear": 0.0,
    "drowsy": False,
    "yawn": False,
    "signs": [],
}

# ─────────────────────────────────────────────
# 👁️  GEOMETRY HELPERS
# ─────────────────────────────────────────────


def _pts(lm, idx, w, h):
    return np.array([[lm[i].x * w, lm[i].y * h] for i in idx])


def compute_ear(lm, idx, w, h):
    p = _pts(lm, idx, w, h)
    return (dist.euclidean(p[1], p[5]) + dist.euclidean(p[2], p[4])) / \
           (2.0 * dist.euclidean(p[0], p[3]) + 1e-6)


def compute_mar(lm, w, h):
    """Mouth Aspect Ratio for yawn detection."""
    p = _pts(lm, MOUTH_IDX, w, h)
    vertical = (dist.euclidean(p[2], p[6]) + dist.euclidean(p[3], p[7]))
    horizontal = dist.euclidean(p[0], p[1]) + 1e-6
    return vertical / (2.0 * horizontal)

# ─────────────────────────────────────────────
# 🌐  ROUTES
# ─────────────────────────────────────────────


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/upload', methods=['POST'])
def upload():
    global video_path
    f = request.files['video']
    video_path = "input.mp4"
    f.save(video_path)
    return "OK"


@app.route('/status')
def status():
    return jsonify(live_status)

# ─────────────────────────────────────────────
# 🎬  MAIN GENERATION LOOP
# ─────────────────────────────────────────────


def generate_frames():
    global consec_closed, consec_yawn, drowsy_alerted, yawn_alerted
    global last_drowsy_alert, last_yawn_alert, live_status

    # Reset per-sign state for new video
    for k in sign_confirm:
        sign_confirm[k] = 0
    for k in sign_last_spoken:
        sign_last_spoken[k] = 0.0

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # ── Speed-up: skip every other frame ──
    SKIP = 2          # process 1 in every SKIP frames
    frame_idx = 0

    # ── YOLO runs on resized frame to save time ──
    YOLO_W = 640

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % SKIP != 0:
            continue

        h, w = frame.shape[:2]
        now = time.time()

        # ── Resize for display (cap at 720p width) ──
        if w > 1280:
            scale = 1280 / w
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            h, w = frame.shape[:2]

        # ────────────────────────────────────────────
        # 😴  DROWSINESS + YAWN DETECTION
        # ────────────────────────────────────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        fl_result = landmarker.detect(mp_img)

        ear_val = 0.0
        drowsy = False
        yawning = False

        if fl_result.face_landmarks:
            lm = fl_result.face_landmarks[0]

            raw_ear = (compute_ear(lm, LEFT_EYE,  w, h) +
                       compute_ear(lm, RIGHT_EYE, w, h)) / 2
            ear_buffer.append(raw_ear)
            ear_val = float(np.mean(ear_buffer))

            mar_val = compute_mar(lm, w, h)

            # ── PERCLOS update ──
            perclos_buf.append(1 if ear_val < EAR_THRESH else 0)
            perclos = sum(perclos_buf) / len(perclos_buf)

            # ── Consecutive closure ──
            if ear_val < EAR_THRESH:
                consec_closed += 1
            else:
                consec_closed = max(0, consec_closed - 1)

            # ── Yawn ──
            if mar_val > MAR_THRESH:
                consec_yawn += 1
            else:
                consec_yawn = max(0, consec_yawn - 1)

            # ── Drowsy flag: either long blink OR high PERCLOS ──
            if consec_closed >= DROWSY_FRAMES_MIN or perclos >= PERCLOS_THRESH:
                drowsy = True

            if consec_yawn >= YAWN_FRAMES_MIN:
                yawning = True

            # ── Alerts ──
            if drowsy and (now - last_drowsy_alert) > DROWSY_COOLDOWN:
                speak("Alert! You appear drowsy. Please take a break.")
                last_drowsy_alert = now

            if yawning and (now - last_yawn_alert) > DROWSY_COOLDOWN:
                speak("Yawn detected. Consider pulling over for a rest.")
                last_yawn_alert = now

            # ── Draw EAR bar ──
            bar_x, bar_y, bar_h_max = w - 30, h - 20, 120
            bar_fill = int(bar_h_max * min(ear_val / 0.35, 1.0))
            color = (0, 220, 80) if ear_val > EAR_THRESH else (0, 80, 255)
            cv2.rectangle(frame, (bar_x, bar_y - bar_h_max),
                          (bar_x + 16, bar_y), (40, 40, 40), -1)
            cv2.rectangle(frame, (bar_x, bar_y - bar_fill),
                          (bar_x + 16, bar_y), color, -1)
            cv2.putText(frame, "EAR", (bar_x - 2, bar_y - bar_h_max - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

        # ── HUD overlays ──
        if drowsy:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 56), (0, 0, 180), -1)
            cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
            cv2.putText(frame, "⚠  DROWSINESS ALERT — TAKE A BREAK",
                        (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85,
                        (255, 255, 255), 2)

        if yawning and not drowsy:
            cv2.putText(frame, "YAWN DETECTED", (12, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)

        # ────────────────────────────────────────────
        # 🚦  YOLO — TRAFFIC SIGN DETECTION
        # ────────────────────────────────────────────
        small = cv2.resize(frame, (YOLO_W, int(h * YOLO_W / w)))
        sx, sy = w / small.shape[1], h / small.shape[0]

        yolo_results = model(small, verbose=False)

        detected_signs = []

        for box in yolo_results[0].boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = yolo_results[0].names[cls_id]

            # ── Only known classes + confidence gate ──
            if cls_name not in SIGN_MESSAGES or conf < SIGN_CONF_THRESHOLD:
                # Still reset confirmation so flicker doesn't carry over
                if cls_name in sign_confirm:
                    sign_confirm[cls_name] = 0
                continue

            # ── Scale coords back to display frame ──
            x1, y1, x2, y2 = box.xyxy[0]
            x1 = int(x1 * sx)
            y1 = int(y1 * sy)
            x2 = int(x2 * sx)
            y2 = int(y2 * sy)

            # ── Confirmation buffer ──
            sign_confirm[cls_name] = sign_confirm.get(cls_name, 0) + 1
            confirmed = sign_confirm[cls_name] >= SIGN_CONFIRM_FRAMES

            bcolor = SIGN_COLORS.get(cls_name, (0, 220, 80))
            thick = 3 if confirmed else 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), bcolor, thick)

            label = cls_name
            if "speedLimit" in cls_name:
                label = "Speed Limit"

            tag = f"{label}  {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10),
                          (x1 + tw + 8, y1), bcolor, -1)
            cv2.putText(frame, tag, (x1 + 4, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            if confirmed:
                detected_signs.append(cls_name)

                # ── Voice: cooldown guard ──
                if (now - sign_last_spoken.get(cls_name, 0)) > SIGN_COOLDOWN_SEC:
                    speak(SIGN_MESSAGES[cls_name])
                    sign_last_spoken[cls_name] = now

        # Reset confirm counters for classes NOT seen this frame
        seen_this_frame = {
            yolo_results[0].names[int(b.cls[0])]
            for b in yolo_results[0].boxes
            if float(b.conf[0]) >= SIGN_CONF_THRESHOLD
        }
        for k in sign_confirm:
            if k not in seen_this_frame:
                sign_confirm[k] = max(0, sign_confirm[k] - 1)

        # ── Update live status ──
        live_status = {
            "ear":    round(ear_val, 3),
            "drowsy": drowsy,
            "yawn":   yawning,
            "signs":  list(set(detected_signs)),
        }

        # ────────────────────────────────────────────
        # 📡  ENCODE & STREAM
        # ────────────────────────────────────────────
        encode_params = [cv2.IMWRITE_JPEG_QUALITY, 82]
        _, buffer = cv2.imencode('.jpg', frame, encode_params)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n'
               + buffer.tobytes() + b'\r\n')

    cap.release()


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


if __name__ == "__main__":
    app.run(debug=False, threaded=True)   # threaded=True for /status polling
