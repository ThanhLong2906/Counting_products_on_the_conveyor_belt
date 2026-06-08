import cv2
import threading
from dotenv import load_dotenv
import os
import time
from pathlib import Path
import argparse
import threading
from collections import deque

parser = argparse.ArgumentParser(description="Run inference and counting on RTSP stream")
parser.add_argument("--output", type=str, default="data", help="Folder to save results JSON")
args = parser.parse_args()

current_dir = Path(__file__).resolve().parent
# 1. load variables from .env file
load_dotenv()

CAM_USER = os.getenv('CAM_USERNAME')
CAM_PASS = os.getenv('CAM_PASSWORD')
CAM_IP = os.getenv('CAM_IP')
CAM_PORT = os.getenv('CAM_PORT')
CAM_CHANNEL = os.getenv('CAM_CHANNEL')

# connect to camera
rtsp_url = f'rtsp://{CAM_USER}:{CAM_PASS}@{CAM_IP}:{CAM_PORT}/Streaming/Channels/{CAM_CHANNEL}'     

RECONNECT_DELAY = 3
MAX_BUFFER = 1  # giảm latency

FPS = 25  # override ổn định công nghiệp
WIDTH = None
HEIGHT = None

# =========================
# FRAME BUFFER (LATEST ONLY)
# =========================
frame_buffer = deque(maxlen=MAX_BUFFER)
lock = threading.Lock()

running = True
is_recording = False

out = None

window_name = "RTSP Production Recorder"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# =========================
# RTSP THREAD (AUTO RECONNECT)
# =========================
def rtsp_reader():
    global WIDTH, HEIGHT, running

    cap = None

    while running:
        try:
            if cap is None or not cap.isOpened():
                print("[INFO] Connecting RTSP...")
                cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
                time.sleep(1)

                if not cap.isOpened():
                    print("[WARN] Cannot connect, retry...")
                    time.sleep(RECONNECT_DELAY)
                    continue

                # init size
                ret, frame = cap.read()
                if ret:
                    HEIGHT, WIDTH = frame.shape[:2]
                    with lock:
                        frame_buffer.append(frame)

            ret, frame = cap.read()
            
            if not ret:
                print("[WARN] Frame lost → reconnecting...")
                cap.release()
                cap = None
                time.sleep(RECONNECT_DELAY)
                continue

            with lock:
                frame_buffer.append(frame)

        except Exception as e:
            print("[ERROR]", e)
            time.sleep(RECONNECT_DELAY)

    if cap:
        cap.release()


# =========================
# START THREAD
# =========================
thread = threading.Thread(target=rtsp_reader, daemon=True)
thread.start()


# =========================
# MAIN LOOP
# =========================
print("Controls: r=record | s=stop | q=quit")

fourcc = cv2.VideoWriter_fourcc(*"mp4v")

while True:
    frame = None

    with lock:
        if len(frame_buffer) > 0:
            frame = frame_buffer[-1].copy()

    if frame is None:
        continue
    cv2.line(frame, (1800, 700), (1800, 800), (0,0,255), 3)
    # overlay status
    if is_recording:
        cv2.putText(frame, "RECORDING", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 0, 255), 2)

        if out is not None:
            out.write(frame)

    cv2.imshow(window_name, frame)

    key = cv2.waitKey(1) & 0xFF

    # =========================
    # START RECORD
    # =========================
    if key == ord('r') and not is_recording:
        if WIDTH is None:
            print("[WARN] No frame size yet")
            continue

        filename = time.strftime("record_%Y%m%d_%H%M%S.mp4")
        out = cv2.VideoWriter(filename, fourcc, FPS, (WIDTH, HEIGHT))

        is_recording = True
        print(f"[REC] Start: {filename}")

    # =========================
    # STOP RECORD
    # =========================
    elif key == ord('s') and is_recording:
        is_recording = False

        if out is not None:
            out.release()
            out = None

        print("[REC] Stopped")

    # =========================
    # QUIT
    # =========================
    elif key == ord('q'):
        print("[EXIT]")
        running = False
        break


# =========================
# CLEANUP
# =========================
running = False

if out is not None:
    out.release()

cv2.destroyAllWindows()