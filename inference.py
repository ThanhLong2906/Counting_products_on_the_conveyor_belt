import cv2
from ultralytics import YOLO
import threading
from dotenv import load_dotenv
import os
import time
from collections import defaultdict, Counter
import json
from datetime import datetime
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description="Run inference and counting on RTSP stream")
parser.add_argument("--output", type=str, default="results", help="Folder to save results JSON")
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
RTSP_URL = f'rtsp://{CAM_USER}:{CAM_PASS}@{CAM_IP}:{CAM_PORT}/Streaming/Channels/{CAM_CHANNEL}'
cap = cv2.VideoCapture(RTSP_URL)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# LOAD MODEL
model = YOLO("models/best_mix.pt")  # model multi-class
names = model.names  # tên class

# RECORD VIDEO
# fourcc = cv2.VideoWriter_fourcc(*"mp4v")
# out = cv2.VideoWriter(
#     f"{current_dir}/results/videos/result_video.mp4", 
#     fourcc,
#     7,                  # FPS ghi
#     (640, 480)          
# )

# SHARED DATA
frame = None
processed_frame = None

lock = threading.Lock()
running = True

# THREAD 1: READ CAMERA
def read_frames():
    global frame
    while running:
        ret, f = cap.read()
        if not ret:
            continue

        with lock:
            frame = f


# THREAD 2: PROCESS
total_count = 0
class_counts = defaultdict(int)
counted_ids = set()
track_history = {}
track_class_history = defaultdict(list)  # {track_id: [class_name, ...]}
track_last_counted  = {}                 # {track_id: timestamp} — cooldown
line_y = 300

# Điều kiện chống đếm trùng
COOLDOWN_SEC  = 2.0   # giây tối thiểu giữa 2 lần đếm cùng track_id
COUNT_DIR     = "down"  # "down" = bút đi từ trên xuống (prev_y < line_y → curr_y >= line_y)
                        # "up"   = bút đi từ dưới lên   (prev_y > line_y → curr_y <= line_y)
                        # "both" = cả 2 chiều đều đếm
def process_frames():
    global frame, processed_frame, total_count

    while running:
        if frame is None:
            continue

        with lock:
            f = frame.copy()

        f = cv2.resize(f, (640, 480))

        start = time.time()

        # TRACKING
        results = model.track(f, conf = 0.6, tracker = "tracker_config.yaml",persist=True, verbose=False)
        r = results[0]

        if r.boxes is not None and r.boxes.id is not None:
            boxes = r.boxes.xyxy.cpu().numpy()
            ids = r.boxes.id.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy()

            confs = r.boxes.conf.cpu().numpy()

            for box, track_id, cls, conf in zip(boxes, ids, classes, confs):
                x1, y1, x2, y2 = box
                track_id = int(track_id)
                cls = int(cls)

                label = names[cls]

                center_y = (y1 + y2) / 2

                if track_id not in track_history:
                    track_history[track_id] = []

                track_history[track_id].append(center_y)
                track_history[track_id] = track_history[track_id][-2:]

                # Tích luỹ class history — chỉ lấy frame có confidence đủ cao
                if conf >= 0.4:
                    track_class_history[track_id].append(names[cls])

                # COUNTING
                if len(track_history[track_id]) == 2:
                    prev_y, curr_y = track_history[track_id]

                    # Xác định hướng di chuyển
                    going_down = prev_y < line_y and curr_y >= line_y
                    going_up   = prev_y > line_y and curr_y <= line_y

                    crossed = (
                        going_down if COUNT_DIR == "down" else
                        going_up   if COUNT_DIR == "up"   else
                        going_down or going_up  # "both"
                    )

                    if crossed and track_id not in counted_ids:
                        now = time.time()
                        last_t = track_last_counted.get(track_id, 0)

                        # Chỉ đếm nếu đã qua cooldown
                        if now - last_t >= COOLDOWN_SEC:
                            total_count += 1
                            counted_ids.add(track_id)
                            track_last_counted[track_id] = now

                            # Dùng mode thay vì class tại frame crossing
                            history = track_class_history[track_id]
                            class_name = Counter(history).most_common(1)[0][0] if history else names[cls]
                            class_counts[class_name] += 1

                # DRAW
                cv2.rectangle(f, (int(x1), int(y1)),
                              (int(x2), int(y2)), (0,255,0), 2)

                cv2.putText(f, f"ID:{track_id} {label}",
                            (int(x1), int(y1)-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0,255,0), 2)

        # line
        cv2.line(f, (0,line_y), (640,line_y), (0,0,255), 2)

        # count
        cv2.putText(f, f"Count: {total_count}", (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        # FPS
        fps = 1 / (time.time() - start)
        cv2.putText(f, f"FPS: {fps:.2f}", (30,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0), 2)

        y_offset = 120
        for i, (cls_name, cnt) in enumerate(class_counts.items()):
            cv2.putText(f, f"{cls_name}: {cnt}",
                        (30, y_offset + i*25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0,255,255), 2)
        processed_frame = f

# START THREADS
t1 = threading.Thread(target=read_frames)
t2 = threading.Thread(target=process_frames)

t1.start()
t2.start()

# DISPLAY
while True:
    if processed_frame is not None:
        cv2.imshow("Realtime", processed_frame)
        # out.write(processed_frame)
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        running = False
        break

t1.join()
t2.join()
cap.release()
# out.release()
cv2.destroyAllWindows()
result = {
    "total": total_count,
    "classes": dict(class_counts)
}
timestamp =  datetime.now().strftime("%Y-%m-%d %H:%M:%S")
if not Path(args.output).is_absolute():
    args.output = Path(current_dir) / args.output

with open(f"{args.output}/result_{timestamp}.json", "w") as f:
    json.dump(result, f, indent=2)

print(f"Saved result_{timestamp}.json")