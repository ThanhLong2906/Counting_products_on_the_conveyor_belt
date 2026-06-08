import cv2
import os
import glob
from pathlib import Path
import argparse
from PIL import Image
import imagehash

parser = argparse.ArgumentParser(description="Extract frames from videos at regular intervals")
parser.add_argument("--input_folder", type=str, default="video_extracting", help="Folder containing input videos")
parser.add_argument("--output_folder", type=str, default="images", help="Folder to save extracted images")
parser.add_argument("--start_frame", type=int, default=1, help="Starting sequence number for naming") # Thay đổi mặc định thành 1
args = parser.parse_args()

# Cấu hình đường dẫn
current_dir = Path(__file__).resolve().parent
input_folder = Path(args.input_folder) if Path(args.input_folder).is_absolute() else current_dir / args.input_folder
output_folder = Path(args.output_folder) if Path(args.output_folder).is_absolute() else current_dir / args.output_folder

os.makedirs(output_folder, exist_ok=True)
video_files = glob.glob(os.path.join(input_folder, '*.mp4'))

# Biến lưu trữ mã hash của frame vừa lưu gần nhất
last_frame_hash = None
# Ngưỡng sai khác (Hamming Distance). 0 là giống hệt, 4-8 là rất giống.
hash_threshold = 5

# Biến đếm số thứ tự file sẽ lưu (tên file)
current_file_idx = args.start_frame 
# Biến đếm tổng số frame đã đọc từ video (để tính interval)
total_frames_read = 0
saved_count = 0

def is_blurry(frame, threshold=100):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    return lap < threshold

for video_file in video_files:
    print(f"Đang xử lý: {video_file}")
    cap = cv2.VideoCapture(video_file)
    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = max(1, int(fps / 2)) # Đảm bảo interval ít nhất là 1
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break 

        # Kiểm tra xem frame này có nằm trong khoảng interval cần trích xuất không
        if total_frames_read % interval == 0:
            frame_resized = cv2.resize(frame, (640, 480))

            # Bộ lọc mờ
            if not is_blurry(frame_resized):
                # Chuyển từ OpenCV (BGR) sang PIL Image để ImageHash xử lý
                pil_img = Image.fromarray(cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB))
                current_hash = imagehash.dhash(pil_img)

                # Bước 3: So sánh với frame trước đó
                is_duplicate = False
                if last_frame_hash is not None:
                    # Tính khoảng cách Hamming giữa 2 mã hash
                    if (current_hash - last_frame_hash) <= hash_threshold:
                        is_duplicate = True

                if not is_duplicate:
                    filename = f"frame_{current_file_idx:06d}.jpg"
                    cv2.imwrite(os.path.join(output_folder, filename), frame_resized)
                    
                    # Cập nhật thông tin cho lần so sánh tiếp theo
                    last_frame_hash = current_hash
                    saved_count += 1
                    current_file_idx += 1
        
        total_frames_read += 1
    cap.release()

print(f"--- Hoàn thành ---")
print(f"Tổng số frame đã duyệt qua: {total_frames_read}")
print(f"Tổng số frame thực tế đã lưu: {saved_count}")
print(f"File cuối cùng được lưu là: frame_{(current_file_idx - 1):06d}.jpg")