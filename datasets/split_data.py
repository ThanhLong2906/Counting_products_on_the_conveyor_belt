import random
import shutil
from pathlib import Path
import argparse

parser = argparse.ArgumentParser(description="Split dataset into train and val sets")
parser.add_argument("--dataset_folder", type=str, default="multi-class_dataset", help="Folder containing the original dataset with 'images' and 'labels' subfolders")
args = parser.parse_args()
# 1. Cấu hình đường dẫn
# Giả sử cấu trúc: dataset/images và dataset/labels
current_dir = Path(__file__).resolve().parent
dataset_path = Path(args.dataset_folder) if Path(args.dataset_folder).is_absolute() else current_dir / args.dataset_folder # Đường dẫn đến thư mục dataset gốc

images_dir = dataset_path / "images"
labels_dir = dataset_path / "labels"

# 2. Tạo cấu trúc thư mục con train/val
for folder in [images_dir, labels_dir]:
    (folder / "train").mkdir(parents=True, exist_ok=True)
    (folder / "val").mkdir(parents=True, exist_ok=True)

# 3. Lấy danh sách tên file (không bao gồm đuôi file)
image_extensions = {".jpg", ".jpeg", ".png"}
all_stems = [f.stem for f in images_dir.iterdir() if f.suffix.lower() in image_extensions]

# 4. Xáo trộn ngẫu nhiên
random.seed(42) # Giữ kết quả cố định mỗi lần chạy
random.shuffle(all_stems)

# 5. Tính toán tỉ lệ chia
split_idx = int(len(all_stems) * 0.9)
train_stems = all_stems[:split_idx]
val_stems = all_stems[split_idx:]

def move_files(stems, subset_name):
    count = 0
    for stem in stems:
        # Xử lý phần Ảnh
        # Tìm file ảnh thực tế
        img_file = next(images_dir.glob(f"{stem}.*"), None)
        if img_file and img_file.is_file():
            shutil.move(str(img_file), str(images_dir / subset_name / img_file.name))
        
        # Xử lý phần Nhãn (.txt)
        lbl_file = labels_dir / f"{stem}.txt"
        if lbl_file.exists():
            shutil.move(str(lbl_file), str(labels_dir / subset_name / lbl_file.name))
        
        count += 1
    return count

# 6. Thực hiện di chuyển
print(f"Đang bắt đầu chia dữ liệu...")
train_count = move_files(train_stems, "train")
val_count = move_files(val_stems, "val")

print(f"--- Hoàn tất! ---")
print(f"Tập TRAIN: {train_count} cặp (ảnh & nhãn)")
print(f"Tập VAL  : {val_count} cặp (ảnh & nhãn)")
print(f"Cấu trúc mới: {images_dir}/[train,val] và {labels_dir}/[train,val]")