import os
from pathlib import Path
import yaml

REMAP = {0: 4, 1: 1, 2: 2, 3: 0, 4: 3}

def remap_labels(folder):
    label_dir = Path(folder)
    files = list(label_dir.rglob("*.txt"))
    print(f"Tìm thấy {len(files)} file trong {folder}")
    for fpath in files:
        lines = fpath.read_text().strip().splitlines()
        new_lines = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            new_id = REMAP.get(int(parts[0]), int(parts[0]))
            new_lines.append(f"{new_id} " + " ".join(parts[1:]))
        fpath.write_text("\n".join(new_lines) + "\n")
    print(f"Remap xong {folder}")

remap_labels("Counting_pens_on_conveyor_belt.v2i.yolov8/train/labels")
remap_labels("Counting_pens_on_conveyor_belt.v2i.yolov8/valid/labels")

# Fix data.yaml — sửa luôn Tl-05 → TL-05
with open("Counting_pens_on_conveyor_belt.v2i.yolov8/data.yaml", "r") as f:
    data = yaml.safe_load(f)

data["names"] = ["TL-08", "PM-04", "Pencil", "Tl-05", "Marker"]
data["nc"] = 5

with open("Counting_pens_on_conveyor_belt.v2i.yolov8/data.yaml", "w") as f:
    yaml.dump(data, f, allow_unicode=True, sort_keys=False)

print("data.yaml đã cập nhật:")
print(data["names"])