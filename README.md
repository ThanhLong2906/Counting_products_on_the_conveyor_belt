# Đếm sản phẩm trên băng tải

## Features

- Đếm số lượng từng loại bút đi qua vùng xác định trên băng tải
- Hỗ trợ:
  - Video
  - Camera IP
- Lưu kết quả:
  - Số lượng từng loại sản phẩm
  - Log theo thời gian
![Đếm bút trên băng tải](detection.png)
---

## Tech Stack

- Python 3.12+
- YOLOv8n-seg (Ultralytics)
- Bytetrack
- OpenCV
- NumPy

---

## Project Structure

```
dem_sp_tren_bang_tai/
    ├── train.py
    ├── inference.py
    ├── .env
    ├── requirement.txt
    └── imgs/
    └── models/
    │   └── pretrained/
    │   │   ├── yolov8n-seg.pt
    │   ├── best.pt
    └── pretrained_test/
    │   └── video/
    │   └── results/
    │   ├── pretrained_test.py
    │   ├── video_saver.py
    └── dataset/
    │   └── images/
    │   │   └── train/
    │   │   └── val/
    │   └── labels/
    │   │   └── train/
    │   │   └── val/
    │   ├── data.yaml
    └── utils/
    │   ├── split_data.py
    │   ├── visualize_label.py
    │   ├── extract_camera_inf.py
    │   ├── extract_frames.py
```
---

## Installation

### 1. Tạo môi trường ảo (optional)

python -m venv venv  
source venv/bin/activate             

### 2. Cài đặt thư viện

pip install -r requirements.txt

---

### 3. Model

Tải model best.pt tại [đây](https://cloud.vnatechlab.com/index.php/f/133143) về thư mục ```models/```

---

## Usage

### 1. Chạy với video
```python pretrained_test/pretrained_test.py```

### 2. Chạy với camera IP
```python inference.py```

---

##  Parameters
- --CAM_USERNAME: username của camera  
- --CAM_PASSWORD: mật khẩu của camera  
- --CAM_IP: địa chỉ IP của camera  
- --CAM_PORT: cổng kết nối với camera   
- --CAM_CHANNEL: kênh của camera  

---

## Output

```
output/
├── result.txt  
├── log.csv  
└── output_video.mp4  
```
---

## Training (optional)
- Tải model pretrained tại [đây](https://cloud.vnatechlab.com/index.php/f/133144) về thư mục ```models/pretrained/```
- chạy ```python train.py```

---