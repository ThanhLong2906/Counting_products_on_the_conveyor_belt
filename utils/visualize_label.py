import cv2
import numpy as np

def visualize_yolo_segmentation(img_path, txt_path):
    # 1. Tải ảnh và lấy kích thước
    img = cv2.imread(img_path)
    if img is None:
        print("Không thể mở ảnh.")
        return
    h, w, _ = img.shape

    # 2. Đọc file label
    with open(txt_path, 'r') as f:
        lines = f.readlines()

    # Tạo một lớp phủ (overlay) để vẽ vùng màu trong suốt
    overlay = img.copy()

    for line in lines:
        parts = line.strip().split()
        if not parts: continue
        
        # Class ID (0 = pen) và danh sách tọa độ
        class_id = parts[0]
        # Chuyển đổi tọa độ từ normalized sang pixel
        coords = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
        coords[:, 0] *= w  # x * width
        coords[:, 1] *= h  # y * height
        pts = coords.astype(np.int32)

        # 3. Vẽ vùng Segmentation (Màu xanh lá mờ)
        cv2.fillPoly(overlay, [pts], color=(0, 255, 0))
        
        # 4. Vẽ đường viền cho sắc nét
        cv2.polylines(img, [pts], isClosed=True, color=(0, 255, 100), thickness=2)

        # 5. Vẽ nhãn "pen" tại điểm cao nhất của vật thể
        label = "pen"
        top_point = pts[np.argmin(pts[:, 1])] # Lấy tọa độ y nhỏ nhất
        
        # Vẽ nền cho chữ (background rectangle)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (top_point[0], top_point[1] - th - 5), 
                      (top_point[0] + tw, top_point[1]), (0, 255, 100), -1)
        # Vẽ chữ
        cv2.putText(img, label, (top_point[0], top_point[1] - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 6. Hòa trộn lớp phủ vào ảnh gốc (tạo hiệu ứng trong suốt 40%)
    alpha = 0.4
    result = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    # Hiển thị và lưu kết quả
    cv2.imshow("Bao cao Segmentation", result)
    cv2.imwrite("result_presentation.jpg", result)
    print("Đã lưu ảnh kết quả: result_presentation.jpg")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Chạy thử
visualize_yolo_segmentation('dataset/images/train/frame_00000.jpg', 'dataset/labels/train/frame_00000.txt')