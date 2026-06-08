Báo cáo công việc ngày 6/6:
- Bài toán xác định chấu:
+ Tạo ảnh demo: tạo file config, chỉnh sửa độ sắc nét của các thông tin trên ảnh, thay đổi thông tin góc lệch. 
- Bài toán đếm vật thể trên băng tải:
+ thay đổi dùng segment mask thay vì bounding box, test trên 3 video kết quả không thay đổi so với bounding box -> sẽ test nhiều hơn với các trường hợp overlap. 
+ thu thập dữ liệu bằng camera điện thoại (độ phần giải 3024x4032) để test và chuẩn bị dữ liệu huấn luyện
Dự kiến công việc ngày 7/6:
- Tìm phương án xác định thứ tự chấu
- test các trường hợp overlap với segment mask, chuẩn bị dữ liệu huấn luyện cho model yolov8s-seg 
