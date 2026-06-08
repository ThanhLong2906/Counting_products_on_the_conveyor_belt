
import cv2

def extract_camera_info(rtsp_url):
    cap = cv2.VideoCapture(rtsp_url)
    if not cap.isOpened():
        print("Không thể kết nối đến camera.")
        return

    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    codec = cap.get(cv2.CAP_PROP_FOURCC)

    print(f"Frame Width: {width}")
    print(f"Frame Height: {height}")
    print(f"FPS: {fps}")
    print(f"Codec: {codec}")

    cap.release()
