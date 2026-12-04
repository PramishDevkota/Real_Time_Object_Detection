import cv2
from ultralytics import YOLO


PHONE_URL = "http://192.168.1.244:8080/video"

model = YOLO("yolo26n.pt")


def open_camera():
    cap = cv2.VideoCapture(PHONE_URL)

    if not cap.isOpened():
        print("Could not connect to phone camera")
        return None

    print("Phone camera connected")
    return cap


def close_camera(cap):
    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed")


def detect_objects(cap):
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Could not read frame")
            break

        results = model(frame, conf=0.5)

        annotated_frame = results[0].plot()

        cv2.imshow("YOLO Object Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


cap = open_camera()

if cap is not None:
    detect_objects(cap)
    close_camera(cap)