
import cv2

from vision_utils import (
    PHONE_URL,
    detect_objects,
    describe_image
)

# Connect to the phone's video stream
camera = cv2.VideoCapture(PHONE_URL + "/video")

if not camera.isOpened():
    raise Exception("Could not connect to phone camera")

print("Camera started")
print("Press Q to quit")
print("Press D to describe the current frame")

while True:

    # Read one frame from the video
    success, frame = camera.read()

    if not success:
        print("Could not read video frame")
        break

    # Run YOLO detection
    detections, annotated_frame = detect_objects(frame)

    # Display the detection result
    cv2.imshow("Live Object Detection", annotated_frame)

    key = cv2.waitKey(1) & 0xFF

    # Generate a description of the current frame
    if key == ord("d"):

        cv2.imwrite("current_frame.jpg", frame)

        description = describe_image(
            "current_frame.jpg",
            detections
        )

        print("\nScene Description:")
        print(description)

    # Close the camera
    if key == ord("q"):
        break

# Release camera resources
camera.release()
cv2.destroyAllWindows()
