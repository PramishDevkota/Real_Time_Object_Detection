
import requests
import cv2

from vision_utils import (
    PHONE_URL,
    detect_objects,
    describe_image
)

# Capture one image from the phone
response = requests.get(
    PHONE_URL + "/shot.jpg",
    timeout=10
)

response.raise_for_status()

# Save the captured image
with open("captured.jpg", "wb") as file:
    file.write(response.content)

# Read the image using OpenCV
image = cv2.imread("captured.jpg")

if image is None:
    raise Exception("Could not read the captured image")

# Detect objects
detections, annotated_image = detect_objects(image)

print("\nDetected Objects:")

for item in detections:
    print(item)

# Generate an image description
description = describe_image("captured.jpg", detections)

print("\nImage Description:")
print(description)

# Display the image with bounding boxes
cv2.imshow("Object Detection", annotated_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
