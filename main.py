
import requests
import cv2

from fastapi import FastAPI, HTTPException

from vision_utils import (
    PHONE_URL,
    detect_objects,
    describe_image
)

app = FastAPI(title="AI Visual Assistant")


@app.get("/")
def home():
    return {"message": "AI Visual Assistant is running"}


@app.post("/capture")
def capture_image():

    try:
        # Get an image from the phone
        response = requests.get(
            PHONE_URL + "/shot.jpg",
            timeout=10
        )

        response.raise_for_status()

        # Save the image
        with open("captured.jpg", "wb") as file:
            file.write(response.content)

        # Read the image
        image = cv2.imread("captured.jpg")

        if image is None:
            raise Exception("Invalid image received")

        # Detect objects
        detections, annotated_image = detect_objects(image)

        # Save the image with bounding boxes
        cv2.imwrite("detected.jpg", annotated_image)

        # Generate scene description
        description = describe_image(
            "captured.jpg",
            detections
        )

        return {
            "detections": detections,
            "description": description,
            "annotated_image": "detected.jpg"
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
