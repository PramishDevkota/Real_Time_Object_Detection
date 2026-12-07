
import torch
from ultralytics import YOLO
from transformers import AutoProcessor, AutoModelForImageTextToText

# Camera and model settings
PHONE_URL = "http://100.64.241.3:8080"

YOLO_MODEL = "yolo26n.pt"
VLM_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"


# Load YOLO
yolo = YOLO(YOLO_MODEL)

# Load SmolVLM on CPU
processor = AutoProcessor.from_pretrained(VLM_MODEL)

vlm = AutoModelForImageTextToText.from_pretrained(
    VLM_MODEL,
    dtype=torch.float32
).to("cpu")


def detect_objects(image):
    # Run YOLO on the image
    results = yolo(image)

    detections = []

    # Read each detected object
    for box in results[0].boxes:
        class_id = int(box.cls[0])
        object_name = yolo.names[class_id]
        confidence = float(box.conf[0])

        detections.append({
            "object": object_name,
            "confidence": round(confidence, 2)
        })

    # Return object details and annotated image
    annotated_image = results[0].plot()

    return detections, annotated_image


def describe_image(image_path, detections):
    # Convert detected objects into text
    object_text = ", ".join(
        item["object"] for item in detections
    )

    if not object_text:
        object_text = "No objects detected by YOLO."

    # Give the image and detection information to SmolVLM
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "path": image_path
                },
                {
                    "type": "text",
                    "text": (
                        "Describe this image in simple language. "
                        "YOLO detected these objects: "
                        + object_text
                    )
                }
            ]
        }
    ]

    # Prepare the model input
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to("cpu")

    # Generate the description
    with torch.no_grad():
        output = vlm.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    # Remove the input tokens from the output
    input_length = inputs["input_ids"].shape[1]
    new_tokens = output[:, input_length:]

    description = processor.batch_decode(
        new_tokens,
        skip_special_tokens=True
    )[0]

    return description.strip()
