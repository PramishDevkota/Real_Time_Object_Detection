import cv2
import requests
import numpy as np
import torch
import soundfile as sf
from omnivoice import OmniVoice
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText


PHONE_IP = "http://192.168.1.244:8080"
MODEL_NAME = "HuggingFaceTB/SmolVLM-Instruct"


# -------------------------
# Load SmolVLM
# -------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

print("device:", device)
print("Loading SmolVLM...")

processor = AutoProcessor.from_pretrained(
    MODEL_NAME
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

print("SmolVLM loaded.")


# -------------------------
# Load OmniVoice
# -------------------------

print("Loading OmniVoice...")

voice_model = OmniVoice.from_pretrained(
    "k2-fsa/OmniVoice",
    device_map="cpu",
    dtype=torch.float32
)

print("OmniVoice loaded.")


# -------------------------
# Capture image
# -------------------------

def capture_image():

    url = f"{PHONE_IP}/shot.jpg"

    response = requests.get(url)

    if response.status_code != 200:
        print("Could not capture image")
        return None

    image_array = np.frombuffer(
        response.content,
        np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    return image


# -------------------------
# SmolVLM
# -------------------------

def analyze_image(image):

    # Resize image for CPU inference
    image = cv2.resize(
        image,
        (640, 480)
    )

    # OpenCV BGR → RGB
    image_rgb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # NumPy → PIL
    image_pil = Image.fromarray(
        image_rgb
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image"
                },
                {
                    "type": "text",
                    "text": (
                        "Describe what you can see in this image. "
                        "Identify the main objects, their colors, "
                        "their positions, and briefly describe the scene. "
                        "Only describe things that are actually visible."
                    )
                }
            ]
        }
    ]

    prompt = processor.apply_chat_template(
        messages,
        add_generation_prompt=True
    )

    inputs = processor(
        text=prompt,
        images=[image_pil],
        return_tensors="pt"
    ).to(device)

    # Generate response
    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_new_tokens=50
        )

    # Get only newly generated tokens
    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[
        :,
        input_length:
    ]

    response = processor.batch_decode(
        generated_tokens,
        skip_special_tokens=True
    )[0].strip()

    return response


# -------------------------
# OmniVoice
# -------------------------

def speak(text):

    audio = voice_model.generate(
        text=text,
        ref_audio="ref.wav",
        ref_text="YOUR REFERENCE AUDIO TRANSCRIPTION",
    )

    sf.write(
        "response.wav",
        audio[0],
        24000
    )

    print("Speech saved to response.wav")


# -------------------------
# Main
# -------------------------

image = capture_image()

if image is not None:

    print("Image captured.")

    # Save image for debugging
    cv2.imwrite(
        "captured.jpg",
        image
    )

    # SmolVLM
    print("Analyzing image...")

    response = analyze_image(image)

    print("\nSmolVLM:")
    print(response)

    # OmniVoice
    print("\nGenerating speech...")

    speak(response)

    # Show image
    cv2.imshow(
        "Camera Image",
        image
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()