# AI Visual Assistant (YOLO + SmolVLM)

A real-time multimodal visual assistant that streams video from a smartphone IP camera, performs live **YOLO** object detection, and uses **SmolVLM-256M** to generate natural-language scene descriptions—accessible both locally via OpenCV and remotely through a **FastAPI** REST endpoint.

---

## Features

- **Real-Time Object Detection:** Streams live video from a phone camera and draws bounding boxes, class labels, and confidence scores using YOLO.
- **Grounded Scene Descriptions:** Combines raw image input with YOLO's detected object list to prompt `SmolVLM-256M-Instruct` for accurate, low-hallucination descriptions on CPU.
- **Interactive Desktop Mode:** Press `D` during a live OpenCV stream to describe the current frame on demand, or `Q` to quit.
- **Single-Shot Snapshot Mode:** Capture, annotate, and describe a single still frame directly from the phone camera.
- **REST API Service:** Exposes a FastAPI `/capture` endpoint that returns detected objects, confidence scores, scene descriptions, and annotated image paths as JSON.

---

## Project Structure

```text
├── vision_utils.py    # Core YOLO object detection & SmolVLM inference helpers
├── opencv.py          # Live OpenCV camera stream with on-demand frame description
├── imagecaptured.py   # Single-shot snapshot capture, detection, and description
├── main.py            # FastAPI server exposing GET / and POST /capture endpoints
├── .gitignore         # Excludes virtual environments, model weights, and captures
└── README.md          # Project documentation
```

---

## Tech Stack

- **Object Detection:** Ultralytics YOLO (`yolo26n.pt`)
- **Vision-Language Model:** Hugging Face Transformers (`HuggingFaceTB/SmolVLM-256M-Instruct`)
- **Deep Learning Runtime:** PyTorch (CPU inference)
- **Computer Vision & HTTP:** OpenCV (`cv2`), Requests
- **API Framework:** FastAPI & Uvicorn

---

## Setup & Installation

### 1. Clone the Repository
```bash
git clone <https://github.com/PramishDevkota Real_Time_Object_Detection.git>
cd <yolo>
```

### 2. Create and Activate a Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install torch ultralytics transformers opencv-python requests fastapi uvicorn pillow
```

### 4. Configure Your Phone Camera
1. Install an IP camera app on your smartphone (such as **IP Webcam** on Android) and start the server.
2. Ensure your phone and computer are on the same network (or connected via Tailscale).
3. Update `PHONE_URL` in `vision_utils.py` with your phone's IP address and port:
   ```python
   PHONE_URL = "http://<YOUR_PHONE_IP>:8080"
   ```

---

## Usage

### Mode 1: Live Video Stream (OpenCV)
Run real-time object detection with interactive keyboard controls:
```bash
python opencv.py
```
- Press **`D`** to capture the current frame and print a SmolVLM scene description in the terminal.
- Press **`Q`** to close the stream and exit.

### Mode 2: Single-Shot Image Capture
Fetch a single photo (`/shot.jpg`), display bounding boxes, and print its description:
```bash
python imagecaptured.py
```

### Mode 3: FastAPI REST Server
Start the API server:
```bash
uvicorn main:app --reload
```
- **Health Check:** `GET http://127.0.0`
- **Capture & Describe:** `POST http://127.0.0`
- **Interactive API Docs:** Open `http://127.0.0` in your browser to test the `/capture` endpoint with one click.

#### Example `/capture` JSON Response
```json
{
  "detections": [
    {
      "object": "person",
      "confidence": 0.92
    },
    {
      "object": "laptop",
      "confidence": 0.88
    }
  ],
  "description": "A person is sitting at a desk using a laptop.",
  "annotated_image": "detected.jpg"
}
```

---

## Future Improvements

- Process images in memory instead of writing temporary `.jpg` files to disk to support concurrent API requests safely.
- Add multi-threaded frame grabbing in OpenCV to minimize network stream latency.
- Optional GPU (`cuda`) acceleration for higher frame rates and larger VLM variants.
