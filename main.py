from fastapi import FastAPI, UploadFile, File
from ultralytics import YOLO
from PIL import Image
import io

app = FastAPI()

model = YOLO("yolo11n.pt")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_data = await file.read()

    image = Image.open(io.BytesIO(image_data))

    results = model(image, conf=0.5)

    detections = []

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
           
   
            confidence = float(box.conf[0])
            
            coordinates = box.xyxy[0].tolist()
           

            detections.append({
                "class": model.names[class_id],
                "confidence": confidence,
                "box": coordinates
            })

    return {"detections": detections}