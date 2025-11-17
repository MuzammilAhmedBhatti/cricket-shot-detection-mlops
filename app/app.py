# app/app.py
import io
import os
from pathlib import Path
from typing import List
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
import numpy as np
import tensorflow as tf

MODEL_DIR = os.getenv("MODEL_DIR", "/models/saved_model")

app = FastAPI(title="Cricket Shot Detector")

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model on startup
model = None
class_names = []
img_size = (224, 224)

def load_model():
    global model, class_names
    if Path(MODEL_DIR).exists():
        model = tf.keras.models.load_model(MODEL_DIR)
        # try to get class names from training; image_dataset_from_directory stores class_names, but model doesn't keep it.
        # We'll accept that class order is alphabetical by folder unless you save class mapping separately.
        # Let's try to read classes from an optional file /models/classes.txt
        classes_file = Path("/models/classes.txt")
        if classes_file.exists():
            class_names = [x.strip() for x in classes_file.read_text().splitlines() if x.strip()]
        else:
            # fallback: ask user to maintain class file; otherwise guess from directories in /data (not available here)
            class_names = []
    else:
        print("Model directory not found:", MODEL_DIR)

@app.on_event("startup")
async def startup_event():
    load_model()

def preprocess_image_bytes(contents: bytes):
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img = img.resize(img_size)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/upload", response_class=HTMLResponse)
async def upload_page(request: Request):
    return templates.TemplateResponse("upload.html", {"request": request})

@app.post("/predict-ui", response_class=HTMLResponse)
async def predict_ui(request: Request, file: UploadFile = File(...)):
    contents = await file.read()
    if model is None:
        return templates.TemplateResponse("result.html", {"request": request, "error": "Model not loaded"})
    x = preprocess_image_bytes(contents)
    preds = model.predict(x)[0]
    idx = int(preds.argmax())
    confidence = float(preds[idx])
    label = class_names[idx] if class_names else str(idx)
    result = {"label": label, "confidence": f"{confidence:.4f}"}
    return templates.TemplateResponse("result.html", {"request": request, "result": result})

@app.post("/predict")
async def predict_api(file: UploadFile = File(...)):
    contents = await file.read()
    if model is None:
        return JSONResponse({"error": "Model not loaded"}, status_code=503)
    x = preprocess_image_bytes(contents)
    preds = model.predict(x)[0]
    idx = int(preds.argmax())
    confidence = float(preds[idx])
    label = class_names[idx] if class_names else str(idx)
    return {"label": label, "confidence": confidence, "classes": class_names}
