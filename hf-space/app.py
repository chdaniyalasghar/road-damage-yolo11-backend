"""
Road Damage Detection API (FastAPI + Ultralytics YOLO11)
Paper: Capacity, Efficiency and Robustness of YOLO11 Variants for Multinational Road Damage Detection
Classes: 0=D00 Longitudinal crack, 1=D10 Transverse crack, 2=D20 Alligator crack, 3=D40 Pothole

Deploy: Hugging Face Space (SDK Docker) OR Render.com free Web Service.
Put trained weights in models/:
  models/yolo11n-road.pt
  models/yolo11s-road.pt
Fallback (demo only): yolo11n.pt from Ultralytics — will NOT detect D00-D40 correctly.
Port: uses $PORT if set (Render), else 7860 (HF Space).
"""
import base64, io, os, time
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
MODELS = {}
DEFAULTS = {"yolo11n": "models/yolo11n-road.pt", "yolo11s": "models/yolo11s-road.pt"}

app = FastAPI(title="Road Damage Detection — YOLO11")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def load_model(name: str):
    if name in MODELS:
        return MODELS[name]
    from ultralytics import YOLO
    path = DEFAULTS[name]
    if not os.path.exists(path):
        # Demo fallback — download COCO pretrained. Do NOT use for paper results.
        path = "yolo11n.pt"
    MODELS[name] = YOLO(path)
    return MODELS[name]

@app.get("/health")
def health():
    return {"status": "ok", "models": list(DEFAULTS.keys()),
            "weights_present": {k: os.path.exists(v) for k, v in DEFAULTS.items()}}

@app.post("/predict")
async def predict(file: UploadFile = File(...), model: str = Form("yolo11n"), conf: float = Form(0.25)):
    if model not in DEFAULTS:
        return JSONResponse({"error": "model must be yolo11n or yolo11s"}, status_code=400)
    yolo = load_model(model)
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        return JSONResponse({"error": "Could not read this image. Please upload a JPG or PNG photo (HEIC photos from iPhone are converted to JPG by the website before upload)."}, status_code=400)
    t0 = time.time()
    results = yolo.predict(image, conf=conf, imgsz=640, verbose=False)
    inference_ms = (time.time() - t0) * 1000
    r = results[0]
    detections = []
    if r.boxes is not None:
        for box in r.boxes:
            cls = int(box.cls[0])
            detections.append({
                "class": CLASS_NAMES[cls] if cls < len(CLASS_NAMES) else str(cls),
                "confidence": float(box.conf[0]),
                "bbox": [float(x) for x in box.xyxy[0].tolist()],
            })
    annotated = r.plot()  # BGR numpy array
    pil = Image.fromarray(annotated[:, :, ::-1])
    buf = io.BytesIO(); pil.save(buf, format="JPEG", quality=90)
    return {"model": model, "inference_ms": inference_ms, "detections": detections,
            "image": base64.b64encode(buf.getvalue()).decode()}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
