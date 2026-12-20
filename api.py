"""API FastAPI : POST une image, récupère les détections EPI + l'alerte.

    uvicorn api:app --host 0.0.0.0 --port 8000
    curl -F "file=@photo.jpg" http://localhost:8000/detect
Docs interactives : http://localhost:8000/docs
"""
import os
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response
from detector import PPEDetector

app = FastAPI(title="Détection d'EPI", version="1.0")
detector = PPEDetector(
    weights=os.getenv("PPE_MODEL", "runs/ppe/weights/best.pt"),
    conf=float(os.getenv("PPE_CONF", "0.4")),
    device=os.getenv("PPE_DEVICE", "cpu"),
)


async def _read(file: UploadFile):
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "Image illisible")
    return img


@app.get("/health")
def health():
    return {"status": "ok", "classes": list(detector.model.names.values())}


@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    dets, summary = detector.predict(await _read(file))
    return {"detections": dets, "summary": {k: v for k, v in summary.items() if k != "violations"},
            "violations": summary["violations"]}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    img = await _read(file)
    dets, summary = detector.predict(img)
    ok, buf = cv2.imencode(".jpg", detector.draw(img, dets, summary))
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"X-PPE-Alert": str(summary["alert"]).lower()})
