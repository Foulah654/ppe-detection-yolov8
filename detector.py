"""Chargement du modèle + prédiction + dessin, partagés par infer.py et api.py."""
import cv2
from ultralytics import YOLO
from ppe_logic import analyse, VIOLATION

GREEN, RED, BLUE = (60, 180, 75), (40, 40, 220), (200, 140, 40)


class PPEDetector:
    def __init__(self, weights="runs/ppe/weights/best.pt", imgsz=416, conf=0.4, device="cpu"):
        self.model = YOLO(weights)
        self.imgsz, self.conf, self.device = imgsz, conf, device

    def predict(self, frame):
        r = self.model.predict(frame, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        dets = []
        for b in r.boxes:
            dets.append({
                "label": self.model.names[int(b.cls)],
                "conf": round(float(b.conf), 3),
                "box": [round(v, 1) for v in b.xyxy[0].tolist()],
            })
        return dets, analyse(dets)

    @staticmethod
    def draw(frame, dets, summary):
        for d in dets:
            x1, y1, x2, y2 = map(int, d["box"])
            color = RED if d["label"] in VIOLATION else (BLUE if d["label"] == "person" else GREEN)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f'{d["label"]} {d["conf"]:.2f}', (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        banner = RED if summary["alert"] else GREEN
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), banner, -1)
        cv2.putText(frame, summary["message"], (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return frame
