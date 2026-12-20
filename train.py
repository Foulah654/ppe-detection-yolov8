"""Fine-tuning de YOLOv8-nano (CPU ou GPU) sur le dataset EPI."""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu", help="cpu, 0 (GPU), mps")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="ppe")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        device=args.device, workers=args.workers, project="runs", name=args.name,
        patience=15, exist_ok=True,
    )
    print("Meilleur modèle : runs/%s/weights/best.pt" % args.name)


if __name__ == "__main__":
    main()
