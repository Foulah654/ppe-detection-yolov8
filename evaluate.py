"""Évalue le modèle sur le split test : mAP, précision, rappel par classe + matrice de confusion."""
import argparse
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/ppe/weights/best.pt")
    ap.add_argument("--data", default="data/yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    m = YOLO(args.weights)
    r = m.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
              plots=True, project="runs", name="eval", exist_ok=True)
    print(f"\nmAP@0.5      : {r.box.map50:.3f}")
    print(f"mAP@0.5:0.95 : {r.box.map:.3f}")
    print(f"Précision    : {r.box.mp:.3f}")
    print(f"Rappel       : {r.box.mr:.3f}")
    print("\nPar classe (P, R, mAP50, mAP50-95) :")
    for i, name in m.names.items():
        p, rc, a50, a = r.box.class_result(i)
        print(f"  {name:10s} P={p:.3f} R={rc:.3f} mAP50={a50:.3f} mAP={a:.3f}")
    print("\nCourbes et matrice de confusion : runs/eval/")


if __name__ == "__main__":
    main()
