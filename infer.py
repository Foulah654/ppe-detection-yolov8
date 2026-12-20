"""Inférence sur une image, une vidéo ou la webcam.

    python infer.py --source photo.jpg
    python infer.py --source chantier.mp4 --show
    python infer.py --source 0 --show          # webcam
"""
import argparse
from pathlib import Path
import cv2
from detector import PPEDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--weights", default="runs/ppe/weights/best.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=416)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()

    det = PPEDetector(args.weights, args.imgsz, args.conf, args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    src = args.source
    if Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(src)
        dets, summary = det.predict(frame)
        cv2.imwrite(str(out_dir / f"{Path(src).stem}_ppe.jpg"), det.draw(frame, dets, summary))
        print(summary["message"], f'({summary["n_violations"]} violation(s))')
        return

    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_dir / "result_ppe.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    alerts = frames = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets, summary = det.predict(frame)
        frames += 1
        alerts += summary["alert"]
        frame = det.draw(frame, dets, summary)
        writer.write(frame)
        if args.show:
            cv2.imshow("EPI - q pour quitter", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"{frames} frames, {alerts} avec alerte -> {out_dir / 'result_ppe.mp4'}")


if __name__ == "__main__":
    main()
