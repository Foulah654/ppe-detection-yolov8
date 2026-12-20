"""Convertit le Hard Hat Workers Dataset (Pascal VOC XML) au format YOLO + split train/val/test.

Usage :
    python prepare_dataset.py --src data/raw --out data/yolo
où data/raw contient les dossiers `images/` et `annotations/` (Kaggle : andrewmvd/hard-hat-detection).
Les classes sont découvertes automatiquement dans les XML (helmet / head / person pour ce dataset).
"""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMG_EXT = (".png", ".jpg", ".jpeg")


def parse_xml(path):
    root = ET.parse(path).getroot()
    size = root.find("size")
    w, h = float(size.findtext("width")), float(size.findtext("height"))
    objs = []
    for o in root.findall("object"):
        name = o.findtext("name").strip().lower()
        b = o.find("bndbox")
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        objs.append((name, x1, y1, x2, y2))
    return w, h, objs


def to_yolo(box, w, h):
    x1, y1, x2, y2 = box
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None
    return ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/raw")
    ap.add_argument("--out", default="data/yolo")
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--classes", nargs="*", help="ordre des classes (sinon auto, trié)")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    img_dir, ann_dir = src / "images", src / "annotations"
    xmls = sorted(ann_dir.glob("*.xml"))
    if not xmls:
        raise SystemExit(f"Aucune annotation XML dans {ann_dir}")

    parsed = {}
    names = set()
    for x in xmls:
        w, h, objs = parse_xml(x)
        parsed[x.stem] = (w, h, objs)
        names.update(o[0] for o in objs)
    classes = args.classes or sorted(names)
    cid = {c: i for i, c in enumerate(classes)}
    print("Classes :", classes)

    stems = sorted(parsed)
    random.Random(args.seed).shuffle(stems)
    n = len(stems)
    n_test, n_val = int(n * args.test), int(n * args.val)
    splits = {"test": stems[:n_test], "val": stems[n_test:n_test + n_val], "train": stems[n_test + n_val:]}

    for split, items in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        kept = 0
        for stem in items:
            img = next((img_dir / f"{stem}{e}" for e in IMG_EXT if (img_dir / f"{stem}{e}").exists()), None)
            if img is None:
                continue
            w, h, objs = parsed[stem]
            lines = []
            for name, *box in objs:
                if name not in cid:
                    continue
                yb = to_yolo(box, w, h)
                if yb:
                    lines.append(f"{cid[name]} " + " ".join(f"{v:.6f}" for v in yb))
            shutil.copy2(img, out / "images" / split / img.name)
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
            kept += 1
        print(f"{split:5s}: {kept} images")

    yaml = [f"path: {out.resolve()}", "train: images/train", "val: images/val", "test: images/test", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(classes)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    print("data.yaml ->", out / "data.yaml")


if __name__ == "__main__":
    main()
