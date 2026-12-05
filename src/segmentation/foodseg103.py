"""FoodSeg103 -> YOLOv8-seg (ตามขั้นตอนของเล่มงานต้นแบบ: YOLOv8x-seg เทรนบน FoodSeg103)

ใช้ (Colab, GPU L4/A100):
  python -m src.segmentation.foodseg103 prepare --dest /content/foodseg103          # ดาวน์โหลด + แปลง (~1.3 GB, ไม่ต้องเก็บบน Drive)
  python -m src.segmentation.foodseg103 train --data /content/foodseg103/data.yaml   # checkpoint -> weights/yolo_foodseg103/train/
  python -m src.segmentation.foodseg103 train --resume                               # session หลุด: เทรนต่อจาก last.pt
  python -m src.segmentation.foodseg103 eval --method yolo_foodseg103 --n 300        # IoU อาหาร/พื้นหลัง บน validation

ข้อมูล: Hugging Face "EduardoPacheco/FoodSeg103" (train 4,983 / validation 2,135 ภาพ, label = semantic mask 0..103, 0 = พื้นหลัง)
แปลง: แต่ละ class -> connected components -> polygon (cv2.findContours) -> บรรทัด YOLO-seg "<class-1> x1 y1 x2 y2 ..." (0–1)
ภาพของ FoodSeg103 ไม่เกี่ยวกับภาพทดสอบของเรา จึงไม่มีการรั่วของข้อมูล test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HF_ID = "EduardoPacheco/FoodSeg103"
DEFAULT_PROJECT = "weights/yolo_foodseg103"


def mask_to_polygons(label: np.ndarray, min_px: int = 40, eps_frac: float = 0.002) -> list[tuple[int, list[float]]]:
    """semantic label (H, W) ค่า 0..C -> [(class_id - 1, [x1, y1, ...] normalized)] · ข้ามพื้นหลัง (0) และชิ้นเล็กกว่า min_px"""
    import cv2
    from scipy import ndimage

    H, W = label.shape
    out = []
    for c in sorted(int(x) for x in np.unique(label) if x != 0):
        comp, n = ndimage.label(label == c)
        for j in range(1, n + 1):
            m = (comp == j).astype(np.uint8)
            if int(m.sum()) < min_px:
                continue
            cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cs:
                continue
            cnt = max(cs, key=cv2.contourArea)
            cnt = cv2.approxPolyDP(cnt, eps_frac * cv2.arcLength(cnt, True), True).reshape(-1, 2)
            if len(cnt) < 3:
                continue
            xy = np.stack([cnt[:, 0] / W, cnt[:, 1] / H], axis=1).clip(0, 1).reshape(-1)
            out.append((c - 1, [round(float(v), 5) for v in xy]))
    return out


def class_names() -> list[str]:
    """ชื่อ 103 class จาก id2label.json ของ dataset (ไม่มีอินเทอร์เน็ต -> c1..c103)"""
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(HF_ID, "id2label.json", repo_type="dataset")
        d = {int(k): v for k, v in json.loads(Path(p).read_text(encoding="utf-8")).items()}
        return [d[i] for i in range(1, 104)]
    except Exception:
        return [f"c{i}" for i in range(1, 104)]


def prepare(dest: str | Path, splits=("train", "validation"), limit: int | None = None) -> Path:
    """ดาวน์โหลด + แปลงเป็นโครงสร้าง YOLO: dest/images/{train,val}/*.jpg, dest/labels/{train,val}/*.txt, dest/data.yaml"""
    from datasets import load_dataset

    dest = Path(dest)
    for split in splits:
        ds = load_dataset(HF_ID, split=split)
        sub = "val" if split == "validation" else "train"
        (dest / "images" / sub).mkdir(parents=True, exist_ok=True)
        (dest / "labels" / sub).mkdir(parents=True, exist_ok=True)
        n = len(ds) if limit is None else min(limit, len(ds))
        for i in range(n):
            ex = ds[i]
            stem = f"{sub}_{int(ex.get('id', i)):05d}"
            ip, lp = dest / "images" / sub / f"{stem}.jpg", dest / "labels" / sub / f"{stem}.txt"
            if ip.exists() and lp.exists():
                continue
            ex["image"].convert("RGB").save(ip, quality=95)
            polys = mask_to_polygons(np.array(ex["label"]))
            lp.write_text("\n".join(f"{c} " + " ".join(map(str, xy)) for c, xy in polys), encoding="utf-8")
            if (i + 1) % 500 == 0 or i + 1 == n:
                print(f"\r  {split}: {i + 1}/{n}", end="", flush=True)
        print()
    names = class_names()
    (dest / "data.yaml").write_text(
        f"path: {dest.resolve()}\ntrain: images/train\nval: images/val\nnames:\n"
        + "".join(f"  {i}: {json.dumps(n, ensure_ascii=False)}\n" for i, n in enumerate(names)), encoding="utf-8")
    print(f"เขียน {dest / 'data.yaml'}")
    return dest / "data.yaml"


def train(data_yaml: str | None, tcfg: dict, project: str = DEFAULT_PROJECT, resume: bool = False, seed: int = 42):
    """เทรน YOLOv8x-seg · checkpoint ทุก epoch อยู่ที่ <project>/train/weights/last.pt (บน Drive) -> resume ได้"""
    from ultralytics import YOLO

    last = Path(project) / "train" / "weights" / "last.pt"
    if resume:
        if not last.exists():
            raise SystemExit(f"ไม่พบ {last} — ยังไม่เคยเทรน")
        return YOLO(str(last)).train(resume=True)
    if not data_yaml:
        raise SystemExit("ต้องระบุ --data")
    return YOLO(tcfg.get("model", "yolov8x-seg.pt")).train(
        data=str(data_yaml), epochs=int(tcfg.get("epochs", 50)), imgsz=int(tcfg.get("imgsz", 640)),
        batch=int(tcfg.get("batch", 8)), patience=int(tcfg.get("patience", 15)), workers=int(tcfg.get("workers", 4)),
        single_cls=bool(tcfg.get("single_cls", False)), project=str(project), name="train", exist_ok=True, seed=seed,
        deterministic=True, plots=True, save_period=-1)


def train_state(project: str = DEFAULT_PROJECT) -> dict:
    """none = ยังไม่เคยเทรน · partial = ค้างกลางทาง (resume) · done = เทรนจบแล้ว (ultralytics ตั้ง epoch = -1 ตอนจบ)"""
    w = Path(project) / "train" / "weights"
    last, best = w / "last.pt", w / "best.pt"
    if not last.exists():
        return {"state": "done" if best.exists() else "none", "best": best.exists()}
    import torch

    ck = torch.load(last, map_location="cpu", weights_only=False)
    ep = int(ck.get("epoch", -1)) if isinstance(ck, dict) else -1
    out = {"state": "done" if ep == -1 else "partial", "epoch": ep, "best": best.exists()}
    res = Path(project) / "train" / "results.csv"
    if res.exists():
        import pandas as pd
        r = pd.read_csv(res)
        r.columns = [c.strip() for c in r.columns]
        out["epochs_logged"] = len(r)
        for c in ("metrics/mAP50(M)", "metrics/mAP50-95(M)"):
            if c in r:
                out[c] = round(float(r[c].iloc[-1]), 4)
    return out


def binary_iou(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """(IoU, F1) ของ อาหาร (True) เทียบพื้นหลัง"""
    p, t = pred.astype(bool), true.astype(bool)
    inter, union = (p & t).sum(), (p | t).sum()
    iou = float(inter / union) if union else 1.0
    f1 = float(2 * inter / (p.sum() + t.sum())) if (p.sum() + t.sum()) else 1.0
    return iou, f1


def eval_binary(segmenter, n: int = 300, seed: int = 42, clean: dict | None = None) -> dict:
    """IoU อาหาร/พื้นหลัง บน FoodSeg103 validation (สุ่ม n ภาพ seed คงที่) — ใช้เทียบวิธีตัดภาพขนมด้วยข้อมูลภายนอก ไม่ใช่ข้อมูลทดสอบ"""
    from datasets import load_dataset

    from .masks import clean_mask

    ds = load_dataset(HF_ID, split="validation")
    idx = np.random.default_rng(seed).choice(len(ds), size=min(n, len(ds)), replace=False)
    ious, f1s = [], []
    for k, i in enumerate(sorted(int(x) for x in idx)):
        ex = ds[i]
        m, _ = segmenter.mask(ex["image"])
        if clean:
            m = clean_mask(m, clean.get("min_component", 0.0), clean.get("fill_holes", False))
        a, b = binary_iou(m, np.array(ex["label"]) > 0)
        ious.append(a)
        f1s.append(b)
        print(f"\r  {k + 1}/{len(idx)}", end="", flush=True)
    print()
    return {"n": len(ious), "iou_mean": float(np.mean(ious)), "iou_median": float(np.median(ious)), "f1_mean": float(np.mean(f1s))}


def main(argv=None):
    from ..data.common import load_cfg
    from .masks import seg_cfg, seg_kind_cfg

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--dest", default="/content/foodseg103")
    p.add_argument("--limit", type=int, default=None)
    t = sub.add_parser("train")
    t.add_argument("--data", default=None)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--project", default=DEFAULT_PROJECT)
    e = sub.add_parser("eval")
    e.add_argument("--method", default="yolo_foodseg103", choices=["yolo_foodseg103", "sam3"])
    e.add_argument("--n", type=int, default=300)
    for x in (p, t, e):
        x.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    cfg = load_cfg(a.config)
    if a.cmd == "prepare":
        prepare(a.dest, limit=a.limit)
    elif a.cmd == "train":
        train(a.data, seg_cfg(cfg)["yolo_train"], a.project, a.resume, int(cfg.get("seed", 42)))
    else:
        from .backends import make_segmenter
        k = seg_kind_cfg(cfg, "dessert", a.method)
        print(json.dumps(eval_binary(make_segmenter(k), a.n, clean=k), indent=2))


if __name__ == "__main__":
    main()
