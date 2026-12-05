"""ทำความสะอาด mask, วางวัตถุบนพื้นขาว และกติกา fallback — ฟังก์ชันล้วน ไม่ใช้ GPU (ทดสอบได้ใน pytest)

กติกาที่กำหนดไว้ก่อนดูผล (แก้ได้ใน config.yaml หัวข้อ segmentation ก่อน freeze เท่านั้น):
  - mask = union ของทุก instance ที่ผ่านเกณฑ์ความมั่นใจ (ขนมหลายชิ้น / กล่องหลายใบ อยู่ครบ)
  - ตัดชิ้นเล็กกว่า min_component ของพื้นที่ภาพทิ้ง · เติมรูใน mask เฉพาะที่ตั้ง fill_holes (กล่อง: หน้าต่างกล่องเป็นส่วนของกล่อง)
  - fallback: ไม่พบวัตถุ หรือพื้นที่ < min_area -> ใช้ภาพดิบ (status = fallback_*) และนับจำนวนรายงาน
  - ภาพผลลัพธ์ = วัตถุบนพื้นขาว ขนาดเท่าภาพเดิม (crop: false) — เปลี่ยนแค่พื้นหลัง ไม่ซูม เพื่อให้ปัจจัยเดียวที่เปลี่ยนคือ "มีพื้นหลังไหม"
"""
from __future__ import annotations

import copy

import numpy as np

SEG_DEFAULTS: dict = {
    "dir": "segmentation",                       # ใต้ data/processed/
    "composite": {"bg": [255, 255, 255], "crop": False, "margin": 0.06, "feather": 1.0},
    "fallback": {"min_area": 0.02},
    "dessert": {"method": "yolo_foodseg103", "min_component": 0.01, "fill_holes": False},
    "box": {"method": "sam3", "min_component": 0.005, "fill_holes": True},
    "yolo_foodseg103": {"weights": "weights/yolo_foodseg103/train/weights/best.pt", "conf": 0.25, "imgsz": 640},
    "sam3": {"checkpoint": "facebook/sam3", "threshold": 0.5, "mask_threshold": 0.5,
             "prompts": {"dessert": ["dessert", "food"], "box": ["box", "paper bag"]}},
    "yolo_train": {"model": "yolov8x-seg.pt", "epochs": 50, "imgsz": 640, "batch": 8, "patience": 15,
                   "single_cls": False, "workers": 4},
}
KINDS = ("dessert", "box")
METHODS = ("yolo_foodseg103", "sam3")


def _merge(base: dict, upd: dict | None) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def seg_cfg(base_cfg: dict) -> dict:
    """SEG_DEFAULTS <- config.yaml: segmentation"""
    return _merge(SEG_DEFAULTS, (base_cfg or {}).get("segmentation"))


def seg_kind_cfg(base_cfg: dict, kind: str, method: str | None = None) -> dict:
    """ค่าตั้งทั้งหมดที่มีผลต่อภาพของ kind (dessert/box) ด้วยวิธี method — ใช้เป็น params.json ของชุดภาพ"""
    if kind not in KINDS:
        raise ValueError(f"kind ต้องเป็น {KINDS}")
    s = seg_cfg(base_cfg)
    method = method or s[kind]["method"]
    if method not in METHODS:
        raise ValueError(f"segmentation method ต้องเป็น {METHODS} (ได้ {method})")
    m = copy.deepcopy(s[method])
    if method == "sam3":
        m["prompts"] = list(m["prompts"][kind])
    return {"kind": kind, "method": method, "model": m, "min_component": float(s[kind]["min_component"]),
            "fill_holes": bool(s[kind]["fill_holes"]), "composite": s["composite"], "fallback": s["fallback"]}


# ---------------------------------------------------------------- mask


def clean_mask(mask: np.ndarray, min_component: float = 0.01, fill_holes: bool = False) -> np.ndarray:
    """ตัดชิ้นที่เล็กกว่า min_component (สัดส่วนพื้นที่ภาพ) ทิ้ง แล้วเติมรู (ถ้าตั้งไว้)"""
    from scipy import ndimage

    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m
    lab, n = ndimage.label(m)
    if n > 1 or min_component > 0:
        sizes = ndimage.sum(m, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes >= min_component * m.size
        if not keep.any():                              # ทุกชิ้นเล็ก -> เก็บชิ้นที่ใหญ่สุดไว้ (ให้ min_area ตัดสิน)
            keep[1 + int(np.argmax(sizes))] = True
        m = keep[lab]
    if fill_holes:
        m = ndimage.binary_fill_holes(m)
    return m


def decide(mask: np.ndarray, n_inst: int, min_area: float) -> str:
    """ok | fallback_empty (ไม่พบวัตถุ) | fallback_small (พื้นที่ < min_area)"""
    if n_inst == 0 or not mask.any():
        return "fallback_empty"
    if float(mask.mean()) < min_area:
        return "fallback_small"
    return "ok"


def composite(img, mask: np.ndarray, bg=(255, 255, 255), feather: float = 1.0, crop: bool = False, margin: float = 0.06):
    """วางวัตถุ (mask = True) บนพื้นสี bg · feather = sigma ของการเบลอขอบ mask (พิกเซล) กันขอบหยัก"""
    from PIL import Image
    from scipy import ndimage

    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    m = np.asarray(mask, dtype=np.float32)
    if m.shape != a.shape[:2]:
        raise ValueError(f"ขนาด mask {m.shape} ไม่ตรงกับภาพ {a.shape[:2]}")
    if feather and feather > 0:
        m = np.clip(ndimage.gaussian_filter(m, sigma=float(feather)), 0, 1)
    out = a * m[..., None] + np.array(bg, dtype=np.float32)[None, None, :] * (1 - m[..., None])
    im = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    if crop and mask.any():
        ys, xs = np.where(mask)
        pad = int(round(margin * max(mask.shape)))
        box = (max(0, xs.min() - pad), max(0, ys.min() - pad), min(mask.shape[1], xs.max() + 1 + pad),
               min(mask.shape[0], ys.max() + 1 + pad))
        im = im.crop(box)
    return im


def overlay(img, mask: np.ndarray, color=(255, 0, 80), alpha: float = 0.45):
    """ภาพดิบ + สีทับบริเวณที่ถูก "ตัดทิ้ง" (พื้นหลัง) — ใช้ตรวจด้วยตา"""
    from PIL import Image

    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    bgm = ~np.asarray(mask, dtype=bool)
    a[bgm] = a[bgm] * (1 - alpha) + np.array(color, dtype=np.float32) * alpha
    return Image.fromarray(a.astype(np.uint8))
