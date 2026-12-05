"""ตัวตัดภาพ — ทุกตัวมี .mask(PIL.Image) -> (mask bool HxW ขนาดเท่าภาพ, {"n_inst", "score_max"})

    yolo_foodseg103   YOLOv8x-seg ที่เทรนบน FoodSeg103 (ตามขั้นตอนของเล่มงานต้นแบบ) — ใช้กับภาพขนม
                      mask = union ของทุก instance ที่ conf >= conf (FoodSeg103 แยกวัตถุดิบ เช่น เค้ก/สตรอว์เบอร์รี/ครีม)
    sam3              SAM 3 (facebook/sam3, ต้องขอสิทธิ์บน Hugging Face) ตัดตามข้อความ เช่น "box", "paper bag"
                      mask = union ของทุก instance ของทุก prompt ที่คะแนน >= threshold

โหลดโมเดลเฉพาะตอนสร้าง (import torch/ultralytics/transformers ภายในฟังก์ชัน) เพื่อให้ส่วนอื่นรันบน CPU ได้
"""
from __future__ import annotations

import numpy as np


class YoloSegmenter:
    name = "yolo_foodseg103"

    def __init__(self, weights: str, conf: float = 0.25, imgsz: int = 640, device: str | None = None):
        from pathlib import Path

        from ultralytics import YOLO

        if not Path(weights).exists():
            raise FileNotFoundError(f"ไม่พบน้ำหนัก {weights} — เทรนในส่วน 6.1 ก่อน หรือใช้ method: sam3")
        self.model, self.conf, self.imgsz, self.device = YOLO(weights), float(conf), int(imgsz), device

    def mask(self, img) -> tuple[np.ndarray, dict]:
        im = img.convert("RGB")
        r = self.model.predict(im, conf=self.conf, imgsz=self.imgsz, retina_masks=True, verbose=False,
                               device=self.device)[0]
        H, W = im.height, im.width
        if r.masks is None or len(r.masks) == 0:
            return np.zeros((H, W), dtype=bool), {"n_inst": 0, "score_max": 0.0}
        m = r.masks.data.cpu().numpy() > 0.5                       # (N, H, W) ขนาดภาพจริงเมื่อ retina_masks=True
        if m.shape[1:] != (H, W):                                  # กันเวอร์ชันที่คืนขนาด letterbox
            from PIL import Image
            m = np.stack([np.asarray(Image.fromarray(x.astype(np.uint8) * 255).resize((W, H), Image.NEAREST)) > 127 for x in m])
        conf = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(m))
        return m.any(axis=0), {"n_inst": int(len(m)), "score_max": float(conf.max()) if len(conf) else 0.0}


class Sam3Segmenter:
    name = "sam3"

    def __init__(self, checkpoint: str = "facebook/sam3", prompts=("box",), threshold: float = 0.5,
                 mask_threshold: float = 0.5, device: str | None = None):
        import torch
        import transformers

        if not hasattr(transformers, "Sam3Model"):
            raise ImportError(f"transformers {transformers.__version__} ไม่มี Sam3Model — pip install -U 'transformers>=5'")
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Sam3Model.from_pretrained(checkpoint).to(self.device).eval()     # float32: ผลคงที่กว่า fp16 (T4 ไม่มี bf16)
        self.proc = Sam3Processor.from_pretrained(checkpoint)
        self.prompts = [str(p) for p in prompts]
        self.threshold, self.mask_threshold = float(threshold), float(mask_threshold)

    def mask(self, img) -> tuple[np.ndarray, dict]:
        im = img.convert("RGB")
        H, W = im.height, im.width
        out = np.zeros((H, W), dtype=bool)
        n, best = 0, 0.0
        for p in self.prompts:
            inputs = self.proc(images=im, text=p, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                o = self.model(**inputs)
            res = self.proc.post_process_instance_segmentation(
                o, threshold=self.threshold, mask_threshold=self.mask_threshold,
                target_sizes=inputs.get("original_sizes").tolist())[0]
            masks = res.get("masks")
            if masks is None or len(masks) == 0:
                continue
            m = masks.cpu().numpy() if hasattr(masks, "cpu") else np.asarray(masks)
            m = m.astype(bool).reshape(-1, H, W)
            out |= m.any(axis=0)
            n += int(len(m))
            sc = res.get("scores")
            if sc is not None and len(sc):
                best = max(best, float(sc.max()))
        return out, {"n_inst": n, "score_max": best}


def make_segmenter(kcfg: dict, device: str | None = None):
    """kcfg = seg_kind_cfg(...)"""
    m = kcfg["model"]
    if kcfg["method"] == "yolo_foodseg103":
        return YoloSegmenter(m["weights"], m.get("conf", 0.25), m.get("imgsz", 640), device)
    if kcfg["method"] == "sam3":
        return Sam3Segmenter(m.get("checkpoint", "facebook/sam3"), m["prompts"], m.get("threshold", 0.5),
                             m.get("mask_threshold", 0.5), device)
    raise ValueError(kcfg["method"])


def free_gpu() -> None:
    """คืนหน่วยความจำ GPU ก่อนเปิด vLLM (vLLM จอง 90% ของ GPU) — ตั้งตัวแปรที่ถือโมเดลเป็น None ก่อนเรียก"""
    import gc

    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
