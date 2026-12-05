"""ตัวตัดภาพ — ทุกตัวมี .mask(PIL.Image) -> (mask bool HxW ขนาดเท่าภาพ, {"n_inst", "score_max"})

    sam3   SAM 3 (facebook/sam3 — โมเดลสำเร็จรูป ไม่ต้องเทรน แต่ต้องขอสิทธิ์บน Hugging Face) ตัดตามข้อความ
           ขนม: "dessert", "food" · กล่อง: "box", "paper bag"
           mask = union ของทุก instance ของทุก prompt ที่คะแนน >= threshold

โหลดโมเดลเฉพาะตอนสร้าง (import torch/transformers ภายในฟังก์ชัน) เพื่อให้ส่วนอื่นรันบน CPU ได้
เพิ่มวิธีอื่นภายหลัง: เขียนคลาสที่มี .mask() แล้วเพิ่มใน make_segmenter และ masks.METHODS
"""
from __future__ import annotations

import numpy as np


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
