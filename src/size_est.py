"""E4 S4 — ให้ VLM ประมาณขนาดขนมเอง (call แยกจาก stage 1 จึงไม่เปลี่ยนคะแนนประเภทของ stage 1)

ภาพที่ส่ง: ภาพขนมภาพเดียว (ภาพตัดพื้นหลังถ้าเปิด segmentation ของขนม — ใช้ทดสอบว่าพื้นหลังช่วยบอกขนาดไหม)
คำตอบ (JSON): {"dessert", "reasoning", "width_cm", "length_cm", "height_cm"} — width/length = ขนาดรวมที่ต้องใส่กล่อง
prompt: size_est_v0a (ตอบตรง) / size_est_v0b (หาวัตถุอ้างอิงในภาพก่อน แล้วค่อยประมาณ) -> เลือกบน dev แล้ว freeze เป็น size_est_v1
"""
from __future__ import annotations

import math

from .prompts import render
from .vlm_client import CacheMiss, QuotaExhausted, ask

SIZE_SCHEMA = {
    "type": "object",
    "properties": {"dessert": {"type": "string"}, "reasoning": {"type": "string"}, "width_cm": {"type": "number"},
                   "length_cm": {"type": "number"}, "height_cm": {"type": "number"}},
    "required": ["dessert", "reasoning", "width_cm", "length_cm", "height_cm"],
    "additionalProperties": False,
}
LIMITS = (0.5, 100.0)            # ซม. — นอกช่วงนี้ถือว่าคำตอบใช้ไม่ได้


def parse_size(parsed) -> tuple[tuple[float, float, float] | None, str]:
    if not isinstance(parsed, dict):
        return None, "not_dict"
    try:
        v = [float(parsed[k]) for k in ("width_cm", "length_cm", "height_cm")]
    except (KeyError, TypeError, ValueError):
        return None, "missing"
    if any(math.isnan(x) or not (LIMITS[0] <= x <= LIMITS[1]) for x in v):
        return None, "out_of_range"
    w, l = sorted(v[:2])
    return (w, l, v[2]), ""


def run_size_est(image_path: str, prompt_name: str, model: str, run_id: str, meta: dict | None = None,
                 cache_tag: str | None = None, cache_only: bool = False, config_path: str = "config.yaml") -> dict:
    """คืน {"ok", "size": (W, L, H) | None, "error", "dessert", "reasoning"}"""
    try:
        parsed = ask(model=model, images=[image_path], prompt=render(prompt_name), schema=SIZE_SCHEMA, run_id=run_id,
                     meta={**(meta or {}), "stage": "size"}, cache_tag=cache_tag, prompt_version=prompt_name,
                     cache_only=cache_only, config_path=config_path)
    except (CacheMiss, QuotaExhausted):
        raise
    except Exception as e:                       # JSON ผิดรูปแบบหลัง retry / API ล้ม
        return {"ok": False, "size": None, "error": f"{type(e).__name__}: {str(e)[:200]}", "dessert": "", "reasoning": ""}
    size, err = parse_size(parsed)
    return {"ok": size is not None, "size": size, "error": err, "dessert": str(parsed.get("dessert", "")),
            "reasoning": str(parsed.get("reasoning", ""))[:300]}
