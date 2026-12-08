"""รายชื่อ VLM ที่ใช้ทดลอง + สร้างไฟล์การทดลองของโมเดลใหม่ให้ครบทุกเฟส (E1–E4)

โมเดลใหม่ใช้โปรโตคอลเดียวกับโมเดลอ้างอิง (qwen3vl-4b ซึ่งใช้ปรับ prompt/ค่าตั้งบน dev ในเฟส 3–6) ทุกตัวอักษร
ต่างแค่ช่อง name และ model — prompt / τ / α / β / K / λ / few-shot / segmentation มาจากค่าที่ freeze แล้ว

ใช้:
    from src import models as MD
    MODELS = MD.experiment_models()           # config.yaml -> experiment_models
    MD.ensure_configs(MODELS)                 # เขียนเฉพาะไฟล์ที่ยังไม่มี (ไม่แตะไฟล์ของโมเดลที่รันแล้ว)
"""
from __future__ import annotations

from pathlib import Path

import yaml

REF_MODEL = "qwen3vl-4b"
E1_FILES = ("z1", "z2", "z3")
E2_FILES = tuple(f"{sel}_k{k}" for sel in ("retrieval", "random") for k in (1, 3, 5))

# สีประจำโมเดลในกราฟทุก notebook (ตัวที่ไม่อยู่ในนี้ใช้สีจาก EXTRA ตามลำดับ)
COLORS = {"qwen3vl-2b": "#9C8F84", "qwen3vl-4b": "#C9582A", "gemma4-e4b": "#1F6F75", "internvl2.5-4b": "#6B5B95",
          "ovis2-4b": "#B08D2E", "phi3.5-vision": "#3F7CAC"}
EXTRA = ["#5E8C61", "#A23B72", "#2E4057", "#D1495B"]
LABELS = {"qwen3vl-2b": "Qwen3-VL-2B", "qwen3vl-4b": "Qwen3-VL-4B", "gemma4-e4b": "Gemma 4 E4B",
          "internvl2.5-4b": "InternVL2.5-4B", "ovis2-4b": "Ovis2-4B", "phi3.5-vision": "Phi-3.5-Vision"}


def experiment_models(config: str = "config.yaml") -> list[str]:
    from .vllm_server import experiment_models as _em

    return _em(config)


def color(model: str, models: list[str] | None = None) -> str:
    if model in COLORS:
        return COLORS[model]
    others = [m for m in (models or [model]) if m not in COLORS]
    return EXTRA[others.index(model) % len(EXTRA)] if model in others else EXTRA[0]


def label(model: str) -> str:
    return LABELS.get(model, model)


def _clone(src: Path, dst: Path, model: str, ref: str = REF_MODEL) -> bool:
    """สำเนาไฟล์ของโมเดลอ้างอิง เปลี่ยนแค่ชื่อโมเดล (ตรวจว่าค่าอื่นเหมือนเดิม) · ไม่เขียนทับไฟล์ที่มีอยู่"""
    if dst.exists():
        return False
    if not src.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์ต้นแบบ {src} (โมเดลอ้างอิง {ref})")
    text = src.read_text(encoding="utf-8").replace(ref, model)
    a, b = yaml.safe_load(src.read_text(encoding="utf-8")), yaml.safe_load(text)
    if b.get("model") != model or {k: v for k, v in a.items() if k not in ("name", "model")} != \
            {k: v for k, v in b.items() if k not in ("name", "model")}:
        raise ValueError(f"{src}: แทนชื่อโมเดลแล้วค่าอื่นเปลี่ยน — ตรวจไฟล์ต้นแบบ")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")
    return True


def ensure_configs(models: list[str], ref: str = REF_MODEL, root: str | Path = "configs", e3: bool = True,
                   e4: bool = True) -> list[str]:
    """ไฟล์การทดลองของทุกโมเดลใน models ครบทุกเฟส — คืนรายการไฟล์ที่เขียนใหม่ (ว่าง = ครบอยู่แล้ว)"""
    R = Path(root)
    written = []
    for m in models:
        if m == ref:
            continue
        for f in E1_FILES:
            if _clone(R / "E1" / f"{f}_{ref}.yaml", R / "E1" / f"{f}_{m}.yaml", m, ref):
                written.append(str(R / "E1" / f"{f}_{m}.yaml"))
        for f in E2_FILES:
            if _clone(R / "E2" / f"{f}_{ref}.yaml", R / "E2" / f"{f}_{m}.yaml", m, ref):
                written.append(str(R / "E2" / f"{f}_{m}.yaml"))
    if e3:
        from . import e3_tools as E3

        for m in models:
            if not all(E3.cfg_path("retrieval_k3", c, m, str(R / "E3")).exists() for c in E3.CELLS):
                written += E3.write_configs([m], configs_dir=str(R / "E3"))
    if e4:
        from . import e4_tools as E4

        written += E4.write_configs(models, configs_dir=str(R / "E4"))
    return written
