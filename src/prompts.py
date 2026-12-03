"""โหลด prompt จาก prompts/ + ตรวจว่า prompt ถูก freeze แล้วหรือยัง

prompt เก็บเป็นไฟล์ข้อความ prompts/<ชื่อ>.txt ใช้ {ชื่อ} เป็นช่องเติมค่า (str.format)
prompts/FROZEN.json = {ชื่อ prompt: sha256 ของไฟล์} เขียนตอน freeze ในเฟส 3
run_experiment.py จะไม่ยอมรันบน test fold ถ้า prompt ที่ใช้ไม่อยู่ใน FROZEN.json หรือไฟล์ถูกแก้หลัง freeze
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROMPT_DIR = Path("prompts")


def prompt_path(name: str) -> Path:
    p = PROMPT_DIR / f"{name}.txt"
    if not p.exists():
        raise FileNotFoundError(f"ไม่พบ prompt {p}")
    return p


def load_prompt(name: str) -> str:
    return prompt_path(name).read_text(encoding="utf-8").strip()


def prompt_sha(name: str) -> str:
    return hashlib.sha256(prompt_path(name).read_bytes()).hexdigest()


def render(name: str, **fields) -> str:
    """เติมค่าลงช่อง {..} — ช่องที่ไม่ได้ส่งค่ามาจะ error ทันที (กันพิมพ์ชื่อช่องผิด)"""
    return load_prompt(name).format(**fields)


def load_box_types() -> dict[str, str]:
    return json.loads((PROMPT_DIR / "box_types.json").read_text(encoding="utf-8"))


def type_block(box_types: list[str]) -> str:
    desc = load_box_types()
    return "\n".join(f"- {t}: {desc[t]}" for t in box_types)


def frozen() -> dict[str, str]:
    p = PROMPT_DIR / "FROZEN.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def check_frozen(names: list[str]) -> list[str]:
    """คืนรายการปัญหา (ว่าง = prompt ทุกตัว freeze แล้วและไฟล์ไม่ถูกแก้)"""
    fz, problems = frozen(), []
    for n in names:
        if n not in fz:
            problems.append(f"{n}: ยังไม่ freeze")
        elif fz[n] != prompt_sha(n):
            problems.append(f"{n}: ไฟล์ถูกแก้หลัง freeze")
    if "box_types" in fz and fz["box_types"] != hashlib.sha256((PROMPT_DIR / "box_types.json").read_bytes()).hexdigest():
        problems.append("box_types.json: ถูกแก้หลัง freeze")
    return problems
