"""Stage 1 — VLM ให้คะแนนความเหมาะสม 0–1 ของกล่อง 4 ประเภท (L1)

ภาพที่ส่ง: [ภาพขนม] หรือ [ภาพขนม, แผ่นตัวอย่างกล่อง 4 ประเภท] (ถ้า stage1.exemplars = true)
คำตอบ (JSON): {"dessert": str, "CakeBox": 0–1, "FlatPastryBox": 0–1, "SnackBox": 0–1, "CookieBagBox": 0–1, "reason": str}
L1_pred = ประเภทที่คะแนน >= tau (ถ้าไม่มีเลยใช้อันดับ 1) — tau เลือกบน dev เท่านั้น

แผ่นตัวอย่าง (exemplar sheet) เลือกภาพตัวแทนของกลุ่มที่มี SKU/ภาพมากที่สุดในแต่ละประเภทจาก catalog
(ไม่ใช้ label ของผู้เชี่ยวชาญ จึงไม่รั่วข้อมูล test) เก็บไว้ที่ data/processed/pipeline/stage1_exemplars.jpg
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .prompts import load_prompt, render, type_block
from .vlm_client import CacheMiss, QuotaExhausted, ask


def stage1_schema(box_types: list[str]) -> dict:
    props = {"dessert": {"type": "string"}}
    props.update({t: {"type": "number"} for t in box_types})
    props["reason"] = {"type": "string"}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def uses_exemplars(prompt_name: str) -> bool:
    return "Image 2" in load_prompt(prompt_name)


def exemplar_groups(data, n_per_type: int = 3) -> dict[str, list[str]]:
    """กลุ่มตัวอย่างต่อประเภท: กลุ่มที่มี SKU (และภาพ) มากที่สุด ไม่รวมกลุ่มขนาด placeholder — ใช้แค่ข้อมูล catalog"""
    g = data.groups[data.groups.size_flag.fillna("") != "invalid"]
    out = {}
    for t in data.box_types:
        s = g[g.box_type == t].sort_values(["n_skus_with_images", "n_images", "group_id"], ascending=[False, False, True])
        out[t] = list(s.group_id[:n_per_type])
    return out


def make_exemplar_sheet(data, out_path: str | Path, n_per_type: int = 3, cell: int = 200, overwrite: bool = False,
                        rep_map: dict[str, str] | None = None) -> Path:
    """rep_map (E3): group_id -> ภาพที่ใช้แทนภาพตัวแทนเดิม (เช่น ภาพกล่องที่ตัดพื้นหลังแล้ว) · กลุ่มที่เลือกยังเป็นชุดเดิม"""
    from PIL import Image, ImageDraw

    from .stage3_rerank import _DRAW_LOCK, fit_into, load_font

    out_path = Path(out_path)
    with _DRAW_LOCK:
        if out_path.exists() and not overwrite:
            return out_path
        return _draw_sheet(data, out_path, n_per_type, cell, fit_into, load_font, rep_map)


def _draw_sheet(data, out_path, n_per_type, cell, fit_into, load_font, rep_map=None):
    from PIL import Image, ImageDraw
    rep = dict(zip(data.groups.group_id, data.groups.rep_image))
    rep.update(rep_map or {})
    groups = exemplar_groups(data, n_per_type)
    label_w = 230
    sheet = Image.new("RGB", (label_w + cell * n_per_type, cell * len(data.box_types)), "white")
    draw = ImageDraw.Draw(sheet)
    font = load_font(26)
    for r, t in enumerate(data.box_types):
        y = r * cell
        draw.text((10, y + cell // 2 - 15), t, fill="black", font=font)
        for c, gid in enumerate(groups[t]):
            fit_into(sheet, Image.open(rep[gid]).convert("RGB"), label_w + c * cell, y, cell, pad=6)
        draw.line([(0, y + cell - 1), (sheet.width, y + cell - 1)], fill=(180, 180, 180), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)
    return out_path


def build_prompt(prompt_name: str, box_types: list[str], example_block: str | None = None, size_block: str | None = None) -> str:
    """size_block (E4): ข้อความขนาดขนม เช่น "8 cm wide × 18 cm long × 5 cm high" — ใส่เฉพาะ prompt ที่มีช่อง {size_block}"""
    fields = {"type_block": type_block(box_types)}
    if example_block is not None:
        fields["example_block"] = example_block
    if size_block is not None:
        fields["size_block"] = size_block
    return render(prompt_name, **fields)


def uses_size(prompt_name: str) -> bool:
    return "{size_block}" in load_prompt(prompt_name)


def first_example_index(prompt_name: str) -> int:
    """ภาพตัวอย่าง few-shot เริ่มที่ Image 3 ถ้ามีแผ่นตัวอย่างกล่อง (Image 2) ไม่งั้น Image 2"""
    return 3 if uses_exemplars(prompt_name) else 2


def parse_scores(parsed: dict | None, box_types: list[str]) -> tuple[dict[str, float] | None, int]:
    """คืน (คะแนนที่ clip เป็น 0–1, จำนวนประเภทที่ค่าหาย/ผิด)"""
    if not isinstance(parsed, dict):
        return None, len(box_types)
    out, bad = {}, 0
    for t in box_types:
        v = parsed.get(t)
        try:
            v = float(v)
            if math.isnan(v):
                raise ValueError
        except (TypeError, ValueError):
            v, bad = 0.0, bad + 1
        out[t] = float(np.clip(v, 0.0, 1.0))
    return out, bad


def run_stage1(image_path: str, prompt_name: str, model: str, box_types: list[str], run_id: str,
               exemplar_path: str | None = None, meta: dict | None = None, cache_tag: str | None = None,
               cache_only: bool = False, config_path: str = "config.yaml",
               examples: list[str] | None = None, example_block: str | None = None, size_block: str | None = None) -> dict:
    """examples = path ของภาพตัวอย่าง few-shot (ต่อท้ายหลังแผ่นตัวอย่างกล่อง) · example_block = ข้อความป้ายของแต่ละภาพ
    size_block (E4 S1/S3) = ข้อความขนาดขนม — ต้องใช้กับ prompt ที่มีช่อง {size_block} เท่านั้น"""
    from .fewshot import uses_examples

    wants = uses_examples(load_prompt(prompt_name))
    if wants != bool(examples):
        raise ValueError(f"{prompt_name}: prompt {'ต้องการ' if wants else 'ไม่รองรับ'}ภาพตัวอย่าง few-shot แต่ได้ {len(examples or [])} ภาพ")
    if uses_size(prompt_name) != (size_block is not None):
        raise ValueError(f"{prompt_name}: prompt {'ต้องการ' if uses_size(prompt_name) else 'ไม่รองรับ'}ข้อความขนาด (size_block)")
    prompt = build_prompt(prompt_name, box_types, example_block if wants else None, size_block)
    images = [image_path]
    if uses_exemplars(prompt_name):
        if not exemplar_path:
            raise ValueError(f"{prompt_name} อ้างถึง Image 2 แต่ไม่มีแผ่นตัวอย่าง (exemplar_path)")
        images.append(str(exemplar_path))
    images += [str(x) for x in (examples or [])]
    try:
        parsed = ask(model=model, images=images, prompt=prompt, schema=stage1_schema(box_types), run_id=run_id,
                     meta={**(meta or {}), "stage": 1}, cache_tag=cache_tag, prompt_version=prompt_name,
                     cache_only=cache_only, config_path=config_path)
    except (CacheMiss, QuotaExhausted):
        raise
    except Exception as e:                      # JSON ผิดรูปแบบหลัง retry / API ล้ม -> บันทึกแล้วไปต่อ
        return {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}", "scores": None, "dessert": "", "reason": ""}
    scores, bad = parse_scores(parsed, box_types)
    return {"ok": scores is not None and bad == 0, "error": "" if bad == 0 else f"missing_scores:{bad}",
            "scores": scores, "dessert": str(parsed.get("dessert", "")), "reason": str(parsed.get("reason", ""))}


def l1_from_scores(scores: dict[str, float] | None, box_types: list[str], tau: float) -> tuple[list[str], list[str]]:
    """(อันดับประเภท, ประเภทที่ทำนายว่าเหมาะ) — เสมอกันเรียงตามลำดับใน config"""
    if not scores:
        return list(box_types), []
    rank = sorted(box_types, key=lambda t: (-scores[t], box_types.index(t)))
    pred = [t for t in rank if scores[t] >= tau] or rank[:1]
    return rank, pred
