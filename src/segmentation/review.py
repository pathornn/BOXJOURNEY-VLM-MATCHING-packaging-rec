"""ตรวจผลการตัดภาพด้วยตา

- sheet(store, keys)       แผ่นรวม: ภาพดิบ | ส่วนที่ถูกตัดทิ้ง (สีชมพู) | ภาพที่ใช้จริง — เซฟเป็น PNG
- review(store, keys, who) ipywidgets ให้คนกด ok / ตัดเกิน / ตัดขาด / ใช้ไม่ได้ -> data/processed/annotations/seg_review_<kind>_<วิธี>_<who>.csv
- review_summary(...)      สัดส่วนแต่ละคำตอบ

กติกา (กำหนดก่อนรัน VLM): ตรวจเฉพาะภาพขนม dev 30 ภาพ + ภาพกล่องสุ่ม 50 ภาพ · ถ้า "ใช้ไม่ได้" + "ตัดเกิน" (วัตถุหาย) เกิน 20%
ให้ปรับค่าตั้ง (conf / prompt / min_area) หรือเปลี่ยนวิธี แล้วตัดใหม่ก่อนเริ่ม 6.4 — ไม่ดูผล VLM ระหว่างปรับ
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {"ok": "ok", "over": "ตัดเกิน (วัตถุหาย)", "under": "ตัดขาด (พื้นหลังเหลือ)", "bad": "ใช้ไม่ได้"}


def _load(store, key: str, raw_dir: Path | None):
    from PIL import Image

    r = store.rows[key]
    raw = Image.open(r.src).convert("RGB")
    mp = store.mask_path(key)
    m = np.asarray(Image.open(mp)) > 127 if mp and Path(mp).exists() else np.ones((raw.height, raw.width), bool)
    used = Image.open(store.path(key)).convert("RGB")
    return raw, m, used, r


def sheet(store, keys: list[str], out: str | Path | None = None, cell: int = 220, cols: int = 3):
    """แต่ละแถว 3 ช่อง: ภาพดิบ, overlay, ภาพที่ใช้จริง (ภาพ fallback มีกรอบแดง)"""
    from PIL import Image, ImageDraw

    from .masks import overlay

    W, H = cell * cols, (cell + 18) * len(keys)
    canvas = Image.new("RGB", (W, max(H, 1)), "white")
    draw = ImageDraw.Draw(canvas)
    for i, k in enumerate(keys):
        raw, m, used, r = _load(store, k, None)
        y = i * (cell + 18)
        for j, im in enumerate((raw, overlay(raw, m), used)):
            t = im.copy()
            t.thumbnail((cell - 6, cell - 6))
            canvas.paste(t, (j * cell + (cell - t.width) // 2, y + (cell - t.height) // 2))
        if r.status != "ok":
            draw.rectangle([2 * cell, y, 3 * cell - 1, y + cell - 1], outline=(220, 0, 0), width=4)
        draw.text((4, y + cell), f"{Path(str(k)).name[:40]} · {r.status} · area {r.area:.2f} · n {r.n_inst}", fill="black")
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out)
    return canvas


def review_path(store, who: str, processed: str | Path = "data/processed") -> Path:
    return Path(processed) / "annotations" / f"seg_review_{store.kind}_{store.method}_{who}.csv"


def review(store, keys: list[str], who: str, processed: str | Path = "data/processed"):
    """กดปุ่มทีละภาพ บันทึกทันที (เปิดใหม่ทำต่อจากที่ค้างได้)"""
    import io

    import ipywidgets as w
    from IPython.display import display
    from PIL import Image

    from .masks import overlay

    out = review_path(store, who, processed)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out, dtype=str) if out.exists() else pd.DataFrame(columns=["key", "label", "who"])
    todo = [k for k in keys if k not in set(done.key)]
    img, info = w.Image(format="png"), w.HTML()
    state = {"i": 0}

    def show():
        if state["i"] >= len(todo):
            info.value = f"<b>ครบ {len(keys)} ภาพ</b> → {out}"
            img.value = b""
            return
        k = todo[state["i"]]
        raw, m, used, r = _load(store, k, None)
        row = Image.new("RGB", (660, 220), "white")
        for j, im in enumerate((raw, overlay(raw, m), used)):
            t = im.copy()
            t.thumbnail((214, 214))
            row.paste(t, (j * 220 + (220 - t.width) // 2, (220 - t.height) // 2))
        b = io.BytesIO()
        row.save(b, format="PNG")
        img.value = b.getvalue()
        info.value = f"{state['i'] + 1 + len(keys) - len(todo)}/{len(keys)} · <code>{k}</code> · {r.status} · area {r.area:.2f}"

    def click(label):
        def f(_):
            if state["i"] < len(todo):
                pd.DataFrame([{"key": todo[state["i"]], "label": label, "who": who}]).to_csv(
                    out, mode="a", header=not out.exists(), index=False)
                state["i"] += 1
                show()
        return f

    btns = []
    for k, v in LABELS.items():
        b = w.Button(description=v, layout=w.Layout(width="190px"))
        b.on_click(click(k))
        btns.append(b)
    show()
    display(w.VBox([info, img, w.HBox(btns)]))


def review_summary(store, who: str | None = None, processed: str | Path = "data/processed") -> pd.DataFrame:
    files = [review_path(store, who, processed)] if who else sorted(
        (Path(processed) / "annotations").glob(f"seg_review_{store.kind}_{store.method}_*.csv"))
    dfs = [pd.read_csv(f, dtype=str) for f in files if Path(f).exists()]
    if not dfs:
        return pd.DataFrame()
    d = pd.concat(dfs).drop_duplicates(["key", "who"], keep="last")
    t = d.groupby("who").label.value_counts(normalize=True).unstack(fill_value=0.0)
    t["n"] = d.groupby("who").size()
    t["ใช้ไม่ได้ + ตัดเกิน"] = t.get("bad", 0) + t.get("over", 0)     # ตัดขาด (พื้นหลังเหลือ) ไม่นับ: ใกล้เคียงภาพดิบ ไม่ทำให้ข้อมูลหาย
    return t
