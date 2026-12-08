"""E4 ข้อมูลขนาดขนม — ขนาดขนม, ขนาดกลุ่มกล่อง, กฎการพอดี, ตัวชี้วัดเรื่องขนาด

ค่าตั้งในไฟล์การทดลอง (ไม่ใส่ = size: none เหมือน E1–E3 ทุกประการ):
    size: {filter: true}      S2  ผู้ใช้กรอกขนาดขนม -> กลุ่มกล่องที่ใส่ไม่ลง (กฎ footprint) ถูกดันไปท้ายใน stage 2
การทดลองใช้วิธีนี้วิธีเดียว — วิธีอื่น (ขนาดเป็นข้อความใน prompt, ให้ VLM ประมาณขนาดเอง, ขนาดมี noise, กฎ 3 ด้าน)
ถูกตัดออกจากการทดลอง: ค่าอื่นใน size นอกจาก filter ต้องเป็นค่าเริ่มต้น (ไม่งั้น ValueError)
ช่องอื่นใน SIZE_DEFAULTS คงไว้ให้ config ที่ resolve แล้วหน้าตาเหมือนเดิม (config hash ของ S2 ที่รันแล้วไม่เปลี่ยน)

ขนาดขนม (data/processed/dessert_sizes.csv): team = ค่าเฉลี่ยของสมาชิก 2 คน (= "ขนาดที่ผู้ใช้กรอก")
ขนาดกลุ่มกล่อง: คอลัมน์ W, L, H ของ catalog_groups.csv · กลุ่ม size_flag = invalid (ขนาด placeholder) ไม่ถูกกรอง

กฎการพอดี (rule):
    footprint (หลัก)  กล่องผ่านเมื่อ ด้านสั้น ≥ ด้านสั้นของขนม และ ด้านยาว ≥ ด้านยาวของขนม (หมุนในแนวนอนได้) · ไม่ดูความสูง
    thesis            เหมือน footprint และ ความสูงกล่อง ≥ ความสูงขนม (เกณฑ์ของงานต้นแบบ หน้า 43–44) — ใช้แค่อธิบายข้อมูลใน 7.0
    เหตุที่ไม่ใช้ความสูงเป็นหลัก: ค่าที่สามใน catalog ไม่ใช่ความสูงที่ใส่ขนมได้จริง — 76% ของกลุ่มมีค่า < 4 ซม.
    (กลุ่มที่ผู้เชี่ยวชาญเลือก: มัธยฐาน 2.5 ซม. ขณะที่ขนมสูงมัธยฐาน 5.5 ซม.) ตัดสินจาก catalog โดยไม่ดูผลการทดลอง
    tol = ยอมให้กล่องเล็กกว่าขนมได้กี่สัดส่วน (0 = ต้องใหญ่กว่าหรือเท่ากัน)

การกรองไม่ลบกลุ่มทิ้ง: กลุ่มที่ใส่ไม่ลงถูกเรียงไว้หลังกลุ่มที่ใส่ลงทั้งหมด (L2/L3 ยังครบทุกกลุ่ม)
"""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pandas as pd

SIZE_DEFAULTS = {"text": False, "filter": False, "source": "team", "rule": "footprint", "tol": 0.0, "est_prompt": None}
RULES = ("footprint", "thesis")         # thesis ใช้ใน 7.0 (อธิบายว่าทำไมไม่ใช้ความสูง) เท่านั้น ไม่ใช่เงื่อนไขทดลอง

Dims = tuple[float, float, float]


def size_settings(cfg: dict) -> dict | None:
    s = cfg.get("size")
    if s in (None, "none") or not isinstance(s, dict) or not (s.get("text") or s.get("filter")):
        return None
    return s


def normalize(s) -> dict | str:
    """เติมค่าเริ่มต้น + ตรวจ (คืน "none" ถ้าไม่ได้ใช้ขนาด — ให้ hash ของ E1–E3 เท่าเดิม) · รับเฉพาะ S2 ({filter: true})"""
    if s in (None, "none"):
        return "none"
    if not isinstance(s, dict):
        raise ValueError(f"size ต้องเป็น none หรือ dict (ได้ {s!r})")
    unknown = set(s) - set(SIZE_DEFAULTS)
    if unknown:
        raise ValueError(f"size: ไม่รู้จัก {sorted(unknown)}")
    out = {**SIZE_DEFAULTS, **s}
    other = {k: out[k] for k in SIZE_DEFAULTS if k != "filter" and out[k] != SIZE_DEFAULTS[k]
             and not (k == "tol" and float(out[k]) == 0.0)}
    if other:
        raise ValueError(f"E4 ใช้เฉพาะ S2 (size: {{filter: true}}) — ไม่รองรับ {other}")
    if not out["filter"]:
        return "none"
    out["tol"] = float(out["tol"])
    return out


# ---------------------------------------------------------------- ข้อมูลขนาด


def dessert_sizes(data, source: str = "team") -> dict[str, Dims]:
    """image_id -> (W, L, H) ซม. จาก dessert_sizes.csv (team = ค่าเฉลี่ย 2 คน, noisy = ชุด ±20%)"""
    p = data.paths["processed"] / "dessert_sizes.csv"
    if not p.exists():
        raise SystemExit(f"ไม่พบ {p} — ทำขั้น 1.6 (make_sizes) ในเฟส 1 ก่อน")
    df = pd.read_csv(p)
    cols = ["W", "L", "H"] if source == "team" else ["W_noisy", "L_noisy", "H_noisy"]
    out = {}
    for r in df[["image_id", *cols]].itertuples(index=False):
        v = tuple(float(x) for x in r[1:])
        if all(np.isfinite(v)) and all(x > 0 for x in v):
            out[r[0]] = v
    return out


def group_dims(data) -> dict[str, Dims | None]:
    """group_id -> (W, L, H) ของกลุ่มกล่อง · None = ไม่รู้ขนาด (placeholder) -> ไม่ถูกกรอง"""
    g = data.groups
    out = {}
    for r in g.itertuples(index=False):
        flag = str(getattr(r, "size_flag", "") or "")
        dims = tuple(float(getattr(r, c)) for c in ("W", "L", "H"))
        out[r.group_id] = None if flag == "invalid" or not all(np.isfinite(dims)) or min(dims) <= 0 else dims
    return out


def fits(d: Dims, b: Dims | None, rule: str = "footprint", tol: float = 0.0) -> bool:
    if b is None:
        return True
    k = 1.0 - float(tol)
    ds, bs = sorted(d[:2]), sorted(b[:2])
    ok = bs[0] >= ds[0] * k and bs[1] >= ds[1] * k
    if rule == "thesis":
        ok = ok and b[2] >= d[2] * k
    return bool(ok)


def size_ok_fn(gdims: dict[str, Dims | None], d: Dims | None, rule: str = "footprint", tol: float = 0.0) -> Callable[[str], bool] | None:
    if d is None:
        return None
    cache = {g: fits(d, b, rule, tol) for g, b in gdims.items()}
    return lambda g: cache.get(g, True)


# ---------------------------------------------------------------- ตัวชี้วัดเรื่องขนาด


def fit_at_k(L2: list[str], gdims: dict, d: Dims | None, k: int = 5, rule: str = "footprint") -> float:
    """สัดส่วนกลุ่มใน top-k (ที่รู้ขนาด) ที่ใส่ขนมลงตามกฎ — ตามแผน 3.10 "กล่อง top-5 ที่ใส่ไม่ลง" = 1 - ค่านี้"""
    if d is None:
        return math.nan
    top = [g for g in L2[:k] if gdims.get(g) is not None]
    return float(np.mean([fits(d, gdims[g], rule) for g in top])) if top else math.nan


def fit_table(preds: dict[str, dict], gdims: dict, sizes: dict[str, Dims], k: int = 5) -> pd.DataFrame:
    rows = []
    for img, p in preds.items():
        d = sizes.get(img)
        rows.append({"image_id": img, f"fit@{k}": fit_at_k(p["L2"], gdims, d, k, "footprint"),
                     f"fit@{k}_thesis": fit_at_k(p["L2"], gdims, d, k, "thesis")})
    return pd.DataFrame(rows)


def filter_recall(gt2: dict, thr: float, gdims: dict, sizes: dict[str, Dims], images: list[str], rule: str = "footprint",
                  tol: float = 0.0) -> dict:
    """สัดส่วนกลุ่ม positive (r ≥ thr) ที่ผ่านกฎ — เพดานของการกรอง: กลุ่มที่ผู้เชี่ยวชาญเลือกแต่ถูกกรองจะถูกดันลงท้าย"""
    keep = tot = 0
    per = []
    for img in images:
        d = sizes.get(img)
        pos = [g for g, r in gt2.get(img, {}).items() if r >= thr and g in gdims]
        if d is None or not pos:
            continue
        ok = [fits(d, gdims[g], rule, tol) for g in pos]
        keep += sum(ok)
        tot += len(ok)
        per.append(np.mean(ok))
    return {"rule": rule, "tol": tol, "pairs": tot, "pass_rate": keep / tot if tot else math.nan,
            "images": len(per), "images_all_filtered": int(sum(1 for x in per if x == 0))}
