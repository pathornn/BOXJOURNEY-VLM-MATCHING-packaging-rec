"""Krippendorff's alpha สำหรับคะแนนของผู้ประเมินหลายคน (มีค่าว่างได้)

ข้อมูล: matrix ขนาด (ผู้ประเมิน × หน่วย) · NaN = ผู้ประเมินคนนั้นไม่ได้ให้คะแนนหน่วยนั้น
หน่วยที่มีคะแนน < 2 ค่าไม่นับ (ไม่มีคู่ให้เทียบ)

alpha = 1 - D_o / D_e  (Krippendorff, 2011 "Computing Krippendorff's Alpha-Reliability")
    D_o = ความต่างที่สังเกตได้ภายในหน่วย, D_e = ความต่างที่คาดเมื่อจับคู่แบบสุ่มจากทุกหน่วย
ระดับการวัด: nominal (ต่าง = 1), interval ((a-b)^2), ordinal (ระยะตามความถี่สะสมของค่า)
"""
from __future__ import annotations

import math

import numpy as np

LEVELS = ("nominal", "ordinal", "interval")


def _coincidence(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """คืน (ค่าที่พบ, coincidence matrix o[c, k])"""
    m = np.asarray(matrix, dtype=float)
    vals = np.unique(m[~np.isnan(m)])
    idx = {v: i for i, v in enumerate(vals)}
    o = np.zeros((len(vals), len(vals)))
    for u in range(m.shape[1]):
        col = m[:, u]
        col = col[~np.isnan(col)]
        n_u = len(col)
        if n_u < 2:
            continue
        cnt = np.zeros(len(vals))
        for v in col:
            cnt[idx[v]] += 1
        # คู่ (c, k) จากผู้ประเมินต่างคนกันในหน่วยเดียวกัน หารด้วย (n_u - 1)
        o += (np.outer(cnt, cnt) - np.diag(cnt)) / (n_u - 1)
    return vals, o


def _delta2(vals: np.ndarray, n_c: np.ndarray, level: str) -> np.ndarray:
    k = len(vals)
    if level == "nominal":
        return 1.0 - np.eye(k)
    if level == "interval":
        return (vals[:, None] - vals[None, :]) ** 2
    if level == "ordinal":
        d = np.zeros((k, k))
        for i in range(k):
            for j in range(k):
                lo, hi = min(i, j), max(i, j)
                d[i, j] = (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2.0) ** 2
        return d
    raise ValueError(f"level ต้องเป็น {LEVELS}")


def krippendorff_alpha(matrix, level: str = "ordinal") -> float:
    vals, o = _coincidence(matrix)
    if len(vals) < 2:
        return math.nan                           # ทุกคนให้ค่าเดียวกันหมด: alpha ไม่นิยาม
    n_c = o.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return math.nan
    d2 = _delta2(vals, n_c, level)
    d_o = (o * d2).sum() / n
    d_e = (np.outer(n_c, n_c) * d2).sum() / (n * (n - 1))
    return float(1.0 - d_o / d_e) if d_e > 0 else math.nan


def alpha_ci(matrix, level: str = "ordinal", n_boot: int = 2000, seed: int = 42, alpha: float = 0.05) -> tuple[float, float, float]:
    """(alpha, ขอบล่าง, ขอบบน) — bootstrap โดยสุ่มหน่วยซ้ำ (หน่วย = (ภาพ, กล่อง))"""
    m = np.asarray(matrix, dtype=float)
    est = krippendorff_alpha(m, level)
    rng = np.random.default_rng(seed)
    nu = m.shape[1]
    boots = []
    for _ in range(n_boot):
        b = krippendorff_alpha(m[:, rng.integers(0, nu, nu)], level)
        if not math.isnan(b):
            boots.append(b)
    if not boots:
        return (est, math.nan, math.nan)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return (est, float(lo), float(hi))


def interpret(a: float) -> str:
    """เกณฑ์ของ Krippendorff (2004): ≥ 0.800 เชื่อถือได้, 0.667–0.800 ใช้สรุปแบบระมัดระวัง"""
    if a is None or math.isnan(a):
        return "คำนวณไม่ได้"
    if a >= 0.8:
        return "เชื่อถือได้ (≥ 0.800)"
    if a >= 0.667:
        return "พอใช้ สรุปอย่างระมัดระวัง (0.667–0.800)"
    return "ต่ำ (< 0.667) — ผู้ประเมินเห็นไม่ตรงกัน"
