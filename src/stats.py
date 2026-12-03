"""สถิติสำหรับรายงานผล (เฟส 2)

- bootstrap_ci        95% CI ของค่าเฉลี่ยรายภาพ (หรือ statistic ใดๆ ผ่าน bootstrap_ci_fn)
- paired_bootstrap    ผลต่างระหว่าง 2 วิธีบนภาพชุดเดียวกัน + CI + p-value สองทาง
- wilcoxon_p          Wilcoxon signed-rank (ใช้กับ nDCG)
- mcnemar_p           McNemar แบบ exact (ใช้กับ Hit@k ซึ่งเป็น 0/1)
- holm                ปรับ p-value แบบ Holm–Bonferroni ภายในการทดลองเดียวกัน
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from scipy import stats as st

N_BOOT = 10_000


def _rng(seed: int):
    return np.random.default_rng(seed)


def bootstrap_ci(values: Sequence[float], n_boot: int = N_BOOT, alpha: float = 0.05, seed: int = 42) -> tuple[float, float, float]:
    """(ค่าเฉลี่ย, ขอบล่าง, ขอบบน) โดยตัด NaN ออกก่อน"""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (math.nan, math.nan, math.nan)
    idx = _rng(seed).integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return (float(v.mean()), float(lo), float(hi))


def bootstrap_ci_fn(n_items: int, fn: Callable[[np.ndarray], float], n_boot: int = N_BOOT, alpha: float = 0.05,
                    seed: int = 42) -> tuple[float, float, float]:
    """CI ของ statistic ระดับชุดข้อมูล (เช่น macro-F1): fn รับ array ของ index ภาพแล้วคืนค่า"""
    est = fn(np.arange(n_items))
    rng = _rng(seed)
    vals = np.array([fn(rng.integers(0, n_items, size=n_items)) for _ in range(n_boot)], dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return (float(est), math.nan, math.nan)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return (float(est), float(lo), float(hi))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = N_BOOT, alpha: float = 0.05,
                     seed: int = 42) -> dict[str, float]:
    """ผลต่าง mean(a) - mean(b) บนภาพที่มีค่าทั้งคู่"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    if len(d) == 0:
        return {"diff": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan, "n": 0}
    idx = _rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p)), "n": int(len(d))}


def wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    d = a[m] - b[m]
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    return float(st.wilcoxon(a[m], b[m], zero_method="wilcox").pvalue)


def mcnemar_p(a: Sequence[float], b: Sequence[float]) -> float:
    """exact McNemar: a, b เป็น 0/1 รายภาพ"""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m].astype(int), b[m].astype(int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(st.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)


def holm(pvals: Sequence[float]) -> list[float]:
    """Holm–Bonferroni: คืน p-value ที่ปรับแล้วตามลำดับเดิม (NaN คงเป็น NaN)"""
    p = np.asarray(pvals, dtype=float)
    ok = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out.tolist()
    order = np.argsort(pv)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pv[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out.tolist()
