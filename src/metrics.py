"""ตัวชี้วัดการประเมินผล (เฟส 2)

ทุกฟังก์ชันระดับภาพคืนค่าของภาพเดียว เพื่อให้ใช้ต่อกับ bootstrap/paired test ได้
ภาพที่ไม่มี positive เลย: Hit/P/R/MRR คืน NaN (ไม่นับตอนเฉลี่ย) ส่วน nDCG ยังคำนวณได้ถ้ามี r > 0

L1 (ประเภทกล่อง, multi-label): Jaccard, exact match, example-F1 รายภาพ + macro/micro-F1 ระดับชุดข้อมูล
L2/L3 (ranking): Hit@k, Precision@k, Recall@k, nDCG@k (gain = r แบบเชิงเส้น), MRR
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

KS = (1, 3, 5, 10)

# ---------------------------------------------------------------- ranking (L2, L3)


def hit_at_k(ranked: Sequence[str], positives: set[str], k: int) -> float:
    if not positives:
        return math.nan
    return float(any(x in positives for x in ranked[:k]))


def precision_at_k(ranked: Sequence[str], positives: set[str], k: int) -> float:
    if not positives:
        return math.nan
    return sum(x in positives for x in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], positives: set[str], k: int) -> float:
    if not positives:
        return math.nan
    return sum(x in positives for x in ranked[:k]) / len(positives)


def dcg(gains: Iterable[float]) -> float:
    return float(sum(g / math.log2(i + 2) for i, g in enumerate(gains)))


def ndcg_at_k(ranked: Sequence[str], rel: dict[str, float], k: int) -> float:
    """nDCG@k แบบให้คะแนนเป็นระดับ: gain ของแต่ละรายการ = r (สัดส่วนผู้เชี่ยวชาญที่เลือก)
    ideal = เรียง r ทั้งหมดของภาพนั้นจากมากไปน้อย (Järvelin & Kekäläinen, 2002)"""
    ideal = dcg(sorted(rel.values(), reverse=True)[:k])
    if ideal <= 0:
        return math.nan
    return dcg(rel.get(x, 0.0) for x in ranked[:k]) / ideal


def mrr(ranked: Sequence[str], positives: set[str]) -> float:
    if not positives:
        return math.nan
    for i, x in enumerate(ranked):
        if x in positives:
            return 1.0 / (i + 1)
    return 0.0


def ranking_metrics(ranked: Sequence[str], rel: dict[str, float], thr: float = 0.5, ks: Sequence[int] = KS) -> dict[str, float]:
    pos = {x for x, r in rel.items() if r >= thr}
    out = {}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(ranked, pos, k)
        out[f"p@{k}"] = precision_at_k(ranked, pos, k)
        out[f"r@{k}"] = recall_at_k(ranked, pos, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
    out["mrr"] = mrr(ranked, pos)
    out["n_pos"] = len(pos)
    return out


# ---------------------------------------------------------------- set (L1)


def jaccard(pred: set[str], true: set[str]) -> float:
    if not pred and not true:
        return 1.0
    return len(pred & true) / len(pred | true)


def exact_match(pred: set[str], true: set[str]) -> float:
    return float(pred == true)


def example_f1(pred: set[str], true: set[str]) -> float:
    if not pred and not true:
        return 1.0
    return 2 * len(pred & true) / (len(pred) + len(true))


def set_metrics(pred: set[str], true: set[str]) -> dict[str, float]:
    return {"jaccard": jaccard(pred, true), "exact": exact_match(pred, true), "f1": example_f1(pred, true)}


def per_label_counts(preds: Sequence[set[str]], trues: Sequence[set[str]], labels: Sequence[str]) -> np.ndarray:
    """คืน array (len(labels), 3) ของ TP, FP, FN ต่อ label"""
    idx = {l: i for i, l in enumerate(labels)}
    c = np.zeros((len(labels), 3), dtype=float)
    for p, t in zip(preds, trues):
        for l in p & t:
            c[idx[l], 0] += 1
        for l in p - t:
            if l in idx:
                c[idx[l], 1] += 1
        for l in t - p:
            if l in idx:
                c[idx[l], 2] += 1
    return c


def f1_from_counts(tp, fp, fn) -> float:
    d = 2 * tp + fp + fn
    return 2 * tp / d if d > 0 else math.nan


def macro_f1(preds, trues, labels) -> float:
    """ค่าเฉลี่ย F1 ของแต่ละ label ที่มีอยู่จริง (label ที่ไม่มีทั้งใน pred และ true ไม่นับ)"""
    c = per_label_counts(preds, trues, labels)
    f1s = [f1_from_counts(*row) for row in c if row.sum() > 0]
    return float(np.mean(f1s)) if f1s else math.nan


def micro_f1(preds, trues, labels) -> float:
    tp, fp, fn = per_label_counts(preds, trues, labels).sum(axis=0)
    return f1_from_counts(tp, fp, fn)


def per_label_f1(preds, trues, labels) -> dict[str, float]:
    c = per_label_counts(preds, trues, labels)
    return {l: f1_from_counts(*c[i]) for i, l in enumerate(labels)}
