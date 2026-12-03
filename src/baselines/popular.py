"""B0 — แนะนำกลุ่มยอดนิยม (และ B-random เป็น sanity check)

B0: ในแต่ละรอบ k นับว่าแต่ละกลุ่ม/SKU/ประเภทเป็น positive (r >= 0.5) ในภาพ train fold กี่ภาพ
    แล้วให้ทุกภาพใน test fold k ได้อันดับเดียวกัน (เสมอกัน: ผลรวม r มากกว่าก่อน แล้วเรียงตาม ID)
    L1_pred = ประเภทที่เป็น positive ใน train >= 50% ของภาพ (ถ้าไม่มี ใช้อันดับ 1)
B-random: สุ่มอันดับใหม่ทุกภาพ (seed คงที่) — ใช้ดูว่าค่า metric "ระดับเดาสุ่ม" อยู่ที่เท่าไร
    เพราะ ground truth กว้าง (positive L2 มัธยฐาน 33 กลุ่มต่อภาพ) Hit@k ของการเดาสุ่มจึงไม่ใช่ 0

ใช้:  python -m src.baselines.popular            -> results/B0_*.csv
      python -m src.baselines.popular --random   -> results/B_random_*.csv
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np

from ..evaluation import EvalData, evaluate, load_eval_data, save_run


def _popularity(gt: dict, images: list[str], candidates: list[str], thr: float) -> list[str]:
    cnt, rsum = defaultdict(int), defaultdict(float)
    for img in images:
        for k, r in gt.get(img, {}).items():
            rsum[k] += r
            if r >= thr:
                cnt[k] += 1
    return sorted(candidates, key=lambda c: (-cnt[c], -rsum[c], c))


def run_b0(data: EvalData) -> dict[str, dict]:
    groups, skus = list(data.groups.group_id), list(data.skus.sku)
    preds = {}
    for k in range(data.n_folds):
        train = data.train_images(k)
        l1 = _popularity(data.gt1, train, data.box_types, data.thr)
        rate = {t: sum(data.gt1.get(i, {}).get(t, 0) >= data.thr for i in train) / len(train) for t in data.box_types}
        l1_pred = [t for t in l1 if rate[t] >= 0.5] or l1[:1]
        l2 = _popularity(data.gt2, train, groups, data.thr)
        l3 = _popularity(data.gt3, train, skus, data.thr)
        for img in data.fold_images(k):
            preds[img] = {"L1_rank": l1, "L1_pred": l1_pred, "L2": l2, "L3": l3}
    return preds


def run_random(data: EvalData, seed: int) -> dict[str, dict]:
    rng = np.random.default_rng(seed)
    groups, skus, types = list(data.groups.group_id), list(data.skus.sku), list(data.box_types)
    preds = {}
    for img in data.test_images + data.dev_images:
        l1 = list(rng.permutation(types))
        preds[img] = {"L1_rank": l1, "L1_pred": l1[:1], "L2": list(rng.permutation(groups)), "L3": list(rng.permutation(skus))}
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--random", action="store_true", help="รัน B-random แทน B0")
    args = ap.parse_args(argv)
    data = load_eval_data(args.config)
    seed = int(data.cfg.get("seed", 42))
    if args.random:
        method, preds, extra = "B_random", run_random(data, seed), {"seed": seed}
    else:
        method, preds, extra = "B0", run_b0(data), {"rule": "train-fold positive frequency", "train": "other 4 folds (no dev)"}
    per = evaluate(method, preds, data)
    out = save_run(method, preds, per, data, extra)
    print(f"{method}: {len(per)} ภาพ · L1 Jaccard {per.L1_jaccard.mean():.3f} · "
          f"L2 nDCG@5 {per['L2_ndcg@5'].mean():.3f} · L2 Hit@1 {per['L2_hit@1'].mean():.3f} · L3 nDCG@10 {per['L3_ndcg@10'].mean():.3f}")
    print(f"เขียน {out}")


if __name__ == "__main__":
    main()
