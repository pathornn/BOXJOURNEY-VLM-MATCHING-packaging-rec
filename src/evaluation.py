"""โหลด ground truth / splits / catalog และประเมินผลการจัดอันดับของทุกวิธีด้วยโปรโตคอลเดียวกัน

รูปแบบผลทำนายที่ทุกวิธีต้องส่งมา (หนึ่งรายการต่อภาพ):
    {"L1_rank": [ประเภท...เรียงจากเหมาะสุด], "L1_pred": [ประเภทที่ทำนายว่าเหมาะ],
     "L2": [group_id...เรียงทั้งหมด], "L3": [sku...เรียงทั้งหมด]}

candidate ระดับ L2/L3 = เฉพาะกลุ่ม/SKU ที่มีภาพ (ระบบแนะนำได้เฉพาะของที่มีภาพ)
รายงานผลบนภาพใน test fold ทั้ง 5 fold รวมกัน (171 ภาพ) ไม่รวม dev
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .data.common import data_cfg, get_paths, load_cfg, natural_key
from .metrics import KS, ranking_metrics, set_metrics


@dataclass
class EvalData:
    cfg: dict
    paths: dict
    thr: float
    box_types: list[str]
    gt1: dict[str, dict[str, float]]
    gt2: dict[str, dict[str, float]]
    gt3: dict[str, dict[str, float]]
    meta: pd.DataFrame
    splits: dict
    groups: pd.DataFrame          # เฉพาะกลุ่มที่มีภาพ
    skus: pd.DataFrame            # เฉพาะ SKU ที่มีภาพ
    fold_of: dict[str, int] = field(default_factory=dict)

    @property
    def test_images(self) -> list[str]:
        return sorted(self.fold_of, key=natural_key)

    def fold_images(self, k: int) -> list[str]:
        return list(self.splits["folds"][str(k)])

    def train_images(self, k: int) -> list[str]:
        """train fold ของรอบ k = fold อื่นทั้งหมด (ไม่รวม dev และไม่รวม fold k)"""
        return [x for j, v in self.splits["folds"].items() if int(j) != k for x in v]

    @property
    def dev_images(self) -> list[str]:
        return list(self.splits["dev"])

    @property
    def n_folds(self) -> int:
        return len(self.splits["folds"])


def _gt_dict(df: pd.DataFrame, key: str) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for img, k, r in zip(df.image_id, df[key].astype(str), df.r):
        out.setdefault(img, {})[k] = float(r)
    return out


def load_eval_data(config: str | Path = "config.yaml") -> EvalData:
    cfg = load_cfg(config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)
    P = paths["processed"]
    need = ["ground_truth_L1.csv", "ground_truth_L2.csv", "ground_truth_L3.csv", "images_meta.csv", "splits.json",
            "catalog_groups.csv", "catalog_skus.csv"]
    missing = [f for f in need if not (P / f).exists()]
    if missing:
        raise SystemExit(f"ไม่พบไฟล์จากเฟส 1: {missing} — รัน notebooks/01_data.ipynb ให้ครบก่อน")
    groups = pd.read_csv(P / "catalog_groups.csv")
    skus = pd.read_csv(P / "catalog_skus.csv", dtype={"sku": str})
    splits = json.loads((P / "splits.json").read_text(encoding="utf-8"))
    fold_of = {x: int(k) for k, v in splits["folds"].items() for x in v}
    return EvalData(
        cfg=cfg, paths=paths, thr=float(dcfg["positive_threshold"]), box_types=list(dcfg["box_types"]),
        gt1=_gt_dict(pd.read_csv(P / "ground_truth_L1.csv"), "box_type"),
        gt2=_gt_dict(pd.read_csv(P / "ground_truth_L2.csv"), "group_id"),
        gt3=_gt_dict(pd.read_csv(P / "ground_truth_L3.csv", dtype={"sku": str}), "sku"),
        meta=pd.read_csv(P / "images_meta.csv"), splits=splits,
        groups=groups[groups.has_image].reset_index(drop=True),
        skus=skus[skus.n_images_on_disk > 0].reset_index(drop=True),
        fold_of=fold_of,
    )


def evaluate(method: str, preds: dict[str, dict], data: EvalData, images: list[str] | None = None) -> pd.DataFrame:
    """คืนตารางรายภาพ: หนึ่งแถวต่อภาพ, คอลัมน์ L1_* / L2_* / L3_*"""
    images = images if images is not None else data.test_images
    single = dict(zip(data.meta.image_id, data.meta.single_labeler))
    rows = []
    for img in images:
        if img not in preds:
            raise KeyError(f"{method}: ไม่มีผลทำนายของ {img}")
        p = preds[img]
        true1 = {t for t, r in data.gt1.get(img, {}).items() if r >= data.thr}
        pred1 = set(p.get("L1_pred", []))
        row = {"method": method, "image_id": img, "fold": data.fold_of.get(img, -1), "single_labeler": bool(single.get(img, False)),
               "L1_true": ";".join(sorted(true1)), "L1_pred": ";".join(sorted(pred1))}
        row.update({f"L1_{k}": v for k, v in set_metrics(pred1, true1).items()})
        if p.get("L1_rank"):
            r1 = ranking_metrics(p["L1_rank"], data.gt1.get(img, {}), data.thr, ks=(1,))
            row.update({"L1_hit@1": r1["hit@1"], "L1_mrr": r1["mrr"]})
        for lvl, gt in (("L2", data.gt2), ("L3", data.gt3)):
            if p.get(lvl):
                row.update({f"{lvl}_{k}": v for k, v in ranking_metrics(p[lvl], gt.get(img, {}), data.thr, KS).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def save_run(method: str, preds: dict[str, dict], per_image: pd.DataFrame, data: EvalData, extra: dict | None = None) -> Path:
    """เขียน results/<method>_per_image.csv, results/rankings/<method>.json และ results/<method>_config.json"""
    R = Path(data.cfg.get("paths", {}).get("results", "results"))
    (R / "rankings").mkdir(parents=True, exist_ok=True)
    per_image.to_csv(R / f"{method}_per_image.csv", index=False)
    with open(R / "rankings" / f"{method}.json", "w", encoding="utf-8") as f:
        json.dump(preds, f, ensure_ascii=False)
    if extra is not None:
        with open(R / f"{method}_config.json", "w", encoding="utf-8") as f:
            json.dump(extra, f, ensure_ascii=False, indent=2)
    return R / f"{method}_per_image.csv"
