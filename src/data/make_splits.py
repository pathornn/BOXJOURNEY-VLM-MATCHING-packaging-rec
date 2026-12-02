"""1.5 แบ่งข้อมูล: dev 30 ภาพ + 5-fold ของภาพที่เหลือ (stratified ตามชนิดขนม)

- dev: เลือกเฉพาะภาพที่มีผู้เลเบล >= dev_min_labelers คน, stratify ตามชนิดขนม
- ภาพที่เหลือแบ่ง n_folds fold แบบ StratifiedKFold ตามชนิดขนม
- ชนิดที่มีภาพน้อยเกินจะรวมเป็น "_rare" เฉพาะตอน stratify (ไม่เปลี่ยน tag จริง)
- แบ่งตามภาพต้นฉบับ (ไม่มีภาพ augment ในงานนี้) ทุกวิธีใช้ split เดียวกัน

ใช้:  python -m src.data.make_splits            (ต้องมี dessert_tags.csv ครบทุกภาพ)
ได้:  data/processed/splits.json
"""
from __future__ import annotations

import argparse
from collections import Counter

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from .common import data_cfg, get_paths, load_cfg, natural_key, write_json


def _collapse_rare(labels: pd.Series, min_count: int) -> pd.Series:
    vc = labels.value_counts()
    rare = vc[vc < min_count].index
    return labels.where(~labels.isin(rare), "_rare")


def make_splits(meta: pd.DataFrame, tags: pd.Series, dev_size: int, min_labelers: int, n_folds: int, seed: int) -> dict:
    df = meta[["image_id", "n_labelers"]].copy()
    df["dessert_type"] = df.image_id.map(tags)
    if df.dessert_type.isna().any():
        miss = df[df.dessert_type.isna()].image_id.tolist()
        raise ValueError(f"ภาพยังไม่มีชนิดขนม {len(miss)} ภาพ เช่น {miss[:5]} — ทำ merge_dessert_tags ให้ครบก่อน")

    eligible = df[df.n_labelers >= min_labelers].reset_index(drop=True)
    strat_dev = _collapse_rare(eligible.dessert_type, 2)
    if (strat_dev == "_rare").sum() == 1:   # ถ้า _rare มีภาพเดียวก็ stratify ไม่ได้ ให้รวมกับชนิดที่น้อยที่สุด
        smallest = strat_dev[strat_dev != "_rare"].value_counts().idxmin()
        strat_dev = strat_dev.replace("_rare", smallest)
    _, dev = train_test_split(eligible, test_size=dev_size, stratify=strat_dev, random_state=seed)
    dev_ids = sorted(dev.image_id, key=natural_key)

    rest = df[~df.image_id.isin(dev_ids)].sort_values("image_id", key=lambda s: s.map(natural_key)).reset_index(drop=True)
    strat = _collapse_rare(rest.dessert_type, n_folds)
    if (strat == "_rare").sum() and (strat == "_rare").sum() < n_folds:
        smallest = strat[strat != "_rare"].value_counts().idxmin()
        strat = strat.replace("_rare", smallest)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = {}
    for k, (_, test_idx) in enumerate(skf.split(rest, strat)):
        folds[str(k)] = sorted(rest.loc[test_idx, "image_id"], key=natural_key)

    out = {
        "seed": seed, "dev_size": dev_size, "dev_min_labelers": min_labelers, "n_folds": n_folds,
        "dev": dev_ids, "folds": folds,
        "counts": {
            "dev": dict(Counter(df.set_index("image_id").loc[dev_ids, "dessert_type"])),
            **{f"fold_{k}": dict(Counter(df.set_index("image_id").loc[v, "dessert_type"])) for k, v in folds.items()},
        },
    }
    validate(out, set(df.image_id))
    return out


def validate(splits: dict, all_ids: set[str]) -> None:
    seen = Counter(splits["dev"])
    for v in splits["folds"].values():
        seen.update(v)
    dup = [k for k, c in seen.items() if c > 1]
    assert not dup, f"ภาพซ้ำข้าม dev/fold: {dup[:5]}"
    assert set(seen) == all_ids, f"ภาพไม่ครบ: ขาด {sorted(all_ids - set(seen))[:5]}"
    assert len(splits["dev"]) == splits["dev_size"], "dev ไม่ครบตามที่ตั้ง"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)

    meta = pd.read_csv(paths["processed"] / "images_meta.csv")
    tags_path = paths["processed"] / "dessert_tags.csv"
    if not tags_path.exists():
        raise SystemExit("ไม่พบ dessert_tags.csv — ติด tag ชนิดขนมและรัน merge_dessert_tags ก่อน")
    tags = pd.read_csv(tags_path, dtype=str).set_index("image_id")["dessert_type"]
    splits = make_splits(meta, tags, int(dcfg["dev_size"]), int(dcfg["dev_min_labelers"]),
                         int(dcfg["n_folds"]), int(cfg.get("seed", 42)))
    write_json(splits, paths["processed"] / "splits.json")

    print(f"dev {len(splits['dev'])} ภาพ · " + " · ".join(f"fold {k}: {len(v)}" for k, v in splits["folds"].items()))
    for k, v in splits["counts"].items():
        print(f"  {k}: {v}")
    print(f"เขียน {paths['processed'] / 'splits.json'} (seed {splits['seed']})")


if __name__ == "__main__":
    main()
