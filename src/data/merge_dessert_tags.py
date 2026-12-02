"""1.2 รวม tag ชนิดขนมจากสมาชิก 2 คน คำนวณ Cohen's kappa และใช้คำตัดสินของคนที่สาม

ขั้นตอน
  1. สมาชิก 2 คนติด tag แยกกันด้วย annotate_tags() ใน notebooks/01_data.ipynb
     -> data/processed/annotations/tags_a.csv, tags_b.csv  (image_id, dessert_type)
  2. python -m src.data.merge_dessert_tags
     -> ได้ tags_to_adjudicate.csv (ภาพที่สองคนไม่ตรงกัน)
  3. คนที่สามตัดสินด้วย annotate_tags(annotator="c", only=tags_to_adjudicate) -> tags_c.csv
  4. รันข้อ 2 ซ้ำ -> dessert_tags.csv ครบทุกภาพ

ได้:  data/processed/dessert_tags.csv (image_id, tag_a, tag_b, agree, tag_c, dessert_type)
      data/processed/annotations/tags_to_adjudicate.csv
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .common import data_cfg, get_paths, load_cfg, natural_key, write_json


def _read_tags(path, valid: set[str]) -> pd.Series:
    df = pd.read_csv(path, dtype=str).dropna(subset=["image_id"])
    df = df.drop_duplicates("image_id", keep="last").set_index("image_id")["dessert_type"].str.strip()
    bad = df[~df.isin(valid)]
    if len(bad):
        raise SystemExit(f"{path}: พบชนิดขนมที่ไม่อยู่ในรายการ {sorted(set(bad))} (ใช้ได้: {sorted(valid)})")
    return df


def merge(tags_a: pd.Series, tags_b: pd.Series, tags_c: pd.Series | None, image_ids: list[str]) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame({"image_id": image_ids})
    df["tag_a"] = df.image_id.map(tags_a)
    df["tag_b"] = df.image_id.map(tags_b)
    both = df.tag_a.notna() & df.tag_b.notna()
    df["agree"] = both & (df.tag_a == df.tag_b)
    df["tag_c"] = df.image_id.map(tags_c) if tags_c is not None else None
    df["dessert_type"] = df.tag_a.where(df.agree, df.tag_c)
    stats = {
        "n_images": len(df),
        "tagged_a": int(df.tag_a.notna().sum()), "tagged_b": int(df.tag_b.notna().sum()),
        "tagged_both": int(both.sum()),
        "agreement": round(float(df.loc[both, "agree"].mean()), 4) if both.any() else None,
        "cohen_kappa": round(float(cohen_kappa_score(df.loc[both, "tag_a"], df.loc[both, "tag_b"])), 4) if both.sum() > 1 else None,
        "to_adjudicate": int((both & ~df.agree & df.dessert_type.isna()).sum()),
        "final_tagged": int(df.dessert_type.notna().sum()),
    }
    return df, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)
    valid = set(dcfg["dessert_categories"])
    ann = paths["annotations"]

    meta = pd.read_csv(paths["processed"] / "images_meta.csv")
    image_ids = sorted(meta.image_id, key=natural_key)
    a, b = dcfg["annotators"][:2]
    for x in (a, b):
        if not (ann / f"tags_{x}.csv").exists():
            raise SystemExit(f"ไม่พบ {ann / f'tags_{x}.csv'} — ให้ผู้ติด tag คนที่ '{x}' รัน annotate_tags(annotator='{x}') ก่อน")
    tags_c = _read_tags(ann / "tags_c.csv", valid) if (ann / "tags_c.csv").exists() else None
    df, stats = merge(_read_tags(ann / f"tags_{a}.csv", valid), _read_tags(ann / f"tags_{b}.csv", valid), tags_c, image_ids)

    todo = df[df.tag_a.notna() & df.tag_b.notna() & ~df.agree & df.dessert_type.isna()]
    todo[["image_id", "tag_a", "tag_b"]].to_csv(ann / "tags_to_adjudicate.csv", index=False)
    df.to_csv(paths["processed"] / "dessert_tags.csv", index=False)
    stats["distribution"] = {k: int(v) for k, v in df.dessert_type.value_counts().items()}
    write_json(stats, paths["processed"] / "dessert_tags_summary.json")

    print(f"ติด tag แล้ว: {a} {stats['tagged_a']}/{len(df)} · {b} {stats['tagged_b']}/{len(df)}")
    print(f"ตรงกัน {stats['agreement']} · Cohen's kappa {stats['cohen_kappa']}")
    print(f"รอคนที่สามตัดสิน {stats['to_adjudicate']} ภาพ (ดู {ann / 'tags_to_adjudicate.csv'})")
    print(f"ได้ชนิดขนมสุดท้าย {stats['final_tagged']}/{len(df)} ภาพ · {stats['distribution']}")
    missing = df[df.tag_a.isna() | df.tag_b.isna()].image_id.tolist()
    if missing:
        print(f"ยังติด tag ไม่ครบ {len(missing)} ภาพ เช่น {missing[:5]}")


if __name__ == "__main__":
    main()
