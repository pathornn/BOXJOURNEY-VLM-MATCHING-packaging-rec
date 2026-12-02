"""1.6 ขนาดขนม (ใช้ใน E4): รวมค่าประมาณของสมาชิก 2 คน + สร้างชุดขนาดที่มี noise

ขั้นตอน
  1. python -m src.data.make_sizes --write-reference
     -> data/processed/dessert_size_reference.csv  ตารางขนาดมาตรฐานแต่ละชนิด (ร่าง ทีมต้องตรวจ/แก้)
  2. สมาชิก 2 คนประมาณ กว้าง × ยาว × สูง (ซม.) ทุกภาพแยกกันด้วย annotate_sizes()
     -> data/processed/annotations/sizes_a.csv, sizes_b.csv  (image_id, W, L, H)
  3. python -m src.data.make_sizes
     -> data/processed/dessert_sizes.csv

คอลัมน์ผลลัพธ์: W, L, H (ค่าเฉลี่ย 2 คน), *_a, *_b, abs_diff_* , rel_diff_max (ความต่างสัมพัทธ์สูงสุด),
               W_noisy, L_noisy, H_noisy (คูณแต่ละด้านด้วย U(1-size_noise, 1+size_noise), seed คงที่)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .common import data_cfg, get_paths, load_cfg, natural_key, write_json

# ร่างขนาดอ้างอิง (ซม.) ต่อ 1 ชิ้น/1 ก้อน — ทีมต้องตรวจและแก้ก่อนใช้จริง
REFERENCE_DRAFT = [
    # code,     ชื่อ,        W_min, W_max, H_min, H_max, หมายเหตุ
    ("cake", "เค้กก้อน", 15, 25, 6, 12, "1 ปอนด์ ~15–18 ซม., 2 ปอนด์ ~20–22 ซม.; ชิ้นเค้กให้ใช้ขนาดชิ้นจริง"),
    ("cupcake", "คัพเค้ก", 6, 8, 5, 9, "ฐานถ้วย ~5–6 ซม.; ความสูงรวมครีม"),
    ("cookie", "คุกกี้", 5, 9, 0.8, 2, "ต่อชิ้น; ถ้าเป็นกอง/ชุด ให้ประมาณขนาดรวมที่ต้องใส่กล่อง"),
    ("donut", "โดนัท", 8, 10, 3, 4.5, ""),
    ("bread", "ขนมปัง", 10, 30, 6, 12, "ก้อนกลม/ครัวซองต์/โลฟต่างกันมาก ให้ดูวัตถุอ้างอิงในภาพ"),
    ("macaron", "มาการอง", 4, 5, 2, 2.5, "ต่อชิ้น"),
    ("pie_tart", "พาย/ทาร์ต", 7, 25, 2, 5, "ทาร์ตชิ้นเล็ก ~7–10 ซม., พายทั้งถาด ~20–25 ซม."),
    ("pastry_bun", "ขนมเปี๊ยะ", 5, 10, 2, 4, "ไซซ์เล็ก ~5 ซม., ไซซ์ใหญ่ ~8–10 ซม."),
    ("luk_chup", "ลูกชุบ", 1.5, 3, 1.5, 3, "ต่อลูก; มักขายเป็นชุดหลายลูก ให้ประมาณขนาดรวม"),
    ("cream_puff", "ชูครีม", 4, 7, 3, 5, "ต่อลูก"),
    ("brownie", "บราวนี่", 5, 8, 2, 4, "ต่อชิ้น; ทั้งถาด ~20×20 ซม."),
    ("other", "อื่นๆ", None, None, None, None, "ประมาณจากวัตถุอ้างอิงในภาพ"),
]


def write_reference(path) -> None:
    df = pd.DataFrame(REFERENCE_DRAFT, columns=["code", "name_th", "W_min_cm", "W_max_cm", "H_min_cm", "H_max_cm", "note"])
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _read_sizes(path) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates("image_id", keep="last").set_index("image_id")
    for c in ("W", "L", "H"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df[(df[["W", "L", "H"]] <= 0).any(axis=1) | df[["W", "L", "H"]].isna().any(axis=1)]
    if len(bad):
        raise SystemExit(f"{path}: ขนาดผิด/ว่าง {len(bad)} ภาพ เช่น {bad.index[:5].tolist()}")
    return df[["W", "L", "H"]]


def combine(a: pd.DataFrame, b: pd.DataFrame, image_ids: list[str], noise: float, seed: int) -> tuple[pd.DataFrame, dict]:
    df = pd.DataFrame(index=pd.Index(image_ids, name="image_id"))
    for c in ("W", "L", "H"):
        df[f"{c}_a"], df[f"{c}_b"] = a[c].reindex(image_ids), b[c].reindex(image_ids)
        df[c] = df[[f"{c}_a", f"{c}_b"]].mean(axis=1, skipna=False).round(2)
        df[f"abs_diff_{c}"] = (df[f"{c}_a"] - df[f"{c}_b"]).abs().round(2)
    rel = pd.concat([df[f"abs_diff_{c}"] / df[c] for c in ("W", "L", "H")], axis=1)
    df["rel_diff_max"] = rel.max(axis=1).round(3)
    rng = np.random.default_rng(seed)
    factors = rng.uniform(1 - noise, 1 + noise, size=(len(df), 3))
    for i, c in enumerate(("W", "L", "H")):
        df[f"{c}_noisy"] = (df[c] * factors[:, i]).round(2)
    complete = df[["W", "L", "H"]].notna().all(axis=1)
    stats = {
        "n_images": len(df), "complete": int(complete.sum()),
        "mean_abs_diff_cm": {c: round(float(df.loc[complete, f"abs_diff_{c}"].mean()), 2) for c in ("W", "L", "H")} if complete.any() else None,
        "median_rel_diff_max": round(float(df.loc[complete, "rel_diff_max"].median()), 3) if complete.any() else None,
        "images_rel_diff_over_50pct": int((df.rel_diff_max > 0.5).sum()),
        "noise": noise, "seed": seed,
    }
    return df.reset_index(), stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--write-reference", action="store_true", help="เขียนร่างตารางขนาดมาตรฐานแล้วจบ")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)

    if args.write_reference:
        out = paths["processed"] / "dessert_size_reference.csv"
        if out.exists():
            raise SystemExit(f"{out} มีอยู่แล้ว (ไม่เขียนทับ เผื่อทีมแก้ไว้)")
        write_reference(out)
        print(f"เขียนร่าง {out} — ตรวจและแก้ค่าก่อนเริ่มประมาณขนาด")
        return

    ann = paths["annotations"]
    a_name, b_name = dcfg["annotators"][:2]
    for x in (a_name, b_name):
        if not (ann / f"sizes_{x}.csv").exists():
            raise SystemExit(f"ไม่พบ {ann / f'sizes_{x}.csv'} — ให้คนที่ '{x}' รัน annotate_sizes(annotator='{x}') ก่อน")
    meta = pd.read_csv(paths["processed"] / "images_meta.csv")
    image_ids = sorted(meta.image_id, key=natural_key)
    df, stats = combine(_read_sizes(ann / f"sizes_{a_name}.csv"), _read_sizes(ann / f"sizes_{b_name}.csv"),
                        image_ids, float(dcfg["size_noise"]), int(cfg.get("seed", 42)))
    df.to_csv(paths["processed"] / "dessert_sizes.csv", index=False)
    write_json(stats, paths["processed"] / "dessert_sizes_summary.json")
    print(f"ขนาดครบ {stats['complete']}/{stats['n_images']} ภาพ · ต่างเฉลี่ย (ซม.) {stats['mean_abs_diff_cm']}")
    print(f"ภาพที่สองคนประมาณต่างกันเกิน 50%: {stats['images_rel_diff_over_50pct']} (ควรคุยกันแล้วแก้ก่อนใช้)")


if __name__ == "__main__":
    main()
