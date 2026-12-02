"""1.1 ตรวจข้อมูลดิบ: นับไฟล์, ขนาด, ภาพเปิดได้ไหม, ภาพซ้ำ แล้วเขียน data_inventory.md

ใช้:  python -m src.data.inventory
ได้:  data/processed/inventory/bakery_images.csv
      data/processed/inventory/packaging_images.csv
      data/processed/data_inventory.md
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

from .common import (IMAGE_EXTS, data_cfg, ensure_dirs, get_paths, key_to_image_id,
                     load_cfg, md5_of, natural_key, read_json)

EXPECTED_RAW = ["images", "user_state.json", "labeled_df.csv", "package_structure.json", "packaging_data.json"]
FORBIDDEN_RAW = ["augmented_images", "labeled_majority_aug.csv", "labeled_df_majority.csv", "product_features.json",
                 "bakery_images.json", "package_structure_without_image.json", "packaging_id.json"]


def _image_info(path: Path) -> dict:
    info = {"path": str(path), "bytes": path.stat().st_size, "md5": md5_of(path),
            "width": None, "height": None, "mode": None, "ok": True, "error": ""}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            info["width"], info["height"], info["mode"] = im.width, im.height, im.mode
            im.load()
    except Exception as e:  # noqa: BLE001
        info["ok"], info["error"] = False, f"{type(e).__name__}: {e}"
    return info


def scan_bakery(paths: dict) -> pd.DataFrame:
    labeled = set()
    if paths["user_state"].exists():
        for u in read_json(paths["user_state"]):
            labeled |= {key_to_image_id(k) for k in u.get("labels", {})}
    files = sorted((p for p in paths["bakery_dir"].glob("*") if p.suffix.lower() in IMAGE_EXTS),
                   key=lambda p: natural_key(p.name))
    rows = []
    for p in files:
        r = _image_info(p)
        r["image_id"] = p.name
        r["has_label"] = p.name in labeled
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        dup = df["md5"].map(df["md5"].value_counts())
        df["dup_group_size"] = dup
    missing = sorted(labeled - set(df.get("image_id", [])), key=natural_key)
    df.attrs["labeled_but_missing"] = missing
    return df


def scan_packaging(paths: dict, box_types: list[str]) -> pd.DataFrame:
    rows = []
    for t in box_types:
        base = paths["packaging_dir"] / t
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.suffix.lower() not in IMAGE_EXTS:
                continue
            rel = p.relative_to(paths["packaging_dir"]).parts  # (type, size, sku, file)
            r = _image_info(p)
            r.update({"box_type": rel[0], "size": rel[1] if len(rel) > 3 else "",
                      "sku": rel[2] if len(rel) > 3 else "", "file": p.name})
            rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        # ภาพเดียวกัน (md5 เดียวกัน) ที่ใช้ซ้ำข้ามหลาย SKU มักเป็นภาพกลาง/โลโก้ ไม่ควรใช้เป็นภาพตัวแทน
        n_sku = df.groupby("md5")["sku"].nunique()
        df["md5_shared_skus"] = df["md5"].map(n_sku)
    return df


def write_markdown(paths: dict, bakery: pd.DataFrame, pkg: pd.DataFrame, box_types: list[str]) -> Path:
    raw = paths["raw"]
    present = sorted(p.name for p in raw.iterdir()) if raw.exists() else []
    missing = [x for x in EXPECTED_RAW if x not in present]
    leftover = [x for x in FORBIDDEN_RAW if (raw / x).exists() or any(raw.rglob(x))]

    def fsize(p: Path) -> str:
        if p.is_dir():
            n = sum(1 for q in p.rglob("*") if q.is_file())
            b = sum(q.stat().st_size for q in p.rglob("*") if q.is_file())
            return f"โฟลเดอร์ {n:,} ไฟล์, {b / 1e6:,.1f} MB"
        return f"{p.stat().st_size / 1e3:,.1f} KB"

    L = [f"# Data inventory", "", f"สร้างเมื่อ {datetime.now():%Y-%m-%d %H:%M} ด้วย `python -m src.data.inventory`", ""]
    L += ["## ไฟล์ใน data/raw", "", "| รายการ | ขนาด | ที่มา |", "|---|---|---|"]
    source = {
        "images": "ภาพขนม (images/bakery) และภาพกล่อง (images/packaging/<ประเภท>/<ขนาด>/<SKU>) จาก BoxJourney_2026-08-30",
        "user_state.json": "label รายผู้เชี่ยวชาญ (6 คน) จากเครื่องมือเลเบลของงานต้นแบบ",
        "labeled_df.csv": "จำนวนโหวตต่อ (ภาพ, SKU) ที่งานต้นแบบนับจาก user_state.json",
        "package_structure.json": "catalog กล่องทั้งหมด 9 ประเภท: ประเภท > ขนาด > SKU > ชื่อไฟล์ภาพ",
        "packaging_data.json": "SKU ที่ปรากฏในคอลัมน์ label (subset ของ catalog)",
    }
    for name in present:
        L.append(f"| `{name}` | {fsize(raw / name)} | {source.get(name, '-')} |")
    L += ["", f"- ไฟล์ที่คาดว่าต้องมีแต่ไม่พบ: {', '.join(missing) or '-'}",
          f"- ไฟล์จากงานต้นแบบที่ไม่ควรอยู่ใน raw: {', '.join(leftover) or '-'}",
          "- ไฟล์ที่ตั้งใจไม่ใช้ (ผลประมวลผลของงานต้นแบบ): " + ", ".join(f"`{x}`" for x in FORBIDDEN_RAW), ""]

    L += ["## ภาพขนม", ""]
    if len(bakery):
        ok = bakery[bakery.ok]
        dims = Counter(zip(ok.width, ok.height))
        L += [f"- จำนวนไฟล์: {len(bakery)} · เปิดได้: {len(ok)} · เสีย: {(~bakery.ok).sum()}",
              f"- มี label: {int(bakery.has_label.sum())} · ไม่มี label: {int((~bakery.has_label).sum())}"
              + (f" ({', '.join(bakery.loc[~bakery.has_label, 'image_id'])})" if (~bakery.has_label).any() else ""),
              f"- มี label แต่ไม่พบไฟล์: {', '.join(bakery.attrs.get('labeled_but_missing', [])) or '-'}",
              f"- ขนาดภาพ (กว้าง×สูง) ที่พบบ่อย: " + ", ".join(f"{w}×{h} ({n})" for (w, h), n in dims.most_common(5)),
              f"- กว้างต่ำสุด–สูงสุด: {ok.width.min()}–{ok.width.max()} px · สูง {ok.height.min()}–{ok.height.max()} px",
              f"- ภาพที่ไฟล์ซ้ำกัน (md5 เดียวกัน): {int((bakery.dup_group_size > 1).sum())} ไฟล์"]
        dups = bakery[bakery.dup_group_size > 1].groupby("md5")["image_id"].apply(list)
        for ids in dups:
            L.append(f"  - {', '.join(ids)}")
    L.append("")

    L += ["## ภาพกล่อง", "", "| ประเภท | SKU ที่มีภาพ | ภาพ | เสีย | ภาพที่ใช้ซ้ำข้าม SKU |", "|---|---|---|---|---|"]
    for t in box_types:
        sub = pkg[pkg.box_type == t] if len(pkg) else pkg
        if not len(sub):
            L.append(f"| {t} | 0 | 0 | 0 | 0 |")
            continue
        L.append(f"| {t} | {sub.sku.nunique()} | {len(sub)} | {(~sub.ok).sum()} | {(sub.md5_shared_skus > 1).sum()} |")
    if len(pkg):
        L += ["", f"รวม {pkg.sku.nunique()} SKU, {len(pkg)} ภาพ"]
    out = paths["processed"] / "data_inventory.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)
    ensure_dirs(paths)

    bakery = scan_bakery(paths)
    bakery.to_csv(paths["inventory"] / "bakery_images.csv", index=False)
    pkg = scan_packaging(paths, dcfg["box_types"])
    pkg.to_csv(paths["inventory"] / "packaging_images.csv", index=False)
    md = write_markdown(paths, bakery, pkg, dcfg["box_types"])

    print(f"ภาพขนม {len(bakery)} ไฟล์ (เสีย {(~bakery.ok).sum() if len(bakery) else 0})")
    print(f"ภาพกล่อง {len(pkg)} ไฟล์ · {pkg.sku.nunique() if len(pkg) else 0} SKU (เสีย {(~pkg.ok).sum() if len(pkg) else 0})")
    print(f"เขียน {md}")


if __name__ == "__main__":
    main()
