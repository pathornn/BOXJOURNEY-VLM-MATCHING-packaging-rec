"""1.3 สร้าง catalog กล่อง (4 ประเภทที่มีภาพ) และจัดกลุ่ม (ประเภท, ขนาด)

ใช้:  python -m src.data.build_catalog
ได้:  data/processed/catalog_skus.csv     หนึ่งแถวต่อ SKU
      data/processed/catalog_groups.csv   หนึ่งแถวต่อกลุ่ม (ประเภท, ขนาด) พร้อมภาพตัวแทน
      data/processed/catalog_report.md    สรุป + SKU ใน label ที่หาไม่เจอ

ภาพตัวแทน: ถ้ามี data/processed/annotations/rep_choices.csv (เลือกด้วยคนผ่าน annotate_reps)
จะใช้ค่านั้น ไม่อย่างนั้นเลือกอัตโนมัติ (ภาพที่ไม่ได้ใช้ซ้ำข้าม SKU และความละเอียดสูงสุด)
ควรรัน src.data.inventory ก่อน เพื่อให้มีข้อมูล md5/ขนาดภาพสำหรับเลือกอัตโนมัติ
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .common import (IMAGE_EXTS, TYPE_ABBR, data_cfg, ensure_dirs, get_paths, load_cfg, natural_key,
                     parse_size, read_json, size_flag)


def load_label_skus(paths: dict) -> list[str]:
    if not paths["labeled_df"].exists():
        return []
    cols = pd.read_csv(paths["labeled_df"], nrows=0).columns
    return [c for c in cols if c not in ("ID", "n")]


def build_sku_table(paths: dict, box_types: list[str], label_skus: set[str]) -> pd.DataFrame:
    ps = read_json(paths["package_structure"])
    inv_path = paths["inventory"] / "packaging_images.csv"
    inv = pd.read_csv(inv_path, dtype={"sku": str}) if inv_path.exists() else None

    rows = []
    for t in box_types:
        for size, skus in ps.get(t, {}).items():
            dims = parse_size(size)
            for sku, listed in skus.items():
                sku_dir = paths["packaging_dir"] / t / size / sku
                on_disk = sorted((p for p in sku_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS),
                                 key=lambda p: natural_key(p.name)) if sku_dir.exists() else []
                rows.append({
                    "sku": str(sku), "box_type": t, "size": size,
                    "W": dims[0] if dims else None, "L": dims[1] if dims else None, "H": dims[2] if dims else None,
                    "size_flag": size_flag(dims),
                    "n_images_listed": len(listed), "n_images_on_disk": len(on_disk),
                    "image_paths": ";".join(str(p) for p in on_disk),
                    "in_labels": str(sku) in label_skus,
                })
    df = pd.DataFrame(rows)
    df.attrs["inventory"] = inv
    return df


def _auto_rep(paths_str: str, inv: pd.DataFrame | None) -> str:
    cands = [p for p in paths_str.split(";") if p]
    if not cands:
        return ""
    if inv is None or not len(inv):
        return cands[0]
    sub = inv[inv["path"].isin(cands) & inv["ok"]]
    if not len(sub):
        return cands[0]
    sub = sub.assign(area=sub.width * sub.height, shared=(sub.md5_shared_skus > 1).astype(int))
    sub = sub.sort_values(["shared", "area", "bytes", "path"], ascending=[True, False, False, True])
    return str(sub.iloc[0]["path"])


def build_group_table(skus: pd.DataFrame, rep_choices: pd.DataFrame | None) -> pd.DataFrame:
    inv = skus.attrs.get("inventory")
    skus = skus.copy()
    # SKU ที่ขนาดเป็น placeholder (เช่น 1x1x1) ไม่ควรรวมกลุ่มกัน เพราะเป็นกล่องคนละแบบ -> แยกเป็นกลุ่มละ SKU
    skus["_gkey"] = skus["size"].where(skus["size_flag"] != "invalid", skus["size"] + "#" + skus["sku"])
    skus["_order"] = skus.apply(lambda r: (r.box_type, r.W or 0, r.L or 0, r.H or 0, r["_gkey"]), axis=1)
    groups = []
    counters: dict[str, int] = {}
    for (t, _gkey), g in sorted(skus.groupby(["box_type", "_gkey"]), key=lambda kv: kv[1]["_order"].iloc[0]):
        size = g["size"].iloc[0]
        counters[t] = counters.get(t, 0) + 1
        gid = f"{TYPE_ABBR.get(t, t[:2].upper())}-{counters[t]:03d}"
        g = g.sort_values("sku", key=lambda s: s.map(natural_key))
        all_imgs = ";".join(x for x in g["image_paths"] if x)
        groups.append({
            "group_id": gid, "box_type": t, "size": size,
            "W": g["W"].iloc[0], "L": g["L"].iloc[0], "H": g["H"].iloc[0], "size_flag": g["size_flag"].iloc[0],
            "n_skus": len(g), "skus": ";".join(g["sku"]),
            "n_skus_with_images": int((g.n_images_on_disk > 0).sum()),
            "n_images": int(g.n_images_on_disk.sum()),
            "n_label_skus": int(g.in_labels.sum()),
            "has_image": bool((g.n_images_on_disk > 0).any()),
            "rep_image_auto": _auto_rep(all_imgs, inv),
        })
    gdf = pd.DataFrame(groups)
    gdf["rep_image"] = gdf["rep_image_auto"]
    gdf["rep_source"] = gdf["rep_image"].map(lambda p: "auto" if p else "none")
    if rep_choices is not None and len(rep_choices):
        ch = rep_choices.drop_duplicates("group_id", keep="last").set_index("group_id")["rep_image"]
        m = gdf["group_id"].isin(ch.index)
        gdf.loc[m, "rep_image"] = gdf.loc[m, "group_id"].map(ch)
        gdf.loc[m, "rep_source"] = "manual"
    return gdf


def write_report(paths: dict, skus: pd.DataFrame, groups: pd.DataFrame, label_skus: list[str]) -> Path:
    in_cat = set(skus["sku"])
    missing = [s for s in label_skus if s not in in_cat]
    no_img = skus[(skus.in_labels) & (skus.n_images_on_disk == 0)]["sku"].tolist()
    L = ["# Catalog report", "", "| ประเภท | SKU | SKU ที่มีภาพ | ภาพ | กลุ่ม (ประเภท, ขนาด) | กลุ่มที่มีภาพ | SKU ใน label |",
         "|---|---|---|---|---|---|---|"]
    for t, g in skus.groupby("box_type"):
        gg = groups[groups.box_type == t]
        L.append(f"| {t} | {len(g)} | {(g.n_images_on_disk > 0).sum()} | {g.n_images_on_disk.sum()} | "
                 f"{len(gg)} | {gg.has_image.sum()} | {g.in_labels.sum()} |")
    L.append(f"| **รวม** | {len(skus)} | {(skus.n_images_on_disk > 0).sum()} | {skus.n_images_on_disk.sum()} | "
             f"{len(groups)} | {groups.has_image.sum()} | {skus.in_labels.sum()} |")
    L += ["", f"- SKU ในคอลัมน์ label ทั้งหมด: {len(label_skus)}",
          f"- SKU ใน label ที่ไม่อยู่ใน catalog 4 ประเภท: {len(missing)}" + (f" ({', '.join(missing[:30])})" if missing else ""),
          f"- SKU ใน label ที่ไม่มีภาพบนดิสก์: {len(no_img)}" + (f" ({', '.join(no_img[:30])}{' …' if len(no_img) > 30 else ''})" if no_img else ""),
          f"- ภาพที่ package_structure.json ระบุไว้แต่ไม่มีบนดิสก์: {int((skus.n_images_listed - skus.n_images_on_disk).clip(lower=0).sum())}",
          f"- ภาพตัวแทน: manual {int((groups.rep_source == 'manual').sum())} · auto {int((groups.rep_source == 'auto').sum())} · "
          f"ไม่มีภาพ {int((groups.rep_source == 'none').sum())}", "",
          "## ขนาดที่ควรตรวจ", "", "| SKU | ประเภท | ขนาด | ธง |", "|---|---|---|---|"]
    for _, r in skus[skus.size_flag != ""].iterrows():
        L.append(f"| {r.sku} | {r.box_type} | {r['size']} | {r.size_flag} |")
    out = paths["processed"] / "catalog_report.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)
    ensure_dirs(paths)

    label_skus = load_label_skus(paths)
    skus = build_sku_table(paths, dcfg["box_types"], set(label_skus))
    rep_path = paths["annotations"] / "rep_choices.csv"
    rep = pd.read_csv(rep_path, dtype=str) if rep_path.exists() else None
    groups = build_group_table(skus, rep)

    sku2group = {s: r.group_id for _, r in groups.iterrows() for s in r.skus.split(";")}
    skus["group_id"] = skus["sku"].map(sku2group)
    skus.drop(columns=["image_paths"]).to_csv(paths["processed"] / "catalog_skus.csv", index=False)
    groups.to_csv(paths["processed"] / "catalog_groups.csv", index=False)
    rpt = write_report(paths, skus, groups, label_skus)

    print(f"SKU {len(skus)} · มีภาพ {(skus.n_images_on_disk > 0).sum()} · กลุ่ม {len(groups)} (มีภาพ {groups.has_image.sum()})")
    print(f"ภาพตัวแทน manual {int((groups.rep_source == 'manual').sum())} / {int(groups.has_image.sum())} กลุ่ม")
    print(f"เขียน {rpt}")


if __name__ == "__main__":
    main()
