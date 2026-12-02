"""1.4 สร้าง ground truth 3 ระดับจาก label รายผู้เชี่ยวชาญ (user_state.json)

    n  = จำนวนผู้เชี่ยวชาญที่เลเบลภาพนั้น
    L3 (SKU)                 r = สัดส่วนผู้เชี่ยวชาญที่เลือก SKU นั้น
    L2 (กลุ่ม ประเภท+ขนาด)   r = สัดส่วนผู้เชี่ยวชาญที่เลือก SKU ใดก็ได้ในกลุ่ม
    L1 (ประเภท)              r = สัดส่วนผู้เชี่ยวชาญที่เลือก SKU ใดก็ได้ในประเภท
    positive = r >= positive_threshold (ค่าเริ่มต้น 0.5)

ใช้:  python -m src.data.build_ground_truth      (ต้องรัน build_catalog ก่อน)
ได้:  data/processed/ground_truth_L1.csv, ground_truth_L2.csv, ground_truth_L3.csv
      (รูปแบบยาว: เก็บเฉพาะแถวที่ r > 0)
      data/processed/images_meta.csv   หนึ่งแถวต่อภาพ: n, ผู้เลเบล, จำนวน positive แต่ละระดับ
      data/processed/ground_truth_summary.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import pandas as pd

from .common import data_cfg, ensure_dirs, get_paths, key_to_image_id, load_cfg, natural_key, read_json, write_json


def per_expert_labels(user_state: list[dict]) -> dict[str, dict[str, set[str]]]:
    """{image_id: {username: {sku, ...}}} — ภาพที่อยู่ใน labels นับว่าผู้นั้นเลเบลแล้ว แม้รายการว่าง"""
    out: dict[str, dict[str, set[str]]] = defaultdict(dict)
    for u in user_state:
        for key, skus in u.get("labels", {}).items():
            out[key_to_image_id(key)][u["username"]] = set(map(str, skus))
    return dict(out)


def check_against_labeled_df(labels: dict, labeled_df: pd.DataFrame) -> list[str]:
    """เทียบจำนวนโหวตที่นับเองกับ labeled_df.csv ของงานต้นแบบ คืนรายการที่ไม่ตรง"""
    problems = []
    df = labeled_df.set_index("ID")
    sku_cols = [c for c in df.columns if c != "n"]
    if set(df.index) != set(labels):
        problems.append(f"ชุดภาพไม่ตรง: เฉพาะใน labeled_df {sorted(set(df.index) - set(labels))[:5]}, "
                        f"เฉพาะใน user_state {sorted(set(labels) - set(df.index))[:5]}")
    for img, per_user in labels.items():
        if img not in df.index:
            continue
        mine = defaultdict(int)
        for skus in per_user.values():
            for s in skus:
                mine[s] += 1
        row = df.loc[img, sku_cols]
        diff = [s for s in sku_cols if int(row[s]) != mine.get(s, 0)]
        extra = [s for s in mine if s not in sku_cols]
        if diff or extra:
            problems.append(f"{img}: โหวตไม่ตรง {len(diff)} SKU, SKU นอกคอลัมน์ {extra[:5]}")
    return problems


def build(labels: dict, skus: pd.DataFrame, thr: float):
    sku_type = dict(zip(skus.sku.astype(str), skus.box_type))
    sku_group = dict(zip(skus.sku.astype(str), skus.group_id))
    group_type = dict(zip(skus.group_id, skus.box_type))
    unknown = set()
    rows = {1: [], 2: [], 3: []}
    meta = []
    for img in sorted(labels, key=natural_key):
        per_user = labels[img]
        n = len(per_user)
        votes = {1: defaultdict(int), 2: defaultdict(int), 3: defaultdict(int)}
        for skus_u in per_user.values():
            types_u, groups_u = set(), set()
            for s in skus_u:
                if s not in sku_type:
                    unknown.add(s)
                    continue
                votes[3][s] += 1
                types_u.add(sku_type[s])
                groups_u.add(sku_group[s])
            for t in types_u:
                votes[1][t] += 1
            for g in groups_u:
                votes[2][g] += 1
        for level, key in ((1, "box_type"), (2, "group_id"), (3, "sku")):
            for k, v in votes[level].items():
                r = v / n
                row = {"image_id": img, key: k, "votes": v, "n": n, "r": round(r, 6), "positive": r >= thr}
                if level == 2:
                    row["box_type"] = group_type[k]
                if level == 3:
                    row.update({"group_id": sku_group[k], "box_type": sku_type[k]})
                rows[level].append(row)
        meta.append({
            "image_id": img, "n_labelers": n, "labelers": ";".join(sorted(per_user)),
            "single_labeler": n == 1,
            "n_empty_labels": sum(1 for s in per_user.values() if not s),
            "n_pos_L1": sum(v / n >= thr for v in votes[1].values()),
            "n_pos_L2": sum(v / n >= thr for v in votes[2].values()),
            "n_pos_L3": sum(v / n >= thr for v in votes[3].values()),
            "n_any_L2": len(votes[2]), "n_any_L3": len(votes[3]),
        })
    cols = {1: ["image_id", "box_type", "votes", "n", "r", "positive"],
            2: ["image_id", "group_id", "box_type", "votes", "n", "r", "positive"],
            3: ["image_id", "sku", "group_id", "box_type", "votes", "n", "r", "positive"]}
    gts = {lvl: pd.DataFrame(rows[lvl], columns=cols[lvl]) for lvl in (1, 2, 3)}
    return gts, pd.DataFrame(meta), sorted(unknown)


def summarize(gts: dict, meta: pd.DataFrame, groups: pd.DataFrame, problems: list[str], unknown: list[str], thr: float) -> dict:
    g2 = gts[2].merge(groups[["group_id", "has_image"]], on="group_id", how="left")
    pos2 = g2[g2.positive]
    top20 = (pos2.groupby("group_id").size().sort_values(ascending=False).head(20)
             .rename("n_images").reset_index().merge(groups[["group_id", "box_type", "size", "n_skus"]], on="group_id"))
    return {
        "positive_threshold": thr,
        "n_images": int(len(meta)),
        "labelers_per_image": {int(k): int(v) for k, v in meta.n_labelers.value_counts().sort_index().items()},
        "single_labeler_images": int(meta.single_labeler.sum()),
        "images_with_empty_label_list": int((meta.n_empty_labels > 0).sum()),
        "images_without_positive": {f"L{l}": int((meta[f"n_pos_L{l}"] == 0).sum()) for l in (1, 2, 3)},
        "positives_per_image_mean": {f"L{l}": round(float(meta[f"n_pos_L{l}"].mean()), 2) for l in (1, 2, 3)},
        "positives_per_image_median": {f"L{l}": float(meta[f"n_pos_L{l}"].median()) for l in (1, 2, 3)},
        "L1_prevalence": {t: int(n) for t, n in gts[1][gts[1].positive].box_type.value_counts().items()},
        "L2_positive_pairs_in_groups_without_image": int((~pos2.has_image.fillna(False).astype(bool)).sum()),
        "top20_groups": top20.to_dict(orient="records"),
        "unknown_skus": unknown,
        "labeled_df_mismatches": problems,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths, dcfg = get_paths(cfg), data_cfg(cfg)
    ensure_dirs(paths)
    thr = float(dcfg["positive_threshold"])

    skus_path = paths["processed"] / "catalog_skus.csv"
    if not skus_path.exists():
        raise SystemExit("ไม่พบ catalog_skus.csv — รัน python -m src.data.build_catalog ก่อน")
    skus = pd.read_csv(skus_path, dtype={"sku": str})
    groups = pd.read_csv(paths["processed"] / "catalog_groups.csv")

    labels = per_expert_labels(read_json(paths["user_state"]))
    problems = check_against_labeled_df(labels, pd.read_csv(paths["labeled_df"], dtype={"ID": str}))
    gts, meta, unknown = build(labels, skus, thr)

    for lvl, df in gts.items():
        df.to_csv(paths["processed"] / f"ground_truth_L{lvl}.csv", index=False)
    meta.to_csv(paths["processed"] / "images_meta.csv", index=False)
    summary = summarize(gts, meta, groups, problems, unknown, thr)
    write_json(summary, paths["processed"] / "ground_truth_summary.json")

    print(f"ภาพ {summary['n_images']} · ผู้เลเบลต่อภาพ {summary['labelers_per_image']} · ภาพที่มีผู้เลเบลคนเดียว {summary['single_labeler_images']}")
    print(f"positive เฉลี่ยต่อภาพ {summary['positives_per_image_mean']} · ภาพที่ไม่มี positive {summary['images_without_positive']}")
    print(f"ตรวจกับ labeled_df.csv: {'ตรงทุกช่อง' if not problems else f'ไม่ตรง {len(problems)} รายการ'} · SKU นอก catalog: {len(unknown)}")
    if problems:
        for p in problems[:10]:
            print("  -", p)


if __name__ == "__main__":
    main()
