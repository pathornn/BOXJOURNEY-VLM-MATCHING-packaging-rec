"""ส่งท้ายเฟส 1: data card + รูปสถิติข้อมูลสำหรับบทที่ 3

ใช้:  python -m src.data.data_card     (รันได้ทุกเมื่อ ส่วนที่ยังไม่มีข้อมูลจะเขียนว่า "ยังไม่มี")
ได้:  data/processed/data_card.md
      figures/phase1_labelers_per_image.png
      figures/phase1_positives_per_image.png
      figures/phase1_box_type_prevalence.png
      figures/phase1_top20_groups.png
      figures/phase1_catalog_groups.png
      figures/phase1_dessert_types.png        (เมื่อมี dessert_tags.csv)
รูปใช้ข้อความภาษาอังกฤษ เพราะ Colab ไม่มีฟอนต์ไทยเป็นค่าเริ่มต้น
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .common import data_cfg, ensure_dirs, get_paths, load_cfg  # noqa: E402

BLUE, ORANGE, GRAY = "#2f6db5", "#e8590c", "#9aa5b1"


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def make_figures(paths: dict) -> list[str]:
    P, F = paths["processed"], paths["figures"]
    made = []
    meta = pd.read_csv(P / "images_meta.csv")
    gt1, gt2 = pd.read_csv(P / "ground_truth_L1.csv"), pd.read_csv(P / "ground_truth_L2.csv")
    groups = pd.read_csv(P / "catalog_groups.csv")

    fig, ax = plt.subplots(figsize=(5, 3))
    vc = meta.n_labelers.value_counts().sort_index()
    ax.bar(vc.index.astype(str), vc.values, color=[ORANGE if k == 1 else BLUE for k in vc.index])
    ax.set(xlabel="Experts who labeled the image", ylabel="Images", title=f"Labelers per image (n={len(meta)})")
    for x, y in zip(vc.index.astype(str), vc.values):
        ax.text(x, y, str(y), ha="center", va="bottom", fontsize=8)
    _save(fig, F / "phase1_labelers_per_image.png"); made.append("phase1_labelers_per_image.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    for ax, lvl, name in zip(axes, (1, 2, 3), ("L1 box type", "L2 type+size group", "L3 SKU")):
        ax.hist(meta[f"n_pos_L{lvl}"], bins=20 if lvl > 1 else range(0, 6), color=BLUE, edgecolor="white")
        ax.axvline(meta[f"n_pos_L{lvl}"].median(), color=ORANGE, lw=1.5)
        ax.set(title=f"{name}\nmedian {meta[f'n_pos_L{lvl}'].median():.0f}", xlabel="Positives (r ≥ 0.5) per image")
    axes[0].set_ylabel("Images")
    _save(fig, F / "phase1_positives_per_image.png"); made.append("phase1_positives_per_image.png")

    fig, ax = plt.subplots(figsize=(5, 3))
    prev = gt1[gt1.positive].box_type.value_counts().reindex(groups.box_type.unique(), fill_value=0)
    ax.barh(prev.index, prev.values / len(meta) * 100, color=BLUE)
    ax.set(xlabel="% of images where type is positive", title="L1 box-type prevalence")
    _save(fig, F / "phase1_box_type_prevalence.png"); made.append("phase1_box_type_prevalence.png")

    top = gt2[gt2.positive].groupby("group_id").size().sort_values(ascending=False).head(20)
    lab = groups.set_index("group_id").loc[top.index]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh([f"{g} {lab.loc[g, 'size']}" for g in top.index][::-1], (top.values / len(meta) * 100)[::-1],
            color=[BLUE if h else GRAY for h in lab.has_image][::-1])
    ax.set(xlabel="% of images (positive)", title="Top-20 groups (gray = no image)")
    ax.tick_params(axis="y", labelsize=7)
    _save(fig, F / "phase1_top20_groups.png"); made.append("phase1_top20_groups.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    g = groups.groupby("box_type").agg(groups=("group_id", "size"), with_image=("has_image", "sum"))
    axes[0].bar(g.index, g.groups, color=GRAY, label="all groups")
    axes[0].bar(g.index, g.with_image, color=BLUE, label="with image")
    axes[0].set(title="Groups (type, size) per box type"); axes[0].legend(fontsize=8)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[1].hist(groups.n_skus, bins=range(1, int(groups.n_skus.max()) + 2), color=BLUE, edgecolor="white")
    axes[1].set(title="SKUs per group", xlabel="SKUs", ylabel="Groups")
    _save(fig, F / "phase1_catalog_groups.png"); made.append("phase1_catalog_groups.png")

    tp = P / "dessert_tags.csv"
    if tp.exists():
        t = pd.read_csv(tp).dessert_type.value_counts()
        if len(t):
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.barh(t.index[::-1], t.values[::-1], color=BLUE)
            ax.set(xlabel="Images", title="Dessert types (final tags)")
            _save(fig, F / "phase1_dessert_types.png"); made.append("phase1_dessert_types.png")
    return made


def _load(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_card(paths: dict, figs: list[str]) -> str:
    P = paths["processed"]
    gt = _load(P / "ground_truth_summary.json")
    tags = _load(P / "dessert_tags_summary.json")
    sizes = _load(P / "dessert_sizes_summary.json")
    splits = _load(P / "splits.json")
    groups = pd.read_csv(P / "catalog_groups.csv")
    skus = pd.read_csv(P / "catalog_skus.csv")
    na = "ยังไม่มี"
    if gt is None:
        check = na
    elif gt["labeled_df_mismatches"]:
        check = f"ไม่ตรง {len(gt['labeled_df_mismatches'])} รายการ"
    else:
        check = "ตรงทุกช่อง"
    L = ["# Data card — BoxJourney VLM Matching", "", f"อัปเดต {datetime.now():%Y-%m-%d %H:%M} ด้วย `python -m src.data.data_card`", "",
         "## ที่มา",
         "- ภาพขนม: images.cv (ชุดเดียวกับวิทยานิพนธ์ อันดามัน นพนภาพร, 2567) ใช้เฉพาะภาพต้นฉบับ ไม่ใช้ภาพ augment",
         "- label: ผู้เชี่ยวชาญ BoxJourney 6 คน เลือกกล่องที่เหมาะกับแต่ละภาพ (user_state.json) คนละ 100 ภาพ",
         "- catalog กล่อง: package_structure.json + ภาพสินค้า BoxJourney ใช้ 4 ประเภทที่มีภาพ", "",
         "## ขนาดข้อมูล",
         f"- ภาพที่มี label: {gt['n_images'] if gt else na} · ผู้เลเบลต่อภาพ: {gt['labelers_per_image'] if gt else na}",
         f"- ภาพที่มีผู้เลเบลคนเดียว: {gt['single_labeler_images'] if gt else na} (r เป็น 0 หรือ 1 เท่านั้น — รายงานผลแบบรวมและไม่รวม)",
         f"- catalog: {len(skus)} SKU ({int((skus.n_images_on_disk > 0).sum())} SKU มีภาพ) · {len(groups)} กลุ่ม (ประเภท, ขนาด), "
         f"{int(groups.has_image.sum())} กลุ่มมีภาพ",
         f"- positive ต่อภาพ (เฉลี่ย): {gt['positives_per_image_mean'] if gt else na} · ภาพที่ไม่มี positive: {gt['images_without_positive'] if gt else na}",
         f"- positive ระดับ L2 ที่อยู่ในกลุ่มไม่มีภาพ (ระบบแนะนำไม่ได้): {gt['L2_positive_pairs_in_groups_without_image'] if gt else na} คู่",
         f"- ตรวจจำนวนโหวตกับ labeled_df.csv: {check}",
         "", "## Annotation ของทีม",
         f"- ชนิดขนม: {('ตรงกัน ' + str(tags['agreement']) + ', Cohen kappa ' + str(tags['cohen_kappa']) + ', ได้ชนิดสุดท้าย ' + str(tags['final_tagged']) + ' ภาพ') if tags else na}",
         f"- ขนาดขนม: {('ครบ ' + str(sizes['complete']) + ' ภาพ, ต่างเฉลี่ย ' + str(sizes['mean_abs_diff_cm']) + ' ซม.') if sizes else na}",
         f"- ภาพตัวแทนกลุ่ม: เลือกด้วยคน {int((groups.rep_source == 'manual').sum())}/{int(groups.has_image.sum())} กลุ่ม", "",
         "## การแบ่งข้อมูล",
         (f"- seed {splits['seed']} · dev {len(splits['dev'])} ภาพ (ผู้เลเบล ≥ {splits['dev_min_labelers']}) · "
          + ", ".join(f"fold {k} = {len(v)}" for k, v in splits["folds"].items())) if splits else f"- {na} (รอ tag ชนิดขนม)",
         "", "## ข้อจำกัด",
         "- ภาพขนมส่วนใหญ่ความละเอียดต่ำ (ดู data_inventory.md) และไม่มีขนาดจริง ขนาดใน E4 เป็นค่าประมาณของทีม",
         "- label เป็นความเห็นผู้เชี่ยวชาญ 1–6 คนต่อภาพ ไม่ได้ทดสอบกับลูกค้าจริง",
         "- ข้อมูลและโค้ดที่ได้รับไม่ใช่เวอร์ชันสุดท้ายของวิทยานิพนธ์ต้นแบบ จึงไม่นำตัวเลขในเล่มมาเปรียบเทียบ",
         "- กลุ่มกล่องที่ไม่มีภาพ (เช่น SKU ที่มีใน catalog แต่ไม่มีไฟล์ภาพ) แนะนำไม่ได้ แม้จะเป็นคำตอบใน ground truth", "",
         "## รูป"] + [f"- `figures/{f}`" for f in figs]
    out = P / "data_card.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    paths = get_paths(cfg)
    ensure_dirs(paths)
    figs = make_figures(paths)
    out = write_card(paths, figs)
    print(f"เขียน {out} และรูป {len(figs)} รูปใน {paths['figures']}")


if __name__ == "__main__":
    main()
