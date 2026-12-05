"""เครื่องมือสำหรับเฟส 5 (05_E2_fewshot.ipynb) — E2 few-shot บน stage 1 (ไปป์ไลน์ = Z1: stage 1 + 2, ไม่มี stage 3)

- COND_ORDER        ลำดับการรัน (คำถามหลักก่อน: retrieval_k3, random_k3)
- freeze_e2         คัดลอก prompt ที่เลือกเป็น stage1_fs_v1 + เพิ่มใน FROZEN.json + เขียน configs/E2/*.yaml
- e2_specs          รายการ (โมเดล, เงื่อนไข, ชื่อ, ไฟล์ config) ที่มีอยู่
- status            ภาพที่รันเสร็จต่อ fold (เฉพาะค่าตั้งปัจจุบัน) + ประเมินรวมแล้วหรือยัง
- estimate_hours    เวลาที่เหลือจากเวลาจริงที่วัดไว้ (results/E2_timing.csv)
- e2_summary / planned_pairs / e2_compare / k_curve / choose_setting   สรุปผล
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SELS = ("retrieval", "random")
KS = (1, 3, 5)
COND_ORDER = ["retrieval_k3", "random_k3", "retrieval_k1", "retrieval_k5", "random_k1", "random_k5"]
PRIMARY = ("L2_ndcg@5", "L1_macro_f1")       # ตัวชี้วัดหลักของ E2 (กำหนดก่อนดูผล test) — Holm ครอบเฉพาะสองตัวนี้
CONFIGS = "configs/E2"


def cond_name(sel: str, k: int) -> str:
    return f"{sel}_k{k}"


def run_name(cond: str, model: str | None) -> str:
    return f"E2_{cond}" if cond.startswith("knn") else f"E2_{cond}_{model}"


def cfg_path(cond: str, model: str | None, configs_dir: str = CONFIGS) -> Path:
    return Path(configs_dir) / (f"{cond}.yaml" if cond.startswith("knn") else f"{cond}_{model}.yaml")


# ---------------------------------------------------------------- freeze


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze_e2(variant: str, models: list[str], ks=KS, sels=SELS, prompt_dir: str = "prompts",
              configs_dir: str = CONFIGS) -> list[str]:
    """prompts/<variant>.txt -> stage1_fs_v1.txt, เพิ่มลง FROZEN.json (ของเดิมคงไว้), เขียน configs/E2 — คืนไฟล์ที่เขียน"""
    P, written = Path(prompt_dir), []
    dst = P / "stage1_fs_v1.txt"
    if variant != "stage1_fs_v1":
        if dst.exists() and _sha(dst) != _sha(P / f"{variant}.txt"):
            raise SystemExit("stage1_fs_v1.txt มีอยู่แล้วและต่างจาก prompt ที่เลือก — ห้ามเขียนทับ prompt ที่ freeze แล้ว")
        shutil.copyfile(P / f"{variant}.txt", dst)
        written.append(str(dst))
    fz_path = P / "FROZEN.json"
    fz = json.loads(fz_path.read_text(encoding="utf-8")) if fz_path.exists() else {}
    if "stage1_v1" not in fz:
        raise SystemExit("ยังไม่มี freeze ของเฟส 3 (stage1_v1) — E2 ต่อยอดจาก E1")
    fz["stage1_fs_v1"] = _sha(dst)
    fz.setdefault("_from", {})["stage1_fs_v1"] = variant
    fz["_frozen_at_E2"] = datetime.now().isoformat(timespec="seconds")
    fz_path.write_text(json.dumps(fz, indent=2), encoding="utf-8")
    written.append(str(fz_path))

    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    head = "# สร้างโดย src.e2_tools.freeze_e2 — ไปป์ไลน์ Z1 (ไม่มี stage 3) + few-shot บน stage 1 · ค่าอื่นมาจาก config.yaml (frozen)\n"
    for m in models:
        for sel in sels:
            for k in ks:
                c = cond_name(sel, k)
                p = cfg_path(c, m, configs_dir)
                p.write_text(head + f"name: {run_name(c, m)}\nmodel: {m}\nstage1: {{enabled: true, prompt: stage1_fs_v1}}\n"
                             f"stage3: {{enabled: false}}\nfew_shot: {{k: {k}, selection: {sel}}}\n", encoding="utf-8")
                written.append(str(p))
    for k in ks:                                   # baseline B_knn (ไม่เรียก VLM จึงไม่ขึ้นกับโมเดล)
        c = f"knn_k{k}"
        p = cfg_path(c, None, configs_dir)
        p.write_text(head + f"name: {run_name(c, None)}\nstage1: {{enabled: true, source: knn}}\nstage3: {{enabled: false}}\n"
                     f"few_shot: {{k: {k}, selection: retrieval}}\n", encoding="utf-8")
        written.append(str(p))
    return written


# ---------------------------------------------------------------- สถานะ / เวลา


def e2_specs(models: list[str], configs_dir: str = CONFIGS, knn: bool = True) -> list[dict]:
    out = []
    for m in models:
        for c in COND_ORDER:
            p = cfg_path(c, m, configs_dir)
            if p.exists():
                out.append({"model": m, "cond": c, "name": run_name(c, m), "path": str(p)})
    if knn:
        for k in KS:
            p = cfg_path(f"knn_k{k}", None, configs_dir)
            if p.exists():
                out.append({"model": "B_knn", "cond": f"knn_k{k}", "name": run_name(f"knn_k{k}", None), "path": str(p)})
    return out


def _hash(path: str, data) -> str:
    from .pipeline import config_hash, resolve_config

    return config_hash(resolve_config(path, data.cfg))


def status(data, models: list[str], config: str = "config.yaml", configs_dir: str = CONFIGS, knn: bool = True) -> pd.DataFrame:
    from run_experiment import load_records, needs_retry, results_dir

    rows = []
    for s in e2_specs(models, configs_dir, knn):
        h = _hash(s["path"], data)
        row = {"model": s["model"], "cond": s["cond"], "name": s["name"]}
        done_all, n_fail = True, 0
        for k in range(data.n_folds):
            imgs = set(data.fold_images(k))
            recs = [r for r in load_records(s["name"], f"fold{k}", 0, config, cfg_hash=h) if r["image_id"] in imgs]
            row[f"f{k}"] = f"{len(recs)}/{len(imgs)}"
            n_fail += sum(1 for r in recs if needs_retry(r))
            done_all &= len(recs) == len(imgs)
        row["ล้ม"] = n_fail
        row["ครบ 5 fold"] = "✔" if done_all else ""
        row["ประเมินแล้ว"] = "✔" if (results_dir(data.cfg) / f"{s['name']}_per_image.csv").exists() else ""
        rows.append(row)
    return pd.DataFrame(rows)


def todo(data, path: str, name: str, fold: int, config: str = "config.yaml") -> int:
    from run_experiment import load_records, needs_retry

    h = _hash(path, data)
    done = {r["image_id"] for r in load_records(name, f"fold{fold}", 0, config, cfg_hash=h) if not needs_retry(r)}
    return sum(1 for i in data.fold_images(fold) if i not in done)


def estimate_hours(wall: pd.DataFrame, data, model: str, conds=COND_ORDER, configs_dir: str = CONFIGS) -> pd.DataFrame:
    """วินาที/ภาพ ของเงื่อนไขนั้น (ถ้ายังไม่เคยวัด ใช้ค่าเฉลี่ยของโมเดลนี้ทุกเงื่อนไข) x ภาพที่เหลือ"""
    w_all = wall[wall.model == model] if len(wall) else wall
    spi_all = w_all.seconds.sum() / w_all.n_images.sum() if len(w_all) and w_all.n_images.sum() else np.nan
    rows = []
    for c in conds:
        p = cfg_path(c, model, configs_dir)
        if not p.exists():
            continue
        w = w_all[w_all.Z == c] if len(w_all) else w_all
        spi = w.seconds.sum() / w.n_images.sum() if len(w) and w.n_images.sum() else spi_all
        left = sum(todo(data, str(p), run_name(c, model), k) for k in range(data.n_folds))
        rows.append({"cond": c, "วินาที/ภาพ": spi, "วัดจริง": "✔" if len(w) else "ประมาณ", "ภาพที่เหลือ": left,
                     "ชั่วโมงที่เหลือ": spi * left / 3600 if left else 0.0})
    return pd.DataFrame(rows).set_index("cond") if rows else pd.DataFrame()


# ---------------------------------------------------------------- ดูตัวอย่างที่เลือก


def example_table(pool, images: list[str], k: int, exclude: set[str], seed: int = 42) -> pd.DataFrame:
    """ตัวอย่างที่ระบบจะเลือกให้แต่ละภาพ (retrieval / random) + ป้ายเฉลยของภาพนั้นเทียบกับป้ายของตัวอย่าง"""
    rows = []
    for img in images:
        true = set(pool.positives(img))
        for sel in SELS:
            ex = pool.select(img, k, sel, exclude, seed)
            sims = [pool.sim[pool.pos[img], pool.pos[x]] for x in ex]
            share = np.mean([bool(true & set(pool.positives(x))) for x in ex])
            rows.append({"image_id": img, "selection": sel, "examples": ", ".join(ex), "mean SigLIP sim": float(np.mean(sims)),
                         "ตัวอย่างที่มีประเภทตรงกับเฉลย": float(share)})
    return pd.DataFrame(rows)


def label_overlap(pool, images: list[str], exclude: set[str], ks=KS, seed: int = 42) -> pd.DataFrame:
    """สัดส่วนตัวอย่างที่มีประเภทกล่องตรงกับเฉลยของภาพ (ยิ่งสูง ตัวอย่างยิ่งบอกใบ้คำตอบ) — ไม่เรียก VLM"""
    rows = []
    for k in ks:
        for sel in SELS:
            t = example_table(pool, images, k, exclude, seed)
            t = t[t.selection == sel]
            rows.append({"k": k, "selection": sel, "mean SigLIP sim": t["mean SigLIP sim"].mean(),
                         "ตัวอย่างที่ประเภทตรงกับเฉลย": t["ตัวอย่างที่มีประเภทตรงกับเฉลย"].mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- สรุปผล


def available(results: str | Path, names: list[str]) -> list[str]:
    return [n for n in names if (Path(results) / f"{n}_per_image.csv").exists()]


def method_label(name: str) -> tuple[str, str]:
    """ชื่อการทดลอง -> (model, cond)"""
    if name.startswith("E2_knn"):
        return "B_knn", name[3:]
    if name.startswith("E2_"):
        sel, k, model = name[3:].split("_", 2)
        return model, f"{sel}_{k}"
    if name.startswith("E1_Z1_"):
        return name[6:], "zero-shot (Z1)"
    return "baseline", name


def e2_summary(methods: list[str], results: str | Path, labels: list[str], n_boot: int = 10_000, seed: int = 42,
               exclude_single: bool = False) -> pd.DataFrame:
    from .summarize import load_per_image, summarize_method

    rows = [summarize_method(load_per_image(Path(results), m, exclude_single), labels, n_boot, seed) for m in methods]
    df = pd.DataFrame(rows)
    lab = [method_label(m) for m in df.method]
    df.insert(1, "model", [a for a, _ in lab])
    df.insert(2, "cond", [b for _, b in lab])
    return df


def planned_pairs(models: list[str], avail: list[str], k: int = 3) -> list[tuple[str, str, str]]:
    """คำถามที่กำหนดไว้ล่วงหน้าต่อโมเดล (ผลต่าง = ซ้าย - ขวา) — ใช้ k = 3 เป็นจุดหลัก"""
    pairs = []
    for m in models:
        ret, rnd, z1, knn = (run_name(f"retrieval_k{k}", m), run_name(f"random_k{k}", m), f"E1_Z1_{m}", run_name(f"knn_k{k}", None))
        for a, b, q in ((ret, z1, "ตัวอย่างที่คล้าย ช่วยไหม"), (rnd, z1, "ตัวอย่างสุ่ม ช่วยไหม"),
                        (ret, rnd, "เลือกตัวอย่างที่คล้าย ดีกว่าสุ่มไหม"), (ret, knn, "VLM ดีกว่าลอกป้ายภาพข้างเคียงไหม")):
            if a in avail and b in avail:
                pairs.append((a, b, q))
    return pairs


def e2_compare(pairs: list[tuple[str, str, str]], results: str | Path, labels: list[str], n_boot: int = 10_000,
               seed: int = 42, metrics=PRIMARY, exclude_single: bool = False) -> pd.DataFrame:
    """paired bootstrap + Wilcoxon/bootstrap p · Holm ครอบทุกคู่ x ตัวชี้วัดหลัก (PRIMARY) · ตัวชี้วัดอื่นแสดงแบบไม่ปรับ"""
    from .stats import holm
    from .summarize import compare, load_per_image

    cache, out = {}, []
    for a, b, q in pairs:
        for m in (a, b):
            if m not in cache:
                cache[m] = load_per_image(Path(results), m, exclude_single)
        c = compare(cache[a], cache[b], labels, n_boot, seed)
        c.insert(0, "question", q)
        c.insert(0, "pair", f"{a} - {b}")
        out.append(c)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True).drop(columns=["p_holm", "significant"], errors="ignore")
    prim = df.metric.isin(metrics)
    df["primary"] = prim
    df["p_holm"] = np.nan
    df.loc[prim, "p_holm"] = holm(df.loc[prim, "p"].tolist())
    df["significant"] = df.p_holm < 0.05
    return df


def k_curve(summary: pd.DataFrame, models: list[str], metric: str = "L2 nDCG@5") -> pd.DataFrame:
    """ตาราง k (0 = zero-shot Z1) x (โมเดล, selection) ของ metric"""
    rows = []
    for m in models:
        z = summary[(summary.model == m) & (summary.cond == "zero-shot (Z1)")]
        for sel in SELS:
            r = {"model": m, "selection": sel, 0: float(z[metric].iloc[0]) if len(z) else np.nan}
            for k in KS:
                s = summary[(summary.model == m) & (summary.cond == cond_name(sel, k))]
                r[k] = float(s[metric].iloc[0]) if len(s) else np.nan
            rows.append(r)
    knn = {k: summary[summary.cond == f"knn_k{k}"] for k in KS}
    rows.append({"model": "B_knn", "selection": "retrieval", 0: np.nan,
                 **{k: float(v[metric].iloc[0]) if len(v) else np.nan for k, v in knn.items()}})
    return pd.DataFrame(rows)


def choose_setting(summary: pd.DataFrame, models: list[str], metric: str = "L2 nDCG@5", min_gain: float = 0.0) -> dict:
    """ค่าตั้ง few-shot ที่ดีที่สุดต่อโมเดลสำหรับ E3/E4 — ถ้าไม่ดีกว่า zero-shot (Z1) เกิน min_gain ให้ใช้ zero-shot"""
    out = {}
    for m in models:
        s = summary[summary.model == m]
        z = s[s.cond == "zero-shot (Z1)"]
        fs = s[s.cond != "zero-shot (Z1)"].sort_values(metric, ascending=False)
        if not len(fs):
            continue
        best = fs.iloc[0]
        base = float(z[metric].iloc[0]) if len(z) else np.nan
        use_fs = np.isnan(base) or float(best[metric]) > base + min_gain
        out[m] = {"use": best.cond if use_fs else "zero-shot (Z1)", "best_few_shot": best.cond,
                  metric: float(best[metric]), "zero-shot": base}
    return out


def save_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
