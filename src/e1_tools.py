"""เครื่องมือสำหรับเฟส 4 (04_E1_zeroshot.ipynb) — E1 zero-shot หลายโมเดล บน test 5 fold

- e1_names          ชื่อการทดลองของแต่ละโมเดล/เงื่อนไข จาก configs/E1/*.yaml
- status            ภาพที่รันเสร็จแล้วต่อ โมเดล x เงื่อนไข x fold (ใช้ค่าตั้งปัจจุบันเท่านั้น) + ประเมินรวมแล้วหรือยัง
- log_wall / wall_table   บันทึกเวลาจริงของแต่ละ (โมเดล, เงื่อนไข, fold) ลง results/E1_timing.csv
- estimate_hours    ประมาณเวลาที่เหลือจากเวลาจริงของ fold ที่เสร็จแล้ว
- e1_summary        ตารางผล (ค่าเฉลี่ย + 95% CI) ของ baseline + ทุก run ที่ครบ 5 fold
- e1_compare        เปรียบเทียบแบบ paired ตามที่กำหนดไว้ล่วงหน้า + Holm ครอบทั้งชุด
- by_group          ผลแยกตามชนิดขนม / จำนวนผู้เลเบล
- choose_main       เลือกโมเดลหลัก (open-weight 1 + API 1) สำหรับ E2–E4 ตาม L2 nDCG@5 ของ Z2
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ZS = ("Z1", "Z2", "Z3")
Z_DESC = {"Z1": "stage 1 + 2 (ไม่มี VLM rerank)", "Z2": "ไปป์ไลน์เต็ม", "Z3": "ไม่มี stage 1"}


def e1_names(model: str, configs_dir: str = "configs/E1") -> dict[str, str]:
    out = {}
    for z in ZS:
        p = Path(configs_dir) / f"{z.lower()}_{model}.yaml"
        if p.exists():
            out[z] = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name", p.stem)
    return out


def _cfg(model: str, z: str, data, configs_dir: str = "configs/E1") -> dict:
    from .pipeline import resolve_config

    return resolve_config(Path(configs_dir) / f"{z.lower()}_{model}.yaml", data.cfg)


def status(data, models: list[str], config: str = "config.yaml", configs_dir: str = "configs/E1") -> pd.DataFrame:
    """จำนวนภาพที่มีผล (ค่าตั้งตรงกับปัจจุบัน) ต่อ fold — คอลัมน์ f0..f4 เป็น 'มีผล/ทั้งหมด' · 'ล้ม' = ภาพที่ ok = False
    (รันเซลล์เดิมซ้ำเพื่อลองภาพที่ล้มใหม่ · JSON ผิดรูปแบบจะได้ผลเดิมจาก cache)"""
    from run_experiment import load_records, results_dir

    from .pipeline import config_hash

    rows = []
    for m in models:
        for z, name in e1_names(m, configs_dir).items():
            h = config_hash(_cfg(m, z, data, configs_dir))
            row = {"model": m, "Z": z, "name": name}
            done_all, n_fail = True, 0
            for k in range(data.n_folds):
                imgs = set(data.fold_images(k))
                recs = [r for r in load_records(name, f"fold{k}", 0, config, cfg_hash=h) if r["image_id"] in imgs]
                row[f"f{k}"] = f"{len(recs)}/{len(imgs)}"
                from run_experiment import needs_retry
                n_fail += sum(1 for r in recs if needs_retry(r))
                done_all &= len(recs) == len(imgs)
            row["ล้ม"] = n_fail
            row["ครบ 5 fold"] = "✔" if done_all else ""
            row["ประเมินแล้ว"] = "✔" if (results_dir(data.cfg) / f"{name}_per_image.csv").exists() else ""
            rows.append(row)
    return pd.DataFrame(rows)


def log_wall(path: str | Path, model: str, z: str, fold: int, seconds: float, n_images: int, gpu: str, workers: int) -> None:
    p = Path(path)
    row = pd.DataFrame([{"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "Z": z, "fold": fold,
                         "seconds": round(seconds, 1), "n_images": n_images, "gpu": gpu, "workers": workers}])
    row.to_csv(p, mode="a", header=not p.exists(), index=False)


def wall_table(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=["model", "Z", "fold", "seconds", "n_images", "gpu", "workers"])
    df = pd.read_csv(p)
    df = df[df.n_images > 0]
    return df


def estimate_hours(wall: pd.DataFrame, data, model: str, zs=ZS) -> pd.DataFrame:
    """เวลาต่อภาพจาก fold ที่วัดได้ (เฉพาะรอบที่มีภาพต้องรันจริง) x จำนวนภาพที่เหลือ"""
    from run_experiment import load_records

    rows = []
    for z in zs:
        w = wall[(wall.model == model) & (wall.Z == z)]
        spi = (w.seconds.sum() / w.n_images.sum()) if len(w) and w.n_images.sum() else np.nan
        name = e1_names(model).get(z)
        left = 0
        if name:
            from .pipeline import config_hash
            h = config_hash(_cfg(model, z, data))
            from run_experiment import needs_retry
            for k in range(data.n_folds):
                done = {r["image_id"] for r in load_records(name, f"fold{k}", 0, cfg_hash=h) if not needs_retry(r)}
                left += sum(1 for i in data.fold_images(k) if i not in done)
        rows.append({"Z": z, "วินาที/ภาพ (วัดจริง)": spi, "ภาพที่เหลือ": left, "ชั่วโมงที่เหลือ": spi * left / 3600 if left else 0.0})
    return pd.DataFrame(rows).set_index("Z")


# ---------------------------------------------------------------- สรุปผล


def available_runs(results: str | Path, models: list[str], baselines=("B0", "B1", "B_random")) -> list[str]:
    R = Path(results)
    out = [b for b in baselines if (R / f"{b}_per_image.csv").exists()]
    for m in models:
        for z, name in e1_names(m).items():
            if (R / f"{name}_per_image.csv").exists():
                out.append(name)
    return out


def e1_summary(methods: list[str], results: str | Path, labels: list[str], n_boot: int = 10_000, seed: int = 42,
               exclude_single: bool = False) -> pd.DataFrame:
    from .summarize import load_per_image, summarize_method

    rows = [summarize_method(load_per_image(Path(results), m, exclude_single), labels, n_boot, seed) for m in methods]
    df = pd.DataFrame(rows)
    df.insert(1, "model", [m.split("_", 2)[2] if m.startswith("E1_") else "baseline" for m in df.method])
    df.insert(2, "Z", [m.split("_")[1] if m.startswith("E1_") else m for m in df.method])
    return df


def planned_pairs(models: list[str], available: list[str]) -> list[tuple[str, str, str]]:
    """คู่ที่กำหนดไว้ล่วงหน้า (ผลต่าง = ซ้าย - ขวา) พร้อมคำถามที่ตอบ"""
    pairs = []
    for m in models:
        n = e1_names(m)
        for a, b, q in ((n.get("Z2"), "B0", "VLM ดีกว่าของขายดี?"), (n.get("Z2"), "B1", "VLM ดีกว่า SigLIP?"),
                        (n.get("Z2"), n.get("Z1"), "stage 3 (VLM rerank) ช่วย?"), (n.get("Z1"), n.get("Z3"), "stage 1 ช่วย?")):
            if a in available and b in available:
                pairs.append((a, b, q))
    return pairs


def e1_compare(pairs: list[tuple[str, str, str]], results: str | Path, labels: list[str], n_boot: int = 10_000,
               seed: int = 42, exclude_single: bool = False) -> pd.DataFrame:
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
    df = pd.concat(out, ignore_index=True)
    df["p_holm"] = holm(df.p.tolist())             # Holm ครอบทุกการเปรียบเทียบของ E1
    df["significant"] = df.p_holm < 0.05
    return df


def by_group(methods: list[str], results: str | Path, group: pd.Series, metric: str = "L2_ndcg@5") -> pd.DataFrame:
    """ค่าเฉลี่ยของ metric แยกตามกลุ่ม (group: Series image_id -> กลุ่ม)"""
    from .summarize import load_per_image

    cols = {}
    for m in methods:
        df = load_per_image(Path(results), m, False)
        df["g"] = df.image_id.map(group).fillna("?")
        cols[m] = df.groupby("g")[metric].mean()
    out = pd.DataFrame(cols)
    out.insert(0, "n", load_per_image(Path(results), methods[0], False).image_id.map(group).value_counts())
    return out.sort_values("n", ascending=False)


def choose_main(summary: pd.DataFrame, data_cfg: dict, metric: str = "L2 nDCG@5") -> dict:
    """โมเดลหลัก: open-weight (backend vllm) ที่ Z2 ดีที่สุด + API ที่ Z2 ดีที่สุด"""
    z2 = summary[summary.Z == "Z2"].copy()
    z2["backend"] = [data_cfg["models"].get(m, {}).get("backend", "?") for m in z2.model]
    out = {}
    for kind, b in (("open_weight", "vllm"), ("api", "api")):
        s = z2[z2.backend == b].sort_values(metric, ascending=False)
        if len(s):
            out[kind] = {"model": s.model.iloc[0], metric: float(s[metric].iloc[0])}
    return out


def save_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
