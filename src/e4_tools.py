"""เครื่องมือสำหรับเฟส 7 (07_E4_size.ipynb) — E4: วิธีใส่ขนาดขนม x การตัดพื้นหลัง (R, D, B, DB จาก E3)

เงื่อนไขขนาด (ตามแผน 3.10 ปรับตามไปป์ไลน์ปัจจุบัน Z1 + few-shot ที่ไม่มี stage 3/grid):
    S0   ไม่ใส่ขนาด (= ผล E3 ของ cell นั้น — ไม่รันใหม่)
    S1   ข้อความ: ขนาดขนมที่ผู้ใช้กรอกอยู่ใน prompt stage 1 (VLM ตัดสินเอง)          -> call ใหม่
    S2   กรอง: กลุ่มที่ใส่ขนมไม่ลง (กฎ footprint) ถูกดันไปท้ายใน stage 2              -> ใช้คำตอบ stage 1 เดิมจาก cache
    S3   S1 + S2                                                                -> ใช้คำตอบของ S1 จาก cache
    S4   VLM ประมาณขนาดเอง (call แยก) แล้วกรองแบบ S2                               -> call ใหม่ (เฉพาะการประมาณขนาด)
    S2n  S2 แต่ขนาดมี noise ±20%                                                 -> cache
    S2h  (สำรวจ) S2 ด้วยกฎ 3 ด้านแบบเล่มต้นแบบ (รวมความสูง)                       -> cache
แต่ละเงื่อนไขรันกับทั้ง 4 cell ของ E3 (R ขนม/กล่องดิบ, D ขนมตัด, B กล่องตัด, DB ตัดทั้งคู่)

คำถามหลัก (ต่อโมเดล, เฉลี่ยรายภาพข้าม 4 cell): S1 − S0, S2 − S0, S3 − S0, S4 − S0 บน L2 nDCG@5 · Holm ครอบ 2 โมเดล x 4 คู่
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .e3_tools import CELLS

CONDS = ("S0", "S1", "S2", "S3", "S4", "S2n")
EXPLORE = ("S2h",)
ALL_CONDS = CONDS + EXPLORE
SIZE = {
    "S0": None,
    "S1": {"text": True},
    "S2": {"filter": True},
    "S3": {"text": True, "filter": True},
    "S4": {"filter": True, "source": "vlm"},
    "S2n": {"filter": True, "source": "noisy"},
    "S2h": {"filter": True, "rule": "thesis"},
}
COND_DESC = {"S0": "ไม่ใส่ขนาด (= E3)", "S1": "ขนาดเป็นข้อความใน prompt", "S2": "กรองกล่องที่ใส่ไม่ลง",
             "S3": "ข้อความ + กรอง", "S4": "VLM ประมาณขนาดเอง แล้วกรอง", "S2n": "กรอง (ขนาดมี noise ±20%)",
             "S2h": "กรอง (กฎ 3 ด้านแบบเล่มต้นแบบ)"}
NEEDS_GPU = {"S1", "S4"}                                  # เงื่อนไขอื่นใช้คำตอบเดิมจาก cache (S3 ต้องรัน S1 ก่อน)
RUN_ORDER = ["S2", "S2n", "S2h", "S1", "S3", "S4"]
PRIMARY_PAIRS = [("S1", "S0"), ("S2", "S0"), ("S3", "S0"), ("S4", "S0")]
SECONDARY_PAIRS = [("S2n", "S2"), ("S4", "S2"), ("S3", "S1"), ("S3", "S2"), ("S2h", "S2")]
PAIR_Q = {("S1", "S0"): "บอกขนาดเป็นข้อความช่วยไหม", ("S2", "S0"): "กรองกล่องตามขนาดช่วยไหม",
          ("S3", "S0"): "ทั้งข้อความและกรองช่วยไหม", ("S4", "S0"): "ให้ VLM ประมาณขนาดเองแล้วกรองช่วยไหม",
          ("S2n", "S2"): "ขนาดคลาดเคลื่อน ±20% ทำให้แย่ลงแค่ไหน", ("S4", "S2"): "ขนาดที่ VLM เดา vs ผู้ใช้กรอก",
          ("S3", "S1"): "เพิ่มการกรองให้ S1", ("S3", "S2"): "เพิ่มข้อความให้ S2", ("S2h", "S2"): "กฎ 3 ด้าน vs กฎ footprint"}
PRIMARY_METRIC = "L2_ndcg@5"
S1_PROMPT, EST_PROMPT = "stage1_fs_size_v1", "size_est_v1"
CONFIGS = "configs/E4"
HEADER = ("# สร้างโดย src.e4_tools.write_configs — E4 ขนาดขนม x cell ของ E3 · ค่าอื่นมาจาก config.yaml (frozen)\n")


# ---------------------------------------------------------------- config


def cond_exp(cond: str, cell: str, model: str, base: str = "retrieval_k3", s1_prompt: str = S1_PROMPT,
             est_prompt: str = EST_PROMPT) -> dict:
    """ค่าตั้งของ (เงื่อนไขขนาด, cell) — S0 = config ของ E3 cell นั้นทุกตัวอักษร (ชื่อเดิม -> ใช้ผลเดิม)"""
    from .e3_tools import cell_exp

    e = cell_exp(base, cell, model)
    if cond == "S0":
        return e
    if cond not in SIZE:
        raise ValueError(f"cond ต้องเป็น {ALL_CONDS}")
    out = copy.deepcopy({k: v for k, v in e.items() if k != "name"})
    sz = dict(SIZE[cond])
    if sz.get("text"):
        if not isinstance(out.get("stage1"), dict) or not out.get("few_shot"):
            raise ValueError("S1/S3 ใช้กับฐาน retrieval_k3 (few-shot) เท่านั้น — prompt ขนาดต่อยอดจาก stage1_fs_v1")
        out["stage1"] = {**out["stage1"], "prompt": s1_prompt}
    if sz.get("source") == "vlm":
        sz["est_prompt"] = est_prompt
    return {"name": f"E4_{cond}_{cell}_{model}", **out, "size": sz}


def cfg_path(cond: str, cell: str, model: str, configs_dir: str = CONFIGS) -> Path:
    return Path(configs_dir) / f"{cond}_{cell}_{model}.yaml"


def write_configs(models: list[str], cells=CELLS, conds=ALL_CONDS, base: str = "retrieval_k3",
                  configs_dir: str = CONFIGS) -> list[str]:
    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    out = []
    for m in models:
        for c in cells:
            for s in conds:
                p = cfg_path(s, c, m, configs_dir)
                note = "# S0 = config ของ E3 cell นี้ (ชื่อเดิม -> ใช้ผลที่รันแล้ว)\n" if s == "S0" else f"# {s}: {COND_DESC[s]}\n"
                p.write_text(HEADER + note + yaml.safe_dump(cond_exp(s, c, m, base), sort_keys=False, allow_unicode=True),
                             encoding="utf-8")
                out.append(str(p))
    return out


def specs(models: list[str], cells=CELLS, conds=ALL_CONDS, configs_dir: str = CONFIGS) -> list[dict]:
    out = []
    for m in models:
        for c in cells:
            for s in conds:
                p = cfg_path(s, c, m, configs_dir)
                if p.exists():
                    name = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name", p.stem)
                    out.append({"model": m, "cond": s, "cell": c, "name": name, "path": str(p)})
    return out


def names(model: str, configs_dir: str = CONFIGS) -> dict[tuple[str, str], str]:
    return {(s["cond"], s["cell"]): s["name"] for s in specs([model], configs_dir=configs_dir)}


def status(data, spec_list: list[dict], config: str = "config.yaml") -> pd.DataFrame:
    from run_experiment import load_records, needs_retry, results_dir

    from .e3_tools import _hash

    rows = []
    for s in spec_list:
        row = {"model": s["model"], "cond": s["cond"], "cell": s["cell"], "name": s["name"]}
        try:
            h = _hash(s["path"], data)
        except Exception as e:
            row["ล้ม"] = type(e).__name__
            rows.append(row)
            continue
        done, n_fail = 0, 0
        for k in range(data.n_folds):
            imgs = set(data.fold_images(k))
            recs = [r for r in load_records(s["name"], f"fold{k}", 0, config, cfg_hash=h) if r["image_id"] in imgs]
            done += len(recs)
            n_fail += sum(1 for r in recs if needs_retry(r))
        row["ภาพ"] = f"{done}/{len(data.test_images)}"
        row["ล้ม"] = n_fail
        row["ประเมินแล้ว"] = "✔" if (results_dir(data.cfg) / f"{s['name']}_per_image.csv").exists() else ""
        rows.append(row)
    df = pd.DataFrame(rows)
    if len(df) and "ภาพ" in df:
        return df.pivot_table(index=["model", "cond"], columns="cell", values="ภาพ", aggfunc="first").reindex(columns=list(CELLS))
    return df


def estimate_hours(wall: pd.DataFrame, data, model: str, spec_list: list[dict]) -> pd.DataFrame:
    """วินาที/ภาพ ของเงื่อนไขที่ต้องใช้ GPU (S1, S4) จากเวลาจริง (ไม่มี -> ใช้ของ E3) x ภาพที่เหลือ"""
    from .e3_tools import todo

    w = wall[wall.model == model] if len(wall) else wall
    e3 = pd.read_csv("results/E3_timing.csv") if Path("results/E3_timing.csv").exists() else pd.DataFrame()
    e3 = e3[e3.model == model] if len(e3) else e3
    rows = []
    for s in [x for x in spec_list if x["model"] == model and x["cond"] != "S0"]:
        ws = w[w.Z.astype(str).str.startswith(s["cond"] + ":")] if len(w) else w
        spi = ws.seconds.sum() / ws.n_images.sum() if len(ws) and ws.n_images.sum() else (
            e3.seconds.sum() / e3.n_images.sum() if len(e3) and s["cond"] in NEEDS_GPU else 0.05)
        try:
            left = sum(todo(data, s["path"], s["name"], k) for k in range(data.n_folds))
        except Exception:
            left = np.nan
        rows.append({"cond": s["cond"], "cell": s["cell"], "ภาพที่เหลือ": left, "วินาที/ภาพ": spi,
                     "ชั่วโมงที่เหลือ": spi * left / 3600 if left else 0.0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- สรุปผล


def label_map(spec_list: list[dict]) -> dict[str, tuple[str, str, str]]:
    return {s["name"]: (s["model"], s["cond"], s["cell"]) for s in spec_list}


def e4_summary(methods: list[str], spec_list: list[dict], results, labels: list[str], n_boot: int = 10_000, seed: int = 42,
               exclude_single: bool = False) -> pd.DataFrame:
    from .summarize import load_per_image, summarize_method

    lm = label_map(spec_list)
    rows = [summarize_method(load_per_image(Path(results), m, exclude_single), labels, n_boot, seed) for m in methods]
    df = pd.DataFrame(rows)
    df.insert(1, "model", [lm.get(m, ("baseline", "", ""))[0] for m in df.method])
    df.insert(2, "cond", [lm.get(m, ("", m, ""))[1] for m in df.method])
    df.insert(3, "cell", [lm.get(m, ("", "", ""))[2] for m in df.method])
    return df


def grid(summary: pd.DataFrame, model: str, metric: str = "L2 nDCG@5", conds=ALL_CONDS) -> pd.DataFrame:
    """แถว = เงื่อนไขขนาด, คอลัมน์ = cell (R/D/B/DB) + ค่าเฉลี่ย 4 cell"""
    s = summary[summary.model == model]
    t = s.pivot_table(index="cond", columns="cell", values=metric, aggfunc="first")
    t = t.reindex(index=[c for c in conds if c in set(s.cond)], columns=list(CELLS))
    t["เฉลี่ย 4 cell"] = t.mean(axis=1)
    return t


def _load(results, name: str, exclude_single: bool):
    from .summarize import load_per_image

    return load_per_image(Path(results), name, exclude_single).set_index("image_id")


def pooled_compare(models: list[str], results, labels: list[str], pairs=PRIMARY_PAIRS, cells=CELLS,
                   metrics=(("L2_ndcg@5", "wilcoxon"), ("L1_macro_f1", "bootstrap"), ("L2_hit@1", "bootstrap"),
                            ("L2_hit@5", "bootstrap"), ("L3_ndcg@10", "wilcoxon")),
                   n_boot: int = 10_000, seed: int = 42, exclude_single: bool = False, configs_dir: str = CONFIGS) -> pd.DataFrame:
    """ผลต่าง (ซ้าย − ขวา) เฉลี่ยข้าม cell: รายภาพ = ค่าเฉลี่ยของ cell · macro-F1 = ค่าเฉลี่ย macro-F1 ของแต่ละ cell
    CI: bootstrap รายภาพ (index ชุดเดียวกันทุก cell) · p: Wilcoxon (nDCG) หรือ bootstrap"""
    from scipy import stats as st

    from .summarize import _sets, corpus_f1

    rows = []
    for m in models:
        nm = names(m, configs_dir)
        for a, b in pairs:
            need = [(x, c) for x in (a, b) for c in cells]
            if not all(k in nm and (Path(results) / f"{nm[k]}_per_image.csv").exists() for k in need):
                continue
            dfs = {k: _load(results, nm[k], exclude_single) for k in need}
            common = sorted(set.intersection(*(set(d.index) for d in dfs.values())))
            dfs = {k: d.loc[common] for k, d in dfs.items()}
            n = len(common)
            idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
            for col, test in metrics:
                if col == "L1_macro_f1":
                    def mf(x, ix=None):
                        return np.mean([corpus_f1(_sets(dfs[(x, c)].L1_pred), _sets(dfs[(x, c)].L1_true), labels, "macro", ix)
                                        for c in cells])
                    est = mf(a) - mf(b)
                    boots = np.array([mf(a, ix) - mf(b, ix) for ix in idx[: min(n_boot, 2000)]])
                    lo, hi = np.quantile(boots, [0.025, 0.975])
                    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
                    rows.append({"model": m, "pair": f"{a} − {b}", "question": PAIR_Q.get((a, b), ""), "metric": col,
                                 "diff": est, "lo": lo, "hi": hi, "test": "bootstrap", "p": p, "n": n})
                    continue
                if col not in dfs[(a, cells[0])]:
                    continue
                va = np.mean([dfs[(a, c)][col].to_numpy(float) for c in cells], axis=0)
                vb = np.mean([dfs[(b, c)][col].to_numpy(float) for c in cells], axis=0)
                d = va - vb
                ok = ~np.isnan(d)
                d_ok = d[ok]
                bi = idx if ok.all() else np.random.default_rng(seed).integers(0, len(d_ok), size=(n_boot, len(d_ok)))
                boots = d_ok[bi].mean(axis=1)
                lo, hi = np.quantile(boots, [0.025, 0.975])
                if test == "wilcoxon":
                    p = 1.0 if np.allclose(d_ok, 0) else float(st.wilcoxon(d_ok, zero_method="wilcox").pvalue)
                else:
                    p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
                rows.append({"model": m, "pair": f"{a} − {b}", "question": PAIR_Q.get((a, b), ""), "metric": col,
                             "diff": float(d_ok.mean()), "lo": float(lo), "hi": float(hi), "test": test, "p": p, "n": int(len(d_ok))})
    return pd.DataFrame(rows)


def with_holm(df: pd.DataFrame, primary_pairs=PRIMARY_PAIRS, metric: str = PRIMARY_METRIC) -> pd.DataFrame:
    from .stats import holm

    if not len(df):
        return df
    df = df.copy()
    prim = df.pair.isin([f"{a} − {b}" for a, b in primary_pairs]) & (df.metric == metric)
    df["primary"] = prim
    df["p_holm"] = np.nan
    df.loc[prim, "p_holm"] = holm(df.loc[prim, "p"].tolist())
    rest = ~prim
    df.loc[rest, "p_holm_explore"] = holm(df.loc[rest, "p"].tolist()) if rest.any() else np.nan
    df["significant"] = df.p_holm < 0.05
    return df


def per_cell_compare(models: list[str], results, labels: list[str], pairs=PRIMARY_PAIRS, cells=CELLS, n_boot: int = 10_000,
                     seed: int = 42, configs_dir: str = CONFIGS) -> pd.DataFrame:
    """ผลต่างรายคู่แยกตาม cell (สำรวจ) — การทดสอบเดียวกับ E1–E3"""
    from .summarize import compare, load_per_image

    out = []
    for m in models:
        nm = names(m, configs_dir)
        for a, b in pairs:
            for c in cells:
                ka, kb = (a, c), (b, c)
                if ka in nm and kb in nm and all((Path(results) / f"{nm[k]}_per_image.csv").exists() for k in (ka, kb)):
                    r = compare(load_per_image(Path(results), nm[ka], False), load_per_image(Path(results), nm[kb], False),
                                labels, n_boot, seed)
                    r.insert(0, "cell", c)
                    r.insert(0, "pair", f"{a} − {b}")
                    r.insert(0, "model", m)
                    out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# ---------------------------------------------------------------- ตัวชี้วัดเรื่องขนาด


def fit_summary(data, spec_list: list[dict], results="results", k: int = 5) -> pd.DataFrame:
    """สัดส่วนกลุ่มใน top-5 ที่ใส่ขนมลงตามกฎ (ขนาดจากทีม) — 1 − ค่านี้ = กล่องแนะนำที่ใส่ไม่ลง"""
    from . import size as SZ

    gd, sizes = SZ.group_dims(data), SZ.dessert_sizes(data, "team")
    rows = []
    for s in spec_list:
        p = Path(results) / "rankings" / f"{s['name']}.json"
        if not p.exists():
            continue
        preds = json.loads(p.read_text(encoding="utf-8"))
        preds = {i: preds[i] for i in data.test_images if i in preds}
        t = SZ.fit_table(preds, gd, sizes, k)
        rows.append({"model": s["model"], "cond": s["cond"], "cell": s["cell"], f"fit@{k}": t[f"fit@{k}"].mean(),
                     f"fit@{k} (กฎ 3 ด้าน)": t[f"fit@{k}_thesis"].mean()})
    return pd.DataFrame(rows)


def run_records(data, spec: dict, config: str = "config.yaml") -> dict[str, dict]:
    from run_experiment import load_records

    from .e3_tools import _hash

    h = _hash(spec["path"], data)
    out = {}
    for k in range(data.n_folds):
        out.update({r["image_id"]: r for r in load_records(spec["name"], f"fold{k}", 0, config, cfg_hash=h)})
    return out


def size_estimates(data, spec: dict) -> dict:
    recs = run_records(data, spec)
    return {i: (tuple(r["size_est"]["size"]) if (r.get("size_est") or {}).get("size") else None)
            for i, r in recs.items() if i in set(data.test_images)}


def size_error_table(data, spec_list: list[dict]) -> pd.DataFrame:
    """MAE / ความคลาดเคลื่อนสัมพัทธ์ของขนาดที่ VLM ประมาณ (S4) เทียบค่าที่ทีมประมาณ ต่อ (โมเดล, cell)"""
    from . import size as SZ

    ref = SZ.dessert_sizes(data, "team")
    rows = []
    for s in [x for x in spec_list if x["cond"] == "S4"]:
        est = size_estimates(data, s)
        if not est:
            continue
        e = SZ.size_errors(est, ref)
        rows.append({"model": s["model"], "cell": s["cell"], "ภาพ": len(est), "ประมาณไม่ได้": sum(v is None for v in est.values()),
                     "MAE W": e.abs_W.mean(), "MAE L": e.abs_L.mean(), "MAE H": e.abs_H.mean(),
                     "rel err (median)": e.rel_mean.median(), "rel err ≤ 20%": (e.rel_mean <= 0.2).mean()})
    return pd.DataFrame(rows)


def filter_diagnostics(data, spec_list: list[dict]) -> pd.DataFrame:
    """ต่อ run ที่กรอง: กลุ่มที่ผ่านกฎต่อภาพ, ภาพที่ผ่านน้อยกว่า K, สัดส่วนกลุ่ม positive ที่ผ่าน (เพดานของการกรอง)"""
    from . import size as SZ
    from .pipeline import resolve_config

    gd = SZ.group_dims(data)
    rows = []
    for s in [x for x in spec_list if x["cond"] not in ("S0", "S1")]:
        recs = run_records(data, s)
        if not recs:
            continue
        cfg = resolve_config(s["path"], data.cfg)
        sz, K = cfg["size"], int(cfg["stage2"]["K"])
        nfit = [r["stage2"].get("n_fit") for r in recs.values() if r["stage2"].get("n_fit") is not None]
        if sz["source"] == "vlm":
            sizes = {i: (tuple(r["size"]["dims"]) if (r.get("size") or {}).get("dims") else None) for i, r in recs.items()}
            sizes = {i: v for i, v in sizes.items() if v}
        else:
            sizes = SZ.dessert_sizes(data, sz["source"])
        fr = SZ.filter_recall(data.gt2, data.thr, gd, sizes, data.test_images, sz["rule"], sz["tol"])
        rows.append({"model": s["model"], "cond": s["cond"], "cell": s["cell"], "ภาพ": len(recs),
                     "กรองได้ (มีขนาด)": len(nfit), "กลุ่มที่ใส่ลง/ภาพ (median)": float(np.median(nfit)) if nfit else np.nan,
                     f"ภาพที่ใส่ลง < K": int(sum(x < K for x in nfit)), "positive ที่ผ่านกฎ": fr["pass_rate"],
                     "ภาพที่ positive ถูกกรองหมด": fr["images_all_filtered"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- เลือกค่าตั้งสุดท้าย


def choose_final(summary: pd.DataFrame, models: list[str], e3_selection: dict, metric: str = "L2 nDCG@5",
                 min_gain: float = 0.01, conds=CONDS) -> dict:
    """ค่าตั้งสุดท้ายต่อโมเดล (ใช้ในเฟส 8): (เงื่อนไข, cell) ที่ดีที่สุด — ใช้ก็ต่อเมื่อดีกว่าค่าตั้งที่ E3 เลือก (S0 ของ cell นั้น)
    อย่างน้อย min_gain ไม่งั้นใช้ค่าตั้งของ E3 · S2h (สำรวจ) ไม่ถูกเลือก"""
    out = {}
    for m in models:
        s = summary[(summary.model == m) & summary.cond.isin(conds)]
        if not len(s):
            continue
        e3cell = (e3_selection.get(m) or {}).get("use", "R")
        base = s[(s.cond == "S0") & (s.cell == e3cell)]
        if not len(base):
            continue
        b = float(base[metric].iloc[0])
        best = s.sort_values(metric, ascending=False).iloc[0]
        use = (best.cond, best.cell) if float(best[metric]) >= b + min_gain else ("S0", e3cell)
        out[m] = {"use": {"cond": use[0], "cell": use[1]}, "best": {"cond": best.cond, "cell": best.cell, metric: float(best[metric])},
                  "e3_setting": {"cond": "S0", "cell": e3cell, metric: b}}
    return out


def write_final_configs(sel: dict, configs_dir: str = "configs/final", e4_dir: str = CONFIGS) -> list[str]:
    """configs/final/<โมเดล>.yaml = สำเนา config ของค่าตั้งที่เลือก (ชื่อเดิม -> ใช้ผลที่รันแล้ว)"""
    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    out = []
    for m, v in sel.items():
        src = cfg_path(v["use"]["cond"], v["use"]["cell"], m, e4_dir)
        p = D / f"{m}.yaml"
        p.write_text(f"# ค่าตั้งสุดท้ายของ {m} (เลือกใน 07_E4_size: {v['use']})\n" + src.read_text(encoding="utf-8"), encoding="utf-8")
        out.append(str(p))
    return out


def save_json(path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


# ---------------------------------------------------------------- freeze


def freeze_e4(s1_variant: str, est_variant: str, prompt_dir: str = "prompts") -> list[str]:
    """prompts/<variant>.txt -> stage1_fs_size_v1.txt / size_est_v1.txt + เพิ่มใน FROZEN.json (ของเดิมคงไว้)"""
    import hashlib
    import shutil
    from datetime import datetime

    P, written = Path(prompt_dir), []
    fz_path = P / "FROZEN.json"
    fz = json.loads(fz_path.read_text(encoding="utf-8")) if fz_path.exists() else {}
    if "stage1_fs_v1" not in fz:
        raise SystemExit("ยังไม่มี freeze ของ E2 (stage1_fs_v1) — E4 ต่อยอดจาก E2/E3")
    for variant, dst_name in ((s1_variant, S1_PROMPT), (est_variant, EST_PROMPT)):
        dst = P / f"{dst_name}.txt"
        src = P / f"{variant}.txt"
        if dst.exists() and dst.read_bytes() != src.read_bytes():
            raise SystemExit(f"{dst} มีอยู่แล้วและต่างจาก {src} — ห้ามเขียนทับ prompt ที่ freeze แล้ว")
        shutil.copyfile(src, dst)
        fz[dst_name] = hashlib.sha256(dst.read_bytes()).hexdigest()
        fz.setdefault("_from", {})[dst_name] = variant
        written.append(str(dst))
    fz["_frozen_at_E4"] = datetime.now().isoformat(timespec="seconds")
    fz_path.write_text(json.dumps(fz, indent=2), encoding="utf-8")
    written.append(str(fz_path))
    return written
