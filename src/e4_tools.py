"""เครื่องมือสำหรับเฟส 7 (07_E4_size.ipynb) — E4: ขนาดขนมที่ผู้ใช้กรอก x การตัดพื้นหลัง (R, D, B, DB จาก E3)

เงื่อนไขขนาด (ใช้วิธีเดียว):
    S0   ไม่ใช้ขนาด (= ผล E3 ของ cell นั้น — ไม่รันใหม่)
    S2   ผู้ใช้กรอกขนาดขนม -> กลุ่มกล่องที่ใส่ไม่ลง (กฎ footprint) ถูกดันไปท้ายใน stage 2
         ใช้คำตอบ stage 1 เดิมจาก cache ของ E3 (ไม่เรียก VLM เพิ่ม -> รันบน CPU ได้)
แต่ละโมเดลรัน S2 กับทั้ง 4 cell ของ E3 (R ขนม/กล่องดิบ, D ขนมตัด, B กล่องตัด, DB ตัดทั้งคู่)

คำถามหลัก (ต่อโมเดล, เฉลี่ยรายภาพข้าม 4 cell): S2 − S0 บน L2 nDCG@5 · Wilcoxon · Holm ครอบทุกโมเดล
ค่าตั้งสุดท้าย (เฟส 8) กำหนดล่วงหน้า: cell ที่ E3 เลือก + S2 — ไม่เลือกจากผล test
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .e3_tools import CELLS

CONDS = ("S0", "S2")
ALL_CONDS = CONDS
SIZE = {"S0": None, "S2": {"filter": True}}
COND_DESC = {"S0": "ไม่ใช้ขนาด (= E3)", "S2": "ผู้ใช้กรอกขนาด -> ดันกล่องที่ใส่ไม่ลงไปท้าย"}
RUN_ORDER = ["S2"]
PRIMARY_PAIRS = [("S2", "S0")]
SECONDARY_PAIRS: list[tuple[str, str]] = []
PAIR_Q = {("S2", "S0"): "กรองกล่องตามขนาดที่ผู้ใช้กรอกช่วยไหม"}
PRIMARY_METRIC = "L2_ndcg@5"
FINAL_COND = "S2"
CONFIGS = "configs/E4"
HEADER = ("# สร้างโดย src.e4_tools.write_configs — E4 ขนาดขนม x cell ของ E3 · ค่าอื่นมาจาก config.yaml (frozen)\n")


# ---------------------------------------------------------------- config


def cond_exp(cond: str, cell: str, model: str, base: str = "retrieval_k3") -> dict:
    """ค่าตั้งของ (เงื่อนไขขนาด, cell) — S0 = config ของ E3 cell นั้นทุกตัวอักษร (ชื่อเดิม -> ใช้ผลเดิม)"""
    from .e3_tools import cell_exp

    e = cell_exp(base, cell, model)
    if cond == "S0":
        return e
    if cond not in SIZE:
        raise ValueError(f"E4 ใช้เฉพาะ {ALL_CONDS} (ได้ {cond!r})")
    out = copy.deepcopy({k: v for k, v in e.items() if k != "name"})
    return {"name": f"E4_{cond}_{cell}_{model}", **out, "size": dict(SIZE[cond])}


def cfg_path(cond: str, cell: str, model: str, configs_dir: str = CONFIGS) -> Path:
    return Path(configs_dir) / f"{cond}_{cell}_{model}.yaml"


def write_configs(models: list[str], cells=CELLS, conds=ALL_CONDS, base: str = "retrieval_k3",
                  configs_dir: str = CONFIGS, overwrite: bool = False) -> list[str]:
    """configs/E4/<S0|S2>_<cell>_<model>.yaml · overwrite=False -> ไม่แตะไฟล์ที่มีอยู่แล้ว"""
    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    out = []
    for m in models:
        for c in cells:
            for s in conds:
                p = cfg_path(s, c, m, configs_dir)
                if p.exists() and not overwrite:
                    continue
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
        rows.append({"model": s["model"], "cond": s["cond"], "cell": s["cell"], f"fit@{k}": t[f"fit@{k}"].mean()})
    return pd.DataFrame(rows)


def run_records(data, spec: dict, config: str = "config.yaml") -> dict[str, dict]:
    from run_experiment import load_records

    from .e3_tools import _hash

    h = _hash(spec["path"], data)
    out = {}
    for k in range(data.n_folds):
        out.update({r["image_id"]: r for r in load_records(spec["name"], f"fold{k}", 0, config, cfg_hash=h)})
    return out


def filter_diagnostics(data, spec_list: list[dict]) -> pd.DataFrame:
    """ต่อ run ที่กรอง: กลุ่มที่ผ่านกฎต่อภาพ, ภาพที่ผ่านน้อยกว่า K, สัดส่วนกลุ่ม positive ที่ผ่าน (เพดานของการกรอง)"""
    from . import size as SZ
    from .pipeline import resolve_config

    gd = SZ.group_dims(data)
    rows = []
    for s in [x for x in spec_list if x["cond"] != "S0"]:
        recs = run_records(data, s)
        if not recs:
            continue
        cfg = resolve_config(s["path"], data.cfg)
        sz, K = cfg["size"], int(cfg["stage2"]["K"])
        nfit = [r["stage2"].get("n_fit") for r in recs.values() if r["stage2"].get("n_fit") is not None]
        sizes = SZ.dessert_sizes(data, sz["source"])
        fr = SZ.filter_recall(data.gt2, data.thr, gd, sizes, data.test_images, sz["rule"], sz["tol"])
        rows.append({"model": s["model"], "cond": s["cond"], "cell": s["cell"], "ภาพ": len(recs),
                     "กรองได้ (มีขนาด)": len(nfit), "กลุ่มที่ใส่ลง/ภาพ (median)": float(np.median(nfit)) if nfit else np.nan,
                     f"ภาพที่ใส่ลง < K": int(sum(x < K for x in nfit)), "positive ที่ผ่านกฎ": fr["pass_rate"],
                     "ภาพที่ positive ถูกกรองหมด": fr["images_all_filtered"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- เลือกค่าตั้งสุดท้าย


def choose_final(summary: pd.DataFrame, models: list[str], e3_selection: dict, metric: str = "L2 nDCG@5") -> dict:
    """ค่าตั้งสุดท้ายต่อโมเดล (เฟส 8) — กำหนดล่วงหน้า: cell ที่ E3 เลือก + S2 (ไม่เลือกจากผล test)
    ตัวเลขของ S0/S2 ใน cell นั้นแนบไว้เพื่อรายงานเท่านั้น"""
    out = {}
    for m in models:
        cell = (e3_selection.get(m) or {}).get("use")
        if not cell:
            continue
        s = summary[(summary.model == m) & (summary.cell == cell)].set_index("cond")[metric] if len(summary) else pd.Series(dtype=float)
        out[m] = {"use": {"cond": FINAL_COND, "cell": cell}, "rule": "cell ที่ E3 เลือก + S2 (กำหนดล่วงหน้า)",
                  **{c: (float(s[c]) if c in s.index else None) for c in CONDS}}
    return out


def write_final_configs(sel: dict, configs_dir: str = "configs/final", e4_dir: str = CONFIGS) -> list[str]:
    """configs/final/<โมเดล>.yaml = สำเนา config ของค่าตั้งที่เลือก (ชื่อเดิม -> ใช้ผลที่รันแล้ว)"""
    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    out = []
    for m, v in sel.items():
        src = cfg_path(v["use"]["cond"], v["use"]["cell"], m, e4_dir)
        p = D / f"{m}.yaml"
        p.write_text(f"# ค่าตั้งสุดท้ายของ {m} (07_E4_size: cell ที่ E3 เลือก + S2 = {v['use']})\n" + src.read_text(encoding="utf-8"), encoding="utf-8")
        out.append(str(p))
    return out


def save_json(path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
