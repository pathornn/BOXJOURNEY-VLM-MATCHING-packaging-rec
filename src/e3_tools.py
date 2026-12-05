"""เครื่องมือสำหรับเฟส 6 (06_E3_segmentation.ipynb) — E3: ตัดพื้นหลัง ขนม (ดิบ/ตัด) x กล่อง (ดิบ/ตัด)

เงื่อนไข (cell) ต่อ (โมเดล, ไปป์ไลน์ฐาน):
    R   ขนมดิบ  + กล่องดิบ    = ไปป์ไลน์ฐานเดิม (ใช้ผล E2/E1 ที่รันแล้ว ถ้ามี — config เหมือนกันทุกตัวอักษร hash เท่ากัน)
    D   ขนมตัด  + กล่องดิบ
    B   ขนมดิบ  + กล่องตัด
    DB  ขนมตัด  + กล่องตัด
ไปป์ไลน์ฐาน (BASES): retrieval_k3 = Z1 + few-shot retrieval k = 3 (ค่าตั้งที่ E2 เลือก) · zeroshot = E1 Z1 (ทางเลือก)

- write_configs / e3_specs / status / todo / estimate_hours      สร้าง config และติดตามการรัน (โมเดลใหม่ใช้ได้ทันที)
- e3_summary / two_by_two                                        ตารางผล + 95% CI และตาราง 2x2
- factorial                                                      main effect ขนม, main effect กล่อง, interaction (รายภาพ)
- e3_factorial / e3_simple                                       คำถามล่วงหน้า (Holm) + ผลต่างรายคู่ (สำรวจ)
- restage2 / cross_table                                         แยกว่าผลมาจาก "ภาพที่ VLM เห็น" หรือ "embedding ของ stage 2" (CPU)
- choose_setting                                                 เลือกเงื่อนไขสำหรับ E4 ตามกติกาที่กำหนดไว้ล่วงหน้า
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

CELLS = ("R", "D", "B", "DB")
SEG = {"R": (False, False), "D": (True, False), "B": (False, True), "DB": (True, True)}
CELL_DESC = {"R": "ขนมดิบ + กล่องดิบ", "D": "ขนมตัด + กล่องดิบ", "B": "ขนมดิบ + กล่องตัด", "DB": "ขนมตัด + กล่องตัด"}
BASES = ("retrieval_k3", "zeroshot")
CONFIGS = "configs/E3"
PRIMARY = ("L2_ndcg@5", "L1_macro_f1")                     # ตัวชี้วัดหลัก (เหมือน E2) — Holm ครอบเฉพาะตัวนี้ x PRIMARY_CONTRASTS
PRIMARY_CONTRASTS = ("dessert", "box", "interaction")
FACT_METRICS = [("L1_macro_f1", "bootstrap"), ("L2_ndcg@5", "wilcoxon"), ("L2_hit@1", "bootstrap"),
                ("L2_hit@5", "bootstrap"), ("L3_ndcg@10", "wilcoxon")]
# น้ำหนักของแต่ละ cell (ค่าเฉลี่ยรายภาพ): main effect = ค่าเฉลี่ยของผลต่างทั้งสองระดับของอีกปัจจัย
CONTRASTS = {
    "dessert": {"R": -0.5, "B": -0.5, "D": 0.5, "DB": 0.5},
    "box": {"R": -0.5, "D": -0.5, "B": 0.5, "DB": 0.5},
    "interaction": {"R": 1.0, "D": -1.0, "B": -1.0, "DB": 1.0},
}
CONTRAST_DESC = {"dessert": "ตัดพื้นหลังภาพขนม (เฉลี่ยทั้งกล่องดิบ/ตัด)", "box": "ตัดพื้นหลังภาพกล่อง (เฉลี่ยทั้งขนมดิบ/ตัด)",
                 "interaction": "ผลร่วม: (DB − D) − (B − R)"}
SIMPLE = [("D", "R"), ("B", "R"), ("DB", "R"), ("DB", "D"), ("DB", "B")]

HEADER = ("# สร้างโดย src.e3_tools.write_configs — E3 segmentation · ค่าอื่นมาจาก config.yaml (frozen)\n"
          "# วิธีตัดภาพมาจาก config.yaml หัวข้อ segmentation (hash ของ manifest ถูกใส่ใน config hash อัตโนมัติ)\n")


# ---------------------------------------------------------------- config


def base_source(base: str, model: str) -> Path:
    """ไฟล์ config ของไปป์ไลน์ฐานจากเฟสก่อน (อาจยังไม่มีสำหรับโมเดลใหม่)"""
    if base == "retrieval_k3":
        return Path("configs/E2") / f"retrieval_k3_{model}.yaml"
    if base == "zeroshot":
        return Path("configs/E1") / f"z1_{model}.yaml"
    raise ValueError(f"base ต้องเป็น {BASES}")


def base_template(base: str, model: str) -> dict:
    """ค่าตั้งฐาน: อ่านจาก config ของ E2/E1 ถ้ามี (ผลเดิมใช้ต่อได้) ไม่งั้นสร้างจากแม่แบบ (โมเดลใหม่ — ต้องรัน R เอง)"""
    p = base_source(base, model)
    if p.exists():
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        d.setdefault("name", p.stem)
        return d
    if base == "retrieval_k3":
        return {"name": f"E3_{base}_R_{model}", "model": model, "stage1": {"enabled": True, "prompt": "stage1_fs_v1"},
                "stage3": {"enabled": False}, "few_shot": {"k": 3, "selection": "retrieval"}}
    return {"name": f"E3_{base}_R_{model}", "model": model, "stage1": True, "stage3": {"enabled": False}}


def cell_exp(base: str, cell: str, model: str) -> dict:
    d = base_template(base, model)
    if cell == "R":
        return d
    ds, bs = SEG[cell]
    out = {k: v for k, v in d.items() if k != "name"}
    return {"name": f"E3_{base}_{cell}_{model}", **out, "segmentation": {"dessert": ds, "box": bs}}


def cfg_path(base: str, cell: str, model: str, configs_dir: str = CONFIGS) -> Path:
    return Path(configs_dir) / f"{base}_{cell}_{model}.yaml"


def write_configs(models: list[str], bases=("retrieval_k3",), configs_dir: str = CONFIGS) -> list[str]:
    """configs/E3/<base>_<cell>_<model>.yaml ครบ 4 cell · R = สำเนาของ config ฐาน (ชื่อเดิม -> ใช้ผลเดิม)"""
    D = Path(configs_dir)
    D.mkdir(parents=True, exist_ok=True)
    out = []
    for m in models:
        for b in bases:
            src = base_source(b, m)
            for c in CELLS:
                p = cfg_path(b, c, m, configs_dir)
                exp = cell_exp(b, c, m)
                note = (f"# R = {src} (ชื่อเดียวกัน -> ใช้ผลที่รันแล้ว)\n" if c == "R" and src.exists() else
                        "# R ของโมเดลที่ยังไม่มีผลเฟสก่อน: ต้องรันเอง\n" if c == "R" else "")
                p.write_text(HEADER + note + yaml.safe_dump(exp, sort_keys=False, allow_unicode=True), encoding="utf-8")
                out.append(str(p))
    return out


def e3_specs(models: list[str], bases=("retrieval_k3",), configs_dir: str = CONFIGS) -> list[dict]:
    out = []
    for m in models:
        for b in bases:
            for c in CELLS:
                p = cfg_path(b, c, m, configs_dir)
                if p.exists():
                    name = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("name", p.stem)
                    out.append({"model": m, "base": b, "cell": c, "name": name, "path": str(p)})
    return out


def cell_names(model: str, base: str = "retrieval_k3", configs_dir: str = CONFIGS) -> dict[str, str]:
    return {s["cell"]: s["name"] for s in e3_specs([model], (base,), configs_dir)}


def _hash(path: str, data) -> str:
    from .pipeline import config_hash, resolve_config

    return config_hash(resolve_config(path, data.cfg))


def check_r_matches_base(data, models: list[str], bases=("retrieval_k3",), configs_dir: str = CONFIGS) -> pd.DataFrame:
    """R ของ E3 ต้องได้ hash เท่ากับ config ฐานของเฟสก่อน (ไม่งั้นจะรัน R ใหม่ทั้งหมดโดยไม่จำเป็น)"""
    rows = []
    for m in models:
        for b in bases:
            src, p = base_source(b, m), cfg_path(b, "R", m, configs_dir)
            if p.exists():
                rows.append({"model": m, "base": b, "มีผลเฟสก่อน": src.exists(),
                             "hash ตรงกัน": (_hash(str(src), data) == _hash(str(p), data)) if src.exists() else None})
    return pd.DataFrame(rows)


def status(data, models: list[str], bases=("retrieval_k3",), config: str = "config.yaml", configs_dir: str = CONFIGS) -> pd.DataFrame:
    from run_experiment import load_records, needs_retry, results_dir

    rows = []
    for s in e3_specs(models, bases, configs_dir):
        try:
            h = _hash(s["path"], data)
        except Exception as e:                       # เช่น ยังไม่ได้ตัดภาพ
            rows.append({"model": s["model"], "base": s["base"], "cell": s["cell"], "name": s["name"], "ล้ม": type(e).__name__})
            continue
        row = {"model": s["model"], "base": s["base"], "cell": s["cell"], "name": s["name"]}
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


def estimate_hours(wall: pd.DataFrame, data, model: str, bases=("retrieval_k3",), configs_dir: str = CONFIGS) -> pd.DataFrame:
    """วินาที/ภาพ จากเวลาจริง (results/E3_timing.csv · ไม่มี -> ใช้ของ E2 ถ้ามี) x ภาพที่เหลือ"""
    w = wall[wall.model == model] if len(wall) else wall
    spi = w.seconds.sum() / w.n_images.sum() if len(w) and w.n_images.sum() else np.nan
    if np.isnan(spi) and Path("results/E2_timing.csv").exists():
        e2 = pd.read_csv("results/E2_timing.csv")
        e2 = e2[(e2.model == model) & (e2.Z == "retrieval_k3")]
        spi = e2.seconds.sum() / e2.n_images.sum() if len(e2) else np.nan
    rows = []
    for s in e3_specs([model], bases, configs_dir):
        try:
            left = sum(todo(data, s["path"], s["name"], k) for k in range(data.n_folds))
        except Exception:
            left = np.nan
        rows.append({"base": s["base"], "cell": s["cell"], "ภาพที่เหลือ": left, "วินาที/ภาพ": spi,
                     "ชั่วโมงที่เหลือ": spi * left / 3600 if left else 0.0})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- index ต่อ variant


def index_for(cfg: dict, data, cache: dict):
    """CandidateIndex ที่ตรงกับ embedding ของ cfg (โหลดครั้งเดียวต่อ variant)"""
    from .pipeline import emb_variants
    from .stage2_candidates import CandidateIndex

    key = (cfg["stage2"]["sim"], *emb_variants(cfg))
    if key not in cache:
        cache[key] = CandidateIndex(data, key[0], key[1], key[2])
    return cache[key]


# ---------------------------------------------------------------- สรุปผล


def label_map(specs: list[dict]) -> dict[str, tuple[str, str, str]]:
    return {s["name"]: (s["model"], s["base"], s["cell"]) for s in specs}


def e3_summary(methods: list[str], specs: list[dict], results: str | Path, labels: list[str], n_boot: int = 10_000,
               seed: int = 42, exclude_single: bool = False) -> pd.DataFrame:
    from .summarize import load_per_image, summarize_method

    lm = label_map(specs)
    rows = [summarize_method(load_per_image(Path(results), m, exclude_single), labels, n_boot, seed) for m in methods]
    df = pd.DataFrame(rows)
    df.insert(1, "model", [lm.get(m, ("baseline", "", ""))[0] for m in df.method])
    df.insert(2, "base", [lm.get(m, ("", "", ""))[1] for m in df.method])
    df.insert(3, "cell", [lm.get(m, ("", "", m))[2] for m in df.method])
    return df


def two_by_two(summary: pd.DataFrame, model: str, base: str = "retrieval_k3", metric: str = "L2 nDCG@5",
               ci: bool = True) -> pd.DataFrame:
    """แถว = ภาพขนม (ดิบ/ตัด), คอลัมน์ = ภาพกล่อง (ดิบ/ตัด)"""
    s = summary[(summary.model == model) & (summary.base == base)].set_index("cell")

    def cell(c):
        if c not in s.index:
            return "-"
        r = s.loc[c]
        return f"{r[metric]:.3f} [{r[metric + ' lo']:.3f}, {r[metric + ' hi']:.3f}]" if ci else round(float(r[metric]), 3)

    return pd.DataFrame({"กล่องดิบ": [cell("R"), cell("D")], "กล่องตัด": [cell("B"), cell("DB")]},
                        index=["ขนมดิบ", "ขนมตัด"])


def load_cells(results: str | Path, names: dict[str, str], exclude_single: bool = False) -> dict[str, pd.DataFrame]:
    """ตารางรายภาพของ 4 cell เรียงภาพเดียวกัน (inner join) — ต้องมีครบ 4 cell"""
    from .summarize import load_per_image

    dfs = {c: load_per_image(Path(results), names[c], exclude_single) for c in CELLS}
    common = sorted(set.intersection(*(set(d.image_id) for d in dfs.values())))
    return {c: d.set_index("image_id").loc[common].reset_index() for c, d in dfs.items()}


def factorial(cells: dict[str, pd.DataFrame], labels: list[str], metrics=FACT_METRICS, contrasts=CONTRASTS,
              n_boot: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """ค่าประมาณ + 95% CI (bootstrap รายภาพ, ชุด index เดียวกันทุก contrast) + p
    ตัวชี้วัดรายภาพ: contrast รายภาพ = Σ w_c · x_c -> ค่าเฉลี่ย · p: Wilcoxon (one-sample) หรือ bootstrap
    L1 macro-F1 (ระดับชุดข้อมูล): Σ w_c · macroF1_c คำนวณใหม่ทุกรอบ bootstrap"""
    from scipy import stats as st

    from .summarize import _sets, corpus_f1

    n = len(cells["R"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    rows = []
    for col, test in metrics:
        if col == "L1_macro_f1":
            P = {c: _sets(cells[c].L1_pred) for c in CELLS}
            T = {c: _sets(cells[c].L1_true) for c in CELLS}
            full = {c: corpus_f1(P[c], T[c], labels, "macro") for c in CELLS}
            boot = {c: np.array([corpus_f1(P[c], T[c], labels, "macro", ix) for ix in idx]) for c in CELLS}
            for name, w in contrasts.items():
                est = sum(w[c] * full[c] for c in CELLS)
                b = sum(w[c] * boot[c] for c in CELLS)
                b = b[~np.isnan(b)]
                lo, hi = np.quantile(b, [0.025, 0.975])
                p = float(min(1.0, 2 * min((b <= 0).mean(), (b >= 0).mean())))
                rows.append({"contrast": name, "metric": col, "est": est, "lo": lo, "hi": hi, "test": "bootstrap", "p": p, "n": n})
            continue
        if any(col not in cells[c] for c in CELLS):
            continue
        X = np.stack([cells[c][col].to_numpy(dtype=float) for c in CELLS])          # (4, n)
        ok = ~np.isnan(X).any(axis=0)
        for name, w in contrasts.items():
            v = (np.array([w[c] for c in CELLS])[:, None] * X).sum(axis=0)
            v_ok = v[ok]
            if len(v_ok) == 0:
                continue
            bi = idx if len(v_ok) == n else np.random.default_rng(seed).integers(0, len(v_ok), size=(n_boot, len(v_ok)))
            boots = v_ok[bi].mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            if test == "wilcoxon":
                p = 1.0 if np.allclose(v_ok, 0) else float(st.wilcoxon(v_ok, zero_method="wilcox").pvalue)
            else:
                p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
            rows.append({"contrast": name, "metric": col, "est": float(v_ok.mean()), "lo": float(lo), "hi": float(hi),
                         "test": test, "p": p, "n": int(len(v_ok))})
    return pd.DataFrame(rows)


def e3_factorial(models: list[str], results: str | Path, labels: list[str], base: str = "retrieval_k3",
                 n_boot: int = 10_000, seed: int = 42, exclude_single: bool = False, configs_dir: str = CONFIGS) -> pd.DataFrame:
    """main effect ขนม, main effect กล่อง, interaction ต่อโมเดล · Holm ครอบทุกโมเดล x PRIMARY_CONTRASTS x PRIMARY"""
    from .stats import holm

    out = []
    for m in models:
        names = cell_names(m, base, configs_dir)
        if not all(c in names and (Path(results) / f"{names[c]}_per_image.csv").exists() for c in CELLS):
            continue
        f = factorial(load_cells(results, names, exclude_single), labels, n_boot=n_boot, seed=seed)
        f.insert(0, "model", m)
        out.append(f)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    prim = df.metric.isin(PRIMARY) & df.contrast.isin(PRIMARY_CONTRASTS)
    df["primary"] = prim
    df["p_holm"] = np.nan
    df.loc[prim, "p_holm"] = holm(df.loc[prim, "p"].tolist())
    df["significant"] = df.p_holm < 0.05
    df.insert(2, "คำถาม", df.contrast.map(CONTRAST_DESC))
    return df


def e3_simple(models: list[str], results: str | Path, labels: list[str], base: str = "retrieval_k3", pairs=SIMPLE,
              n_boot: int = 10_000, seed: int = 42, exclude_single: bool = False, configs_dir: str = CONFIGS) -> pd.DataFrame:
    """ผลต่างรายคู่ (ใช้การทดสอบเดียวกับ E1/E2: Wilcoxon / McNemar / bootstrap) — สำรวจ · Holm ภายในชุดนี้"""
    from .stats import holm
    from .summarize import compare, load_per_image

    out = []
    for m in models:
        names = cell_names(m, base, configs_dir)
        for a, b in pairs:
            if a in names and b in names and all((Path(results) / f"{names[x]}_per_image.csv").exists() for x in (a, b)):
                c = compare(load_per_image(Path(results), names[a], exclude_single),
                            load_per_image(Path(results), names[b], exclude_single), labels, n_boot, seed)
                c.insert(0, "pair", f"{a} − {b}")
                c.insert(0, "model", m)
                out.append(c)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    df["p_holm"] = holm(df.p.tolist())
    df["significant"] = df.p_holm < 0.05
    return df


# ---------------------------------------------------------------- แยกที่มาของผล (ไม่เรียก VLM)


def score_records(name: str, cfg: dict, data, config: str = "config.yaml") -> dict[str, dict]:
    """ผลต่อภาพของ run ที่ครบทุก fold (ค่าตั้งปัจจุบัน) — ใช้คะแนน stage 1 ของ run นั้น"""
    from run_experiment import load_records

    from .pipeline import config_hash

    h = config_hash(cfg)
    out = {}
    for k in range(data.n_folds):
        out.update({r["image_id"]: r for r in load_records(name, f"fold{k}", 0, config, cfg_hash=h)})
    missing = [i for i in data.test_images if i not in out]
    if missing:
        raise ValueError(f"{name}: ยังไม่มีผล {len(missing)} ภาพ")
    return out


def restage2(data, cfg_emb: dict, recs: dict[str, dict], index=None) -> dict[str, dict]:
    """รัน stage 2 + assemble ใหม่ด้วย embedding ของ cfg_emb แต่ใช้คะแนน stage 1 จาก recs (เช่น จาก run อื่น)
    ความนิยมนับแบบเดียวกับตอนรันจริง (fold k -> dev + fold อื่น)"""
    from .pipeline import Pipeline
    from .stage2_candidates import select_candidates

    pipe = Pipeline(cfg_emb, data, index=index)
    c, s2c = pipe.cfg, pipe.cfg["stage2"]
    preds = {}
    for k in range(data.n_folds):
        imgs = data.fold_images(k)
        pipe.set_exclude(imgs)
        for img in imgs:
            scores = ((recs[img].get("stage1") or {}).get("scores")) or None
            s2 = select_candidates(pipe.index, img, int(s2c["K"]), scores, mode=s2c["mode"], tau=float(c["tau"]),
                                   alpha=float(s2c.get("alpha", 4.0)), floor=int(s2c.get("floor", 2)),
                                   prior=pipe.prior, beta=pipe._beta())
            preds[img] = pipe.assemble(img, scores, s2, None)
    return preds


def cross_table(data, model: str, base: str = "retrieval_k3", indexes: dict | None = None, out_dir: str | Path = "results/E3x",
                configs_dir: str = CONFIGS, verbose: bool = True) -> pd.DataFrame:
    """4 x 4: คะแนน stage 1 จาก run ของ cell แถว (= ภาพที่ VLM เห็น) x embedding ของ cell คอลัมน์ (= stage 2 / L3)
    เส้นทแยง = ผลจริงของแต่ละ cell (ตรวจว่าคำนวณซ้ำได้ตรง) · เขียนผลรายภาพ results/E3x/<ชื่อ>_per_image.csv"""
    from .evaluation import evaluate
    from .pipeline import resolve_config

    indexes = {} if indexes is None else indexes
    specs = {s["cell"]: s for s in e3_specs([model], (base,), configs_dir)}
    cfgs = {c: resolve_config(specs[c]["path"], data.cfg) for c in CELLS}
    recs = {c: score_records(specs[c]["name"], cfgs[c], data) for c in CELLS}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for vc in CELLS:
        for ec in CELLS:
            preds = restage2(data, cfgs[ec], recs[vc], index_for(cfgs[ec], data, indexes))
            name = f"E3x_{base}_{model}_vlm{vc}_emb{ec}"
            per = evaluate(name, preds, data)
            per.to_csv(out_dir / f"{name}_per_image.csv", index=False)
            row = {"model": model, "VLM เห็น": vc, "embedding": ec, "name": name, "L2 nDCG@5": per["L2_ndcg@5"].mean(),
                   "L3 nDCG@10": per["L3_ndcg@10"].mean()}
            if vc == ec:
                same = np.mean([preds[i]["L2"][:10] == recs[vc][i]["pred"]["L2"][:10] for i in preds])
                row["ตรงกับผลจริง (top-10 L2)"] = same
            rows.append(row)
            if verbose:
                print(f"  {model} VLM={vc:2s} emb={ec:2s}: L2 nDCG@5 {row['L2 nDCG@5']:.3f}", flush=True)
    return pd.DataFrame(rows)


DECOMP_PAIRS = [("vlmD_embR", "vlmR_embR", "ขนมตัด: เฉพาะภาพที่ VLM เห็น"), ("vlmR_embD", "vlmR_embR", "ขนมตัด: เฉพาะ embedding stage 2"),
                ("vlmB_embR", "vlmR_embR", "กล่องตัด: เฉพาะแผ่นตัวอย่างที่ VLM เห็น"), ("vlmR_embB", "vlmR_embR", "กล่องตัด: เฉพาะ embedding stage 2")]


def decomposition_compare(models: list[str], labels: list[str], base: str = "retrieval_k3", out_dir: str | Path = "results/E3x",
                          n_boot: int = 10_000, seed: int = 42) -> pd.DataFrame:
    """ผลต่างแบบ paired ของการแยกที่มา (สำรวจ ไม่ใช่คำถามหลัก) · Holm ภายในชุดนี้"""
    from .stats import holm
    from .summarize import compare, load_per_image

    out = []
    for m in models:
        for a, b, q in DECOMP_PAIRS:
            na, nb = f"E3x_{base}_{m}_{a}", f"E3x_{base}_{m}_{b}"
            if (Path(out_dir) / f"{na}_per_image.csv").exists() and (Path(out_dir) / f"{nb}_per_image.csv").exists():
                c = compare(load_per_image(Path(out_dir), na, False), load_per_image(Path(out_dir), nb, False), labels, n_boot, seed)
                c.insert(0, "question", q)
                c.insert(0, "model", m)
                out.append(c)
    if not out:
        return pd.DataFrame()
    df = pd.concat(out, ignore_index=True)
    df["p_holm"] = holm(df.p.tolist())
    df["significant"] = df.p_holm < 0.05
    return df


# ---------------------------------------------------------------- เลือกค่าตั้งสำหรับ E4


def choose_setting(summary: pd.DataFrame, models: list[str], base: str = "retrieval_k3", metric: str = "L2 nDCG@5",
                   min_gain: float = 0.01) -> dict:
    """เงื่อนไขที่ดีที่สุดต่อโมเดล — ใช้ภาพตัดพื้นหลังก็ต่อเมื่อดีกว่า R อย่างน้อย min_gain (กำหนดก่อนดูผล เหมือน E2)"""
    out = {}
    for m in models:
        s = summary[(summary.model == m) & (summary.base == base)].set_index("cell")
        if "R" not in s.index or len(s) < 2:
            continue
        best = s[metric].idxmax()
        r = float(s.loc["R", metric])
        use = best if best != "R" and float(s.loc[best, metric]) >= r + min_gain else "R"
        ds, bs = SEG[use]
        out[m] = {"use": use, "best": best, metric: float(s.loc[best, metric]), "R": r,
                  "segmentation": {"dessert": ds, "box": bs}}
    return out


def save_json(path: str | Path, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
