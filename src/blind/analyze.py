"""เฟส 8 — วิเคราะห์คะแนนจากผู้เชี่ยวชาญ (blind)

ข้อมูลเข้า: CSV ที่ export จาก Google Form (Responses → Download .csv) หรือไฟล์แบบยาว (rater, page, box, rating)
            วางไว้ที่ data/processed/blind/<TAG>/responses/*.csv
ถอดรหัส: key.csv (หน้า, กล่อง) -> (ภาพ, กลุ่ม, ระบบ:อันดับ)

การวิเคราะห์ที่กำหนดไว้ก่อนเก็บคะแนน (design.json -> analysis_plan):
    หลัก   H@3 = ค่าเฉลี่ยของคะแนนกล่อง top-3 ของระบบ (คะแนนกล่อง = เฉลี่ยผู้ประเมิน, 0–2) / 2  -> 0–1 ต่อ (ภาพ, ระบบ)
           Friedman ข้ามระบบ (block = ภาพ) + Kendall's W · คู่หลัก: final − ระบบอื่นทุกตัว (Wilcoxon + paired bootstrap, Holm)
           ความน่าเชื่อถือ: Krippendorff's alpha (ordinal) ข้ามผู้ประเมิน บนกล่องที่ไม่ซ้ำ + bootstrap CI
    รอง    OK@3 (สัดส่วนกล่อง top-3 ที่คะแนนเฉลี่ย ≥ 1), Good@1 (กล่องอันดับ 1 คะแนนเฉลี่ย ≥ 1.5), H-nDCG@3 (ideal จาก pool ของภาพ)
           ทุกคู่ระบบ (Holm แยกชุด), รายผู้ประเมิน, รายชนิดขนม, ความคงที่ของผู้ประเมินคนเดียว (หน้าซ้ำ)
    ความสอดคล้องกับ metric อัตโนมัติ: Spearman (คะแนนกล่อง, r ของ ground truth) และ (H@3, L2 nDCG@3) ต่อ (ภาพ, ระบบ)
    สำรวจ  คะแนนของกล่องที่ใส่ขนมลง vs ไม่ลง (กฎ footprint ของ E4)
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from .. import stats as S
from .agreement import alpha_ci, interpret, krippendorff_alpha
from .make_form import EXP_Q, RATER_Q

PRIMARY = "H@3"
METRICS = ("H@3", "OK@3", "Good@1", "H-nDCG@3")
AUTO = ("L2_ndcg@3", "L2_p@3", "L2_hit@3", "L2_ndcg@5")
_GRID = re.compile(r"^\s*ภาพที่\s*(\d+)\b.*\[\s*กล่อง\s*(\d+)\b")
_VAL = re.compile(r"^\s*(\d)")

ANALYSIS_PLAN = {
    "primary_metric": PRIMARY,
    "omnibus": "Friedman (block = ภาพ) + Kendall's W",
    "primary_pairs": "final − ระบบอื่นทุกตัว · Wilcoxon signed-rank + paired bootstrap 95% CI · Holm",
    "reliability": "Krippendorff's alpha (ordinal) ข้ามผู้ประเมิน + bootstrap CI (สุ่มหน่วย) · เกณฑ์ 0.667 / 0.800",
    "validity": "Spearman: คะแนนกล่อง vs r ของ ground truth · H@3 vs L2 nDCG@3 ต่อ (ภาพ, ระบบ) · bootstrap CI สุ่มภาพ",
    "secondary": ["OK@3", "Good@1", "H-nDCG@3", "ทุกคู่ระบบ (Holm แยก)", "รายผู้ประเมิน", "รายชนิดขนม",
                  "ความคงที่ภายในผู้ประเมิน (หน้าซ้ำ)", "กล่องใส่ลง vs ไม่ลง (footprint)"],
    "exclusions": "หน้าซ้ำไม่ใช้ในคะแนนหลัก · ผู้ประเมินที่ตอบไม่ครบ < 90% ของหน้า → รายงานแยก ไม่ตัดทิ้งอัตโนมัติ",
}


# ----------------------------------------------------------------------------------------------- อ่านคำตอบ
def parse_form_csv(path: str | Path) -> pd.DataFrame:
    """CSV จาก Google Form -> (rater, submission, page, box, rating) · หัวคอลัมน์ grid = 'ภาพที่ N — ... [กล่อง b · ...]'"""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    rater_col = next((c for c in df.columns if c.strip().startswith(RATER_Q)), None)
    if rater_col is None:
        raise ValueError(f"{path}: ไม่พบคอลัมน์ '{RATER_Q}'")
    ts_col = df.columns[0]
    grid = {c: _GRID.match(c) for c in df.columns}
    grid = {c: (int(m.group(1)), int(m.group(2))) for c, m in grid.items() if m}
    if not grid:
        raise ValueError(f"{path}: ไม่พบคอลัมน์คำถาม grid (รูปแบบ 'ภาพที่ N … [กล่อง b …]')")
    exp_col = next((c for c in df.columns if c.strip().startswith(EXP_Q)), None)
    rows = []
    for i, r in df.iterrows():
        rater = r[rater_col].strip().upper()
        for c, (page, box) in grid.items():
            v = str(r[c]).strip()
            m = _VAL.match(v)
            rows.append({"rater": rater, "submission": f"{Path(path).name}#{i}", "timestamp": r[ts_col],
                         "experience": r[exp_col] if exp_col else "", "page": page, "box": box,
                         "rating": float(m.group(1)) if m else math.nan})
    return pd.DataFrame(rows)


def parse_long_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"rater", "page", "box", "rating"}
    if not need <= set(df.columns):
        raise ValueError(f"{path}: ต้องมีคอลัมน์ {sorted(need)}")
    df = df[list(need)].copy()
    df["rater"] = df.rater.astype(str).str.strip().str.upper()
    df["rating"] = pd.to_numeric(df.rating, errors="coerce")
    df["submission"] = Path(path).name
    df["timestamp"] = ""
    df["experience"] = ""
    return df


def load_responses(paths) -> tuple[pd.DataFrame, list[str]]:
    """อ่านทุกไฟล์ (โฟลเดอร์หรือรายการไฟล์) · ผู้ประเมินคนเดียวส่งหลายครั้ง -> ใช้ครั้งล่าสุด · คืน (long, หมายเหตุ)"""
    if isinstance(paths, (str, Path)) and Path(paths).is_dir():
        paths = sorted(Path(paths).glob("*.csv"))
    paths = [Path(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)]
    frames, notes = [], []
    for p in paths:
        head = pd.read_csv(p, nrows=0).columns
        frames.append(parse_long_csv(p) if {"rater", "page", "box", "rating"} <= set(head) else parse_form_csv(p))
    if not frames:
        raise SystemExit("ไม่พบไฟล์คำตอบ")
    long = pd.concat(frames, ignore_index=True)
    subs = long.groupby("rater").submission.unique()
    for rater, s in subs.items():
        if len(s) > 1:
            keep = s[-1]
            if long.timestamp.ne("").any():
                ts = long[long.rater == rater].groupby("submission").timestamp.first()
                keep = pd.to_datetime(ts, errors="coerce").idxmax() if pd.to_datetime(ts, errors="coerce").notna().any() else s[-1]
            notes.append(f"{rater} ส่ง {len(s)} ครั้ง — ใช้ครั้งล่าสุด ({keep})")
            long = long[(long.rater != rater) | (long.submission == keep)]
    long = long.drop_duplicates(["rater", "page", "box"], keep="last")
    return long.reset_index(drop=True), notes


def decode(long: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """เติม image_id, group_id, recs, is_repeat จาก key · ตรวจว่า (หน้า, กล่อง) ตรงกับ key ทุกตัว"""
    k = key[["page", "box", "image_id", "group_id", "recs", "is_repeat", "box_type"]]
    out = long.merge(k, on=["page", "box"], how="left", validate="many_to_one")
    bad = out[out.image_id.isna()]
    if len(bad):
        raise ValueError(f"มีคำตอบ {len(bad)} รายการที่ไม่อยู่ใน key (หน้า/กล่องผิด — แบบฟอร์มไม่ตรงกับ TAG นี้?)")
    out["is_repeat"] = out.is_repeat.astype(str).str.lower().isin(["true", "1"])
    return out


# ----------------------------------------------------------------------------------------------- QC
def rater_qc(dec: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    n_items = len(key)
    rows = []
    for rater, d in dec.groupby("rater"):
        v = d.rating.dropna()
        pages = d.dropna(subset=["rating"]).groupby("page").rating
        flat = (pages.nunique() == 1) & (pages.size() > 2)
        rows.append({"rater": rater, "ตอบแล้ว": int(v.size), "ครบ %": 100 * v.size / n_items,
                     "เฉลี่ย": v.mean(), "SD": v.std(), "% ให้ 0": 100 * (v == 0).mean(), "% ให้ 1": 100 * (v == 1).mean(),
                     "% ให้ 2": 100 * (v == 2).mean(), "หน้าที่ให้คะแนนเท่ากันทุกกล่อง %": 100 * flat.mean() if len(flat) else math.nan,
                     "ประสบการณ์ (ปี)": d.experience.iloc[0] if "experience" in d else ""})
    return pd.DataFrame(rows)


def intra_rater(dec: pd.DataFrame) -> pd.DataFrame:
    """หน้าซ้ำ: เทียบคะแนนของกล่องเดียวกัน (ภาพ, กลุ่ม) ระหว่างหน้าแรกกับหน้าซ้ำ ต่อผู้ประเมิน"""
    rows = []
    for rater, d in dec.groupby("rater"):
        a = d[~d.is_repeat].set_index(["image_id", "group_id"]).rating
        b = d[d.is_repeat].set_index(["image_id", "group_id"]).rating
        j = pd.concat([a.rename("first"), b.rename("repeat")], axis=1, join="inner").dropna()
        if j.empty:
            continue
        diff = (j["first"] - j["repeat"]).abs()
        rows.append({"rater": rater, "คู่": len(j), "ตรงกัน %": 100 * (diff == 0).mean(), "ต่าง ≤ 1 %": 100 * (diff <= 1).mean(),
                     "alpha (ordinal)": krippendorff_alpha(j[["first", "repeat"]].to_numpy().T, "ordinal")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- ความน่าเชื่อถือ
def rating_matrix(dec: pd.DataFrame, raters: list[str] | None = None) -> tuple[np.ndarray, list, list]:
    """(ผู้ประเมิน × หน่วย) บนหน้าที่ไม่ซ้ำ · หน่วย = (ภาพ, กลุ่ม)"""
    d = dec[~dec.is_repeat]
    if raters is not None:
        d = d[d.rater.isin(raters)]
    m = d.pivot_table(index="rater", columns=["image_id", "group_id"], values="rating", aggfunc="first")
    return m.to_numpy(dtype=float), list(m.index), list(m.columns)


def reliability(dec: pd.DataFrame, n_boot: int = 2000, seed: int = 42, raters: list[str] | None = None) -> pd.DataFrame:
    m, rs, _ = rating_matrix(dec, raters)
    rows = []
    for level in ("ordinal", "interval", "nominal"):
        a, lo, hi = alpha_ci(m, level, n_boot=n_boot, seed=seed)
        rows.append({"ระดับ": level, "alpha": a, "lo": lo, "hi": hi, "ผู้ประเมิน": len(rs), "หน่วย": m.shape[1],
                     "แปลผล": interpret(a)})
    return pd.DataFrame(rows)


def leave_one_out_alpha(dec: pd.DataFrame) -> pd.DataFrame:
    raters = sorted(dec.rater.unique())
    if len(raters) < 3:
        return pd.DataFrame()
    rows = []
    for r in raters:
        m, _, _ = rating_matrix(dec, [x for x in raters if x != r])
        rows.append({"ตัดผู้ประเมิน": r, "alpha (ordinal)": krippendorff_alpha(m, "ordinal")})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- คะแนนระบบ
def item_scores(dec: pd.DataFrame, raters: list[str] | None = None) -> pd.DataFrame:
    d = dec[~dec.is_repeat]
    if raters is not None:
        d = d[d.rater.isin(raters)]
    g = d.groupby(["image_id", "group_id"])
    out = g.rating.agg(["mean", "count", "std"]).rename(columns={"mean": "H", "count": "n_raters", "std": "sd"}).reset_index()
    first = d.drop_duplicates(["image_id", "group_id"]).set_index(["image_id", "group_id"])[["recs", "box_type"]]
    return out.join(first, on=["image_id", "group_id"])


def system_scores(items: pd.DataFrame, rankings: dict[str, dict], images: list[str], k: int = 3) -> pd.DataFrame:
    """ต่อ (ภาพ, ระบบ): H@3, OK@3, Good@1, H-nDCG@3 จากคะแนนกล่อง (เฉลี่ยผู้ประเมิน)"""
    H = items.set_index(["image_id", "group_id"]).H
    pool_by_img = items.groupby("image_id").H.apply(lambda s: sorted(s.dropna(), reverse=True))
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    rows = []
    for img in images:
        ideal = pool_by_img.get(img, [])
        idcg = float(np.sum(np.asarray(ideal[:k]) * disc[:len(ideal[:k])])) if len(ideal) else 0.0
        for sysname, rk in rankings.items():
            top = list(rk[img]["L2"])[:k]
            h = np.array([H.get((img, g), np.nan) for g in top], dtype=float)
            ok = ~np.isnan(h)
            dcg = float(np.nansum(h * disc[:len(h)]))
            rows.append({"image_id": img, "system": sysname, "H@3": np.nanmean(h) / 2 if ok.any() else np.nan,
                         "OK@3": np.mean(h[ok] >= 1) if ok.any() else np.nan,
                         "Good@1": float(h[0] >= 1.5) if ok[0] else np.nan,
                         "H-nDCG@3": dcg / idcg if idcg > 0 else np.nan, "rated": int(ok.sum())})
    return pd.DataFrame(rows)


def summary_table(sys_df: pd.DataFrame, systems: list[str], metrics=METRICS, n_boot: int = 10_000, seed: int = 42) -> pd.DataFrame:
    rows = []
    for s in systems:
        d = sys_df[sys_df.system == s]
        row = {"system": s, "ภาพ": int(d["H@3"].notna().sum())}
        for m in metrics:
            mu, lo, hi = S.bootstrap_ci(d[m], n_boot=n_boot, seed=seed)
            row[m] = mu
            row[f"{m} lo"], row[f"{m} hi"] = lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def friedman(sys_df: pd.DataFrame, systems: list[str], metric: str = PRIMARY) -> dict:
    w = sys_df.pivot(index="image_id", columns="system", values=metric)[systems].dropna()
    n, k = w.shape
    if n < 2 or k < 2:
        return {"metric": metric, "n": n, "k": k, "chi2": math.nan, "p": math.nan, "W": math.nan}
    if (w.nunique(axis=1) == 1).all():
        return {"metric": metric, "n": n, "k": k, "chi2": 0.0, "p": 1.0, "W": 0.0}
    chi2, p = st.friedmanchisquare(*[w[c].to_numpy() for c in systems])
    return {"metric": metric, "n": n, "k": k, "chi2": float(chi2), "p": float(p), "W": float(chi2 / (n * (k - 1)))}


def mean_ranks(sys_df: pd.DataFrame, systems: list[str], metric: str = PRIMARY) -> pd.Series:
    w = sys_df.pivot(index="image_id", columns="system", values=metric)[systems].dropna()
    return w.rank(axis=1, ascending=False).mean().sort_values().rename("อันดับเฉลี่ย (1 = ดีสุด)")


def pairwise(sys_df: pd.DataFrame, pairs: list[tuple[str, str]], metric: str = PRIMARY, n_boot: int = 10_000,
             seed: int = 42) -> pd.DataFrame:
    w = sys_df.pivot(index="image_id", columns="system", values=metric)
    rows = []
    for a, b in pairs:
        pb = S.paired_bootstrap(w[a], w[b], n_boot=n_boot, seed=seed)
        rows.append({"คู่": f"{a} − {b}", "metric": metric, "diff": pb["diff"], "lo": pb["lo"], "hi": pb["hi"],
                     "n": pb["n"], "p (Wilcoxon)": S.wilcoxon_p(w[a], w[b]),
                     "ชนะ/เสมอ/แพ้": f"{int((w[a] > w[b]).sum())}/{int((w[a] == w[b]).sum())}/{int((w[a] < w[b]).sum())}"})
    df = pd.DataFrame(rows)
    if len(df):
        df["p (Holm)"] = S.holm(df["p (Wilcoxon)"].tolist())
        df["มีนัยสำคัญ"] = df["p (Holm)"] < 0.05
    return df


def primary_pairs(systems: list[str], target: str = "final") -> list[tuple[str, str]]:
    return [(target, s) for s in systems if s != target] if target in systems else []


def all_pairs(systems: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(systems) for b in systems[i + 1:]]


def per_rater_system(dec: pd.DataFrame, rankings: dict[str, dict], images: list[str], k: int = 3) -> pd.DataFrame:
    """H@3 ของแต่ละระบบ คำนวณแยกผู้ประเมิน (ความทนทาน: ทุกคนเรียงระบบเหมือนกันไหม)"""
    rows = []
    for r in sorted(dec.rater.unique()):
        it = item_scores(dec, [r])
        sd = system_scores(it, rankings, images, k)
        rows.append(sd.groupby("system")["H@3"].mean().rename(r))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- เทียบ metric อัตโนมัติ / ground truth
def spearman_ci(x, y, cluster=None, n_boot: int = 2000, seed: int = 42) -> dict:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    cl = np.asarray(cluster)[m] if cluster is not None else np.arange(len(x))
    if len(x) < 3 or np.unique(x).size < 2 or np.unique(y).size < 2:
        return {"rho": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan, "n": int(len(x))}
    rho, p = st.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    ids = np.unique(cl)
    pos = {c: np.where(cl == c)[0] for c in ids}
    boots = []
    for _ in range(n_boot):
        idx = np.concatenate([pos[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        if np.unique(x[idx]).size > 1 and np.unique(y[idx]).size > 1:
            boots.append(st.spearmanr(x[idx], y[idx])[0])
    lo, hi = np.quantile(boots, [0.025, 0.975]) if boots else (math.nan, math.nan)
    return {"rho": float(rho), "lo": float(lo), "hi": float(hi), "p": float(p), "n": int(len(x))}


def auto_metrics(results: str | Path, systems: dict[str, str], images: list[str], cols=AUTO) -> pd.DataFrame:
    frames = []
    for label, method in systems.items():
        d = pd.read_csv(Path(results) / f"{method}_per_image.csv")
        d = d[d.image_id.isin(images)][["image_id", *[c for c in cols if c in d.columns]]].assign(system=label)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def human_vs_gt(items: pd.DataFrame, gt2: dict, thr: float = 0.5) -> tuple[dict, pd.DataFrame]:
    it = items.copy()
    it["r"] = [gt2.get(i, {}).get(g, 0.0) for i, g in zip(it.image_id, it.group_id)]
    rho = spearman_ci(it.H, it.r, cluster=it.image_id)
    bins = pd.cut(it.r, [-0.01, 0.0, thr - 1e-9, 1.0], labels=["r = 0 (ไม่มีใครเลือก)", f"0 < r < {thr}", f"r ≥ {thr} (positive)"])
    tab = it.groupby(bins, observed=False).H.agg(["count", "mean"]).rename(columns={"count": "กล่อง", "mean": "คะแนนเฉลี่ย (0–2)"})
    pos = it.r >= thr
    auc = math.nan
    if pos.any() and (~pos).any():
        u = st.mannwhitneyu(it.H[pos], it.H[~pos], alternative="two-sided").statistic
        auc = float(u / (pos.sum() * (~pos).sum()))
    rho["AUC (คะแนนคน แยก positive ของ GT)"] = auc
    return rho, tab


def human_vs_auto(sys_df: pd.DataFrame, auto: pd.DataFrame, metric: str = PRIMARY) -> pd.DataFrame:
    j = sys_df.merge(auto, on=["image_id", "system"], how="inner")
    rows = []
    for c in [c for c in AUTO if c in j.columns]:
        r = spearman_ci(j[metric], j[c], cluster=j.image_id)
        rows.append({"metric อัตโนมัติ": c, **r})
    return pd.DataFrame(rows)


def system_level_agreement(summary: pd.DataFrame, auto: pd.DataFrame, metric: str = PRIMARY, auto_metric: str = "L2_ndcg@3") -> pd.DataFrame:
    a = auto.groupby("system")[auto_metric].mean()
    t = summary.set_index("system")[[metric]].join(a)
    t["อันดับคน"] = t[metric].rank(ascending=False)
    t["อันดับอัตโนมัติ"] = t[auto_metric].rank(ascending=False)
    return t


def human_vs_fit(items: pd.DataFrame, gdims: dict, sizes: dict) -> pd.DataFrame:
    from ..size import fits
    it = items.copy()
    it["fits"] = [None if (sizes.get(i) is None or gdims.get(g) is None) else fits(sizes[i], gdims[g])
                  for i, g in zip(it.image_id, it.group_id)]
    it = it.dropna(subset=["fits"])
    return it.groupby("fits").H.agg(["count", "mean"]).rename(index={True: "ใส่ลง (footprint)", False: "ใส่ไม่ลง"},
                                                              columns={"count": "กล่อง", "mean": "คะแนนเฉลี่ย (0–2)"})


def by_stratum(sys_df: pd.DataFrame, strata: dict[str, str], systems: list[str], metric: str = PRIMARY) -> pd.DataFrame:
    d = sys_df.assign(g=sys_df.image_id.map(strata))
    t = d.pivot_table(index="g", columns="system", values=metric, aggfunc="mean")[systems]
    t.insert(0, "ภาพ", d.drop_duplicates("image_id").g.value_counts())
    return t.sort_values("ภาพ", ascending=False)


# ----------------------------------------------------------------------------------------------- รายงาน

def md_table(df: pd.DataFrame, index: bool = False, d: int = 3) -> str:
    """ตาราง markdown โดยไม่พึ่ง tabulate"""
    t = df.reset_index() if index else df
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return "–" if math.isnan(v) else f"{v:.{d}f}"
        return str(v)
    L = ["| " + " | ".join(map(str, t.columns)) + " |", "|" + "---|" * len(t.columns)]
    L += ["| " + " | ".join(cell(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(L)

def _fmt_ci(v, lo, hi, d=3):
    return f"{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if not any(map(lambda x: x is None or (isinstance(x, float) and math.isnan(x)), (v, lo, hi))) else "–"


def report(design: dict, qc: pd.DataFrame, intra: pd.DataFrame, rel: pd.DataFrame, summ: pd.DataFrame, fr: dict,
           ranks: pd.Series, prim: pd.DataFrame, allp: pd.DataFrame, per_rater: pd.DataFrame, gt: tuple[dict, pd.DataFrame],
           h_auto: pd.DataFrame, sys_level: pd.DataFrame, fit: pd.DataFrame | None, strat: pd.DataFrame, notes: list[str],
           simulated: bool = False) -> str:
    L = []
    if simulated:
        L += ["> ⚠ **ข้อมูลจำลอง (SIMULATED)** — ใช้ตรวจโค้ดวิเคราะห์เท่านั้น ห้ามนำไปใช้เป็นผล", ""]
    L += [f"# เฟส 8 ประเมินแบบ blind โดยผู้เชี่ยวชาญ ({design['tag']})", "",
          f"ภาพ test {design['n_images']} ภาพ (สุ่มแบ่งชั้นตามชนิดขนม, seed {design['seed']}) · กล่อง top-{design['k']} ของ "
          f"{len(design['systems'])} ระบบ รวมเป็น pool ต่อภาพ ({design['n_items_unique']} กล่องที่ไม่ซ้ำ + หน้าซ้ำ "
          f"{design['n_repeat']} หน้า) · สลับลำดับ ซ่อนชื่อระบบ · คะแนน 0 = ไม่เหมาะ, 1 = พอใช้, 2 = เหมาะ", "",
          "ระบบ: " + " · ".join(f"`{k}` = {v}" for k, v in design["systems"].items()), ""]
    if notes:
        L += ["หมายเหตุการอ่านคำตอบ: " + "; ".join(notes), ""]
    L += ["## ผู้ประเมินและความน่าเชื่อถือ", "", md_table(qc, d=2), ""]
    if len(intra):
        L += ["ความคงที่ภายในผู้ประเมิน (หน้าซ้ำ):", "", md_table(intra), ""]
    L += ["Krippendorff's alpha ข้ามผู้ประเมิน (กล่องที่ไม่ซ้ำ):", "",
          md_table(rel.assign(**{"alpha [95% CI]": [_fmt_ci(a, l, h) for a, l, h in zip(rel.alpha, rel.lo, rel.hi)]})
             [["ระดับ", "alpha [95% CI]", "ผู้ประเมิน", "หน่วย", "แปลผล"]]), ""]
    L += ["## ผลหลัก", "", "ค่าเฉลี่ย [95% bootstrap CI] ต่อภาพ:", ""]
    t = summ[["system", "ภาพ"]].copy()
    for m in METRICS:
        t[m] = [_fmt_ci(v, l, h) for v, l, h in zip(summ[m], summ[f"{m} lo"], summ[f"{m} hi"])]
    L += [md_table(t), "",
          f"Friedman ({fr['metric']}): χ² = {fr['chi2']:.2f}, df = {fr['k'] - 1}, p = {fr['p']:.4f}, Kendall's W = {fr['W']:.3f} (n = {fr['n']} ภาพ)", "",
          "อันดับเฉลี่ย: " + " · ".join(f"{s} {v:.2f}" for s, v in ranks.items()), ""]
    if len(prim):
        L += ["คู่หลัก (Holm):", "", _pairs_md(prim), ""]
    if len(allp):
        L += ["ทุกคู่ (สำรวจ, Holm แยกชุด):", "", _pairs_md(allp), ""]
    if len(per_rater):
        L += ["H@3 แยกผู้ประเมิน:", "", md_table(per_rater, index=True), ""]
    rho, tab = gt
    L += ["## เทียบกับ ground truth และ metric อัตโนมัติ", "",
          f"คะแนนกล่อง (เฉลี่ยผู้ประเมิน) vs r ของ ground truth: Spearman ρ = {_fmt_ci(rho['rho'], rho['lo'], rho['hi'])}, "
          f"n = {rho['n']} กล่อง · AUC = {rho['AUC (คะแนนคน แยก positive ของ GT)']:.3f}", "", md_table(tab, index=True), "",
          "H@3 vs metric อัตโนมัติ ต่อ (ภาพ, ระบบ):", "",
          md_table(h_auto.assign(**{"ρ [95% CI]": [_fmt_ci(a, l, h) for a, l, h in zip(h_auto.rho, h_auto.lo, h_auto.hi)]})
                [["metric อัตโนมัติ", "ρ [95% CI]", "p", "n"]], d=4), "",
          "ระดับระบบ (เฉลี่ยบนภาพชุดนี้):", "", md_table(sys_level, index=True), ""]
    if fit is not None and len(fit):
        L += ["## สำรวจ: ขนาด", "", "คะแนนของกล่องที่ใส่ขนมลง/ไม่ลง ตามกฎ footprint (ขนาดขนมจากทีม):", "", md_table(fit, index=True), ""]
    L += ["## แยกชนิดขนม (H@3, สำรวจ — บางชนิดมีไม่กี่ภาพ)", "", md_table(strat, index=True), ""]
    return "\n".join(L)


def _pairs_md(df: pd.DataFrame) -> str:
    t = df.copy()
    t["ผลต่าง [95% CI]"] = [f"{d:+.3f} [{l:+.3f}, {h:+.3f}]" for d, l, h in zip(t["diff"], t.lo, t.hi)]
    t["p (Holm)"] = [f"{p:.4f}{' *' if s else ''}" for p, s in zip(t["p (Holm)"], t["มีนัยสำคัญ"])]
    return md_table(t[["คู่", "metric", "ผลต่าง [95% CI]", "ชนะ/เสมอ/แพ้", "p (Wilcoxon)", "p (Holm)"]], d=4)


# ----------------------------------------------------------------------------------------------- รวมทุกขั้น
def comments(paths) -> pd.DataFrame:
    """ความเห็นเพิ่มเติมจาก Google Form (ถ้ามี)"""
    if isinstance(paths, (str, Path)) and Path(paths).is_dir():
        paths = sorted(Path(paths).glob("*.csv"))
    rows = []
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        rc = next((c for c in df.columns if c.strip().startswith(RATER_Q)), None)
        cc = next((c for c in df.columns if c.strip().startswith("ความเห็นเพิ่มเติม")), None)
        if rc and cc:
            rows += [{"rater": r.strip().upper(), "ความเห็น": t} for r, t in zip(df[rc], df[cc]) if str(t).strip()]
    return pd.DataFrame(rows)


def run_all(data, design: dict, key: pd.DataFrame, long: pd.DataFrame, rankings: dict[str, dict], results: str | Path = "results",
            prefix: str | None = None, exclude: list[str] | None = None, simulated: bool = False, n_boot: int = 10_000,
            seed: int = 42, notes: list[str] | None = None) -> dict:
    """วิเคราะห์ทั้งหมดตามแผน แล้วเขียน results/<prefix>_*.csv + <prefix>_report.md · คืน dict ของตาราง"""
    from ..size import dessert_sizes, group_dims
    R = Path(results)
    prefix = prefix or (f"blind_{design['tag']}" + ("_SIMULATED" if simulated else ""))
    systems = list(design["systems"])
    images = design["images"]
    dec_all = decode(long, key)
    dec = dec_all[~dec_all.rater.isin(exclude or [])]
    out = {"dec": dec, "qc": rater_qc(dec_all, key), "intra": intra_rater(dec_all)}
    out["reliability"] = reliability(dec, n_boot=min(n_boot, 2000), seed=seed)
    out["loo_alpha"] = leave_one_out_alpha(dec)
    out["items"] = items = item_scores(dec)
    out["sys"] = sd = system_scores(items, rankings, images, design["k"])
    out["summary"] = summ = summary_table(sd, systems, n_boot=n_boot, seed=seed)
    out["friedman"] = {m: friedman(sd, systems, m) for m in METRICS}
    out["ranks"] = mean_ranks(sd, systems)
    out["primary"] = pairwise(sd, primary_pairs(systems), PRIMARY, n_boot, seed)
    out["all_pairs"] = pd.concat([pairwise(sd, all_pairs(systems), m, n_boot, seed) for m in METRICS], ignore_index=True)
    out["per_rater"] = per_rater_system(dec, rankings, images, design["k"])
    out["auto"] = auto = auto_metrics(R, design["systems"], images)
    out["gt"] = human_vs_gt(items, data.gt2, data.thr)
    out["h_auto"] = human_vs_auto(sd, auto)
    out["sys_level"] = system_level_agreement(summ, auto)
    try:
        out["fit"] = human_vs_fit(items, group_dims(data), dessert_sizes(data, "team"))
    except SystemExit:
        out["fit"] = None
    tags = pd.read_csv(data.paths["processed"] / "dessert_tags.csv")
    out["strata"] = by_stratum(sd, dict(zip(tags.image_id, tags.dessert_type)), systems)
    allp = out["all_pairs"]
    md = report(design, out["qc"], out["intra"], out["reliability"], summ, out["friedman"][PRIMARY], out["ranks"],
                out["primary"], allp[allp.metric == PRIMARY], out["per_rater"], out["gt"], out["h_auto"], out["sys_level"],
                out["fit"], out["strata"], (notes or []) + ([f"ตัดผู้ประเมิน {exclude} ออกจากคะแนนหลัก"] if exclude else []),
                simulated)
    sec = ["", "## เกณฑ์รอง (Friedman ต่อ metric)", ""] + [
        f"- {m}: χ² = {f['chi2']:.2f}, p = {f['p']:.4f}, W = {f['W']:.3f}" for m, f in out["friedman"].items()]
    md += "\n".join(sec) + "\n"
    R.mkdir(parents=True, exist_ok=True)
    items.to_csv(R / f"{prefix}_items.csv", index=False)
    sd.to_csv(R / f"{prefix}_system_scores.csv", index=False)
    summ.to_csv(R / f"{prefix}_summary.csv", index=False)
    pd.concat([out["primary"].assign(set="primary"), allp.assign(set="all")]).to_csv(R / f"{prefix}_pairs.csv", index=False)
    out["reliability"].to_csv(R / f"{prefix}_reliability.csv", index=False)
    out["qc"].to_csv(R / f"{prefix}_raters.csv", index=False)
    (R / f"{prefix}_report.md").write_text(md, encoding="utf-8")
    out["report"] = md
    out["files"] = [str(R / f"{prefix}_{x}") for x in ("items.csv", "system_scores.csv", "summary.csv", "pairs.csv",
                                                       "reliability.csv", "raters.csv", "report.md")]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--responses", nargs="*", help="ไฟล์คำตอบ (ไม่ใส่ = ทุกไฟล์ใน data/processed/blind/<TAG>/responses/)")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    from ..evaluation import load_eval_data
    from .make_form import blind_dirs, load_rankings
    data = load_eval_data(a.config)
    D = blind_dirs(data.paths["processed"], a.tag)
    design = json.loads((D["key"] / "design.json").read_text(encoding="utf-8"))
    key = pd.read_csv(D["key"] / "key.csv")
    long, notes = load_responses(a.responses or D["responses"])
    out = run_all(data, design, key, long, load_rankings(design["systems"]), data.cfg.get("paths", {}).get("results", "results"),
                  notes=notes)
    print(out["report"])
    print("\nเขียน:", *out["files"], sep="\n  ")


if __name__ == "__main__":
    main()
