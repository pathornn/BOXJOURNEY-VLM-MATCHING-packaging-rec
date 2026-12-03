"""สรุปผลจาก results/<method>_per_image.csv เป็นตาราง (ค่าเฉลี่ย + 95% bootstrap CI) และเปรียบเทียบแบบ paired

ใช้:
  python -m src.summarize B0 B1 B_random                    # ตารางผล -> results/summary.csv, results/summary.md
  python -m src.summarize B0 B1 --compare B1:B0             # + เปรียบเทียบ B1 กับ B0 (paired bootstrap, Wilcoxon/McNemar, Holm)
  python -m src.summarize B0 B1 --exclude-single            # ไม่รวมภาพที่มีผู้เลเบลคนเดียว
  python -m src.summarize B0 B1 --name baselines            # ตั้งชื่อไฟล์ผล results/summary_baselines.*
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data.common import load_cfg
from .metrics import macro_f1, micro_f1, per_label_f1
from .stats import N_BOOT, bootstrap_ci, bootstrap_ci_fn, holm, mcnemar_p, paired_bootstrap, wilcoxon_p

# ตัวชี้วัดในตารางหลัก: (คอลัมน์, ชื่อที่แสดง)
MAIN = [
    ("L1_macro_f1", "L1 macro-F1"), ("L1_micro_f1", "L1 micro-F1"), ("L1_jaccard", "L1 Jaccard"), ("L1_exact", "L1 exact"),
    ("L2_ndcg@5", "L2 nDCG@5"), ("L2_hit@1", "L2 Hit@1"), ("L2_hit@3", "L2 Hit@3"), ("L2_hit@5", "L2 Hit@5"),
    ("L2_p@5", "L2 P@5"), ("L2_r@10", "L2 R@10"), ("L2_mrr", "L2 MRR"),
    ("L3_ndcg@10", "L3 nDCG@10"), ("L3_hit@5", "L3 Hit@5"), ("L3_p@10", "L3 P@10"),
]
# ตัวชี้วัดที่ใช้ทดสอบความต่าง: (คอลัมน์, ชนิดการทดสอบ)
COMPARE = [("L1_macro_f1", "bootstrap"), ("L2_ndcg@5", "wilcoxon"), ("L2_hit@1", "mcnemar"), ("L2_hit@5", "mcnemar"),
           ("L3_ndcg@10", "wilcoxon")]


def load_per_image(results: Path, method: str, exclude_single: bool) -> pd.DataFrame:
    p = results / f"{method}_per_image.csv"
    if not p.exists():
        raise SystemExit(f"ไม่พบ {p}")
    df = pd.read_csv(p, keep_default_na=False, na_values=[""])
    for c in ("L1_true", "L1_pred"):
        df[c] = df[c].fillna("").astype(str)
    if exclude_single:
        df = df[~df.single_labeler.astype(bool)]
    return df.sort_values("image_id").reset_index(drop=True)


def _sets(col: pd.Series) -> list[set[str]]:
    return [set(x.split(";")) - {""} for x in col]


def corpus_f1(preds: list[set[str]], trues: list[set[str]], labels: list[str], kind: str, idx=None) -> float:
    if idx is not None:
        preds, trues = [preds[i] for i in idx], [trues[i] for i in idx]
    f = macro_f1 if kind == "macro" else micro_f1
    return f(preds, trues, labels)


def summarize_method(df: pd.DataFrame, labels: list[str], n_boot: int, seed: int) -> dict:
    row = {"method": df.method.iloc[0], "n_images": len(df)}
    for col, name in MAIN:
        if col in ("L1_macro_f1", "L1_micro_f1"):
            kind = "macro" if col == "L1_macro_f1" else "micro"
            P, T = _sets(df.L1_pred), _sets(df.L1_true)
            est, lo, hi = bootstrap_ci_fn(len(df), lambda idx: corpus_f1(P, T, labels, kind, idx), n_boot=n_boot, seed=seed)
        elif col in df:
            est, lo, hi = bootstrap_ci(df[col], n_boot=n_boot, seed=seed)
        else:
            est = lo = hi = np.nan
        row[name], row[f"{name} lo"], row[f"{name} hi"] = est, lo, hi
    for t, v in per_label_f1(_sets(df.L1_pred), _sets(df.L1_true), labels).items():
        row[f"F1 {t}"] = v
    return row


def compare(a: pd.DataFrame, b: pd.DataFrame, labels: list[str], n_boot: int, seed: int) -> pd.DataFrame:
    m = a.merge(b, on="image_id", suffixes=("_a", "_b"))
    rows = []
    for col, test in COMPARE:
        if col == "L1_macro_f1":
            PA, TA, PB, TB = _sets(m.L1_pred_a), _sets(m.L1_true_a), _sets(m.L1_pred_b), _sets(m.L1_true_b)
            rng = np.random.default_rng(seed)
            n = len(m)
            d0 = corpus_f1(PA, TA, labels, "macro") - corpus_f1(PB, TB, labels, "macro")
            boots = []
            for _ in range(n_boot):
                idx = rng.integers(0, n, n)
                boots.append(corpus_f1(PA, TA, labels, "macro", idx) - corpus_f1(PB, TB, labels, "macro", idx))
            boots = np.array([x for x in boots if not np.isnan(x)])
            lo, hi = np.quantile(boots, [0.025, 0.975])
            p = float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))
            rows.append({"metric": col, "diff": d0, "lo": lo, "hi": hi, "test": "paired bootstrap", "p": p, "n": n})
            continue
        if f"{col}_a" not in m:
            continue
        pb = paired_bootstrap(m[f"{col}_a"], m[f"{col}_b"], n_boot=n_boot, seed=seed)
        p = wilcoxon_p(m[f"{col}_a"], m[f"{col}_b"]) if test == "wilcoxon" else mcnemar_p(m[f"{col}_a"], m[f"{col}_b"])
        rows.append({"metric": col, "diff": pb["diff"], "lo": pb["lo"], "hi": pb["hi"], "test": test, "p": p, "n": pb["n"]})
    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p.tolist())
    df["significant"] = df.p_holm < 0.05
    return df


def to_markdown(summary: pd.DataFrame) -> str:
    cols = ["method", "n_images"] + [name for _, name in MAIN]
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in summary.iterrows():
        cells = [str(r.method), str(int(r.n_images))]
        for _, name in MAIN:
            v = r[name]
            cells.append("-" if pd.isna(v) else f"{v:.3f} [{r[f'{name} lo']:.3f}, {r[f'{name} hi']:.3f}]")
        L.append("| " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("methods", nargs="+")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--compare", nargs="*", default=[], help="คู่ที่เปรียบเทียบ เช่น B1:B0 (ผลต่าง = ซ้าย - ขวา)")
    ap.add_argument("--exclude-single", action="store_true", help="ไม่รวมภาพที่มีผู้เลเบลคนเดียว")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--name", default="")
    args = ap.parse_args(argv)
    cfg = load_cfg(args.config)
    results = Path(cfg.get("paths", {}).get("results", "results"))
    labels = list((cfg.get("data") or {}).get("box_types", ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]))
    seed = int(cfg.get("seed", 42))
    suffix = ("_" + args.name if args.name else "") + ("_nosingle" if args.exclude_single else "")

    dfs = {m: load_per_image(results, m, args.exclude_single) for m in args.methods}
    summary = pd.DataFrame([summarize_method(df, labels, args.n_boot, seed) for df in dfs.values()])
    summary.to_csv(results / f"summary{suffix}.csv", index=False)
    md = [f"# ผลการประเมิน{' (ไม่รวมภาพที่มีผู้เลเบลคนเดียว)' if args.exclude_single else ''}", "",
          f"ค่าเฉลี่ย [95% bootstrap CI, {args.n_boot:,} รอบ] บนภาพ test ทั้ง 5 fold", "", to_markdown(summary)]

    comps = []
    for pair in args.compare:
        a, b = pair.split(":")
        for m in (a, b):
            if m not in dfs:
                dfs[m] = load_per_image(results, m, args.exclude_single)
        c = compare(dfs[a], dfs[b], labels, args.n_boot, seed)
        c.insert(0, "pair", f"{a} - {b}")
        comps.append(c)
    if comps:
        comp = pd.concat(comps, ignore_index=True)
        comp["p_holm"] = holm(comp.p.tolist())          # Holm ครอบทุกการเปรียบเทียบในการเรียกครั้งนี้
        comp["significant"] = comp.p_holm < 0.05
        comp.to_csv(results / f"compare{suffix}.csv", index=False)
        md += ["", "## เปรียบเทียบแบบ paired", "", "| คู่ | metric | ผลต่าง [95% CI] | test | p | p (Holm) |", "|---|---|---|---|---|---|"]
        for _, r in comp.iterrows():
            md.append(f"| {r.pair} | {r.metric} | {r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] | {r.test} | {r.p:.4f} | "
                      f"{r.p_holm:.4f}{' *' if r.significant else ''} |")
    (results / f"summary{suffix}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    show = ["method", "n_images", "L1 macro-F1", "L2 nDCG@5", "L2 Hit@1", "L2 Hit@5", "L3 nDCG@10"]
    print(summary[show].round(3).to_string(index=False))
    if comps:
        print(comp[["pair", "metric", "diff", "lo", "hi", "test", "p_holm", "significant"]].round(4).to_string(index=False))
    print(f"เขียน {results / f'summary{suffix}.md'}")


if __name__ == "__main__":
    main()
