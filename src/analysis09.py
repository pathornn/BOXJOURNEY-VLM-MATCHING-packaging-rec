"""เครื่องมือสำหรับ 09_analysis.ipynb — ภาพรวม/กราฟละเอียดของเฟส 01–07 (อ่านผลที่มีอยู่แล้ว ไม่เรียก VLM)

ทุกตัวเลขคำนวณใหม่จาก results/<method>_per_image.csv (ค่าเฉลี่ยรายภาพ + 95% bootstrap CI) ให้ทุกกราฟใช้ฐานเดียวกัน
ผลการทดสอบสถิติ (p, Holm) อ่านจากไฟล์ *_compare.csv ของแต่ละเฟส — 09 ไม่ทดสอบใหม่ (ไม่เพิ่มการทดสอบ)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import macro_f1, micro_f1, per_label_f1

BOX_TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]
TYPE_COLORS = {"CakeBox": "#C9582A", "FlatPastryBox": "#1F6F75", "SnackBox": "#B08D2E", "CookieBagBox": "#6B5B95"}
BASE_COLORS = {"B0": "#7A7A7A", "B1": "#A9A9A9", "B_random": "#D0D0D0", "B_knn": "#2E4057", "B1_groupmean": "#BDBDBD"}
CELLS = ["R", "D", "B", "DB"]
KS = [1, 3, 5, 10]

# ชื่อที่แสดงของตัวชี้วัด (คอลัมน์ใน per_image -> ชื่อในกราฟ)
METRICS = {"L1_macro_f1": "L1 macro-F1", "L1_micro_f1": "L1 micro-F1", "L1_jaccard": "L1 Jaccard", "L1_exact": "L1 exact",
           "L1_f1": "L1 example-F1", "L2_ndcg@5": "L2 nDCG@5", "L2_hit@1": "L2 Hit@1", "L2_hit@3": "L2 Hit@3",
           "L2_hit@5": "L2 Hit@5", "L2_p@5": "L2 P@5", "L2_r@10": "L2 R@10", "L2_mrr": "L2 MRR",
           "L3_ndcg@10": "L3 nDCG@10", "L3_hit@5": "L3 Hit@5"}
CORPUS = {"L1_macro_f1": "macro", "L1_micro_f1": "micro"}


# ---------------------------------------------------------------- อ่านผล
class Store:
    """อ่าน results/<method>_per_image.csv ครั้งเดียวต่อ method (None ถ้าไม่มี)"""

    def __init__(self, results: str | Path = "results"):
        self.root = Path(results)
        self._c: dict[str, pd.DataFrame | None] = {}

    def get(self, method: str) -> pd.DataFrame | None:
        if method not in self._c:
            p = self.root / f"{method}_per_image.csv"
            if not p.exists():
                self._c[method] = None
            else:
                df = pd.read_csv(p, keep_default_na=False, na_values=[""])
                for c in ("L1_true", "L1_pred"):
                    if c in df:
                        df[c] = df[c].fillna("").astype(str)
                self._c[method] = df.sort_values("image_id").reset_index(drop=True)
        return self._c[method]

    def has(self, method: str) -> bool:
        return self.get(method) is not None

    def available(self, methods) -> list[str]:
        return [m for m in methods if self.has(m)]

    def config(self, method: str) -> dict:
        p = self.root / f"{method}_config.json"
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def json(self, name: str) -> dict:
        p = self.root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

    def csv(self, name: str) -> pd.DataFrame | None:
        p = self.root / name
        return pd.read_csv(p) if p.exists() else None


def sets(col) -> list[set[str]]:
    return [set(str(x).split(";")) - {"", "nan"} for x in col]


# ---------------------------------------------------------------- ชื่อการทดลอง
def names(model: str, e3_cell: str | None = None) -> dict:
    """ชื่อ method ของทุกเฟสสำหรับโมเดลหนึ่ง"""
    out = {f"Z{z}": f"E1_Z{z}_{model}" for z in (1, 2, 3)}
    out.update({f"{s}_k{k}": f"E2_{s}_k{k}_{model}" for s in ("retrieval", "random") for k in (1, 3, 5)})
    out.update({f"E3_{c}": (f"E2_retrieval_k3_{model}" if c == "R" else f"E3_retrieval_k3_{c}_{model}") for c in CELLS})
    out.update({f"S2_{c}": f"E4_S2_{c}_{model}" for c in CELLS})
    if e3_cell:
        out["E3_sel"] = out[f"E3_{e3_cell}"]
        out["final"] = out[f"S2_{e3_cell}"]
    return out


def selections(store: Store) -> dict:
    """cell ที่ E3 เลือกต่อโมเดล + ค่าตั้งสุดท้ายของ E4"""
    e3 = (store.json("E3_selection.json").get("per_model") or {})
    e4 = (store.json("E4_selection.json").get("per_model") or {})
    out = {}
    for m in set(e3) | set(e4):
        cell = ((e4.get(m) or {}).get("use") or {}).get("cell") or (e3.get(m) or {}).get("use")
        out[m] = {"e3_cell": (e3.get(m) or {}).get("use"), "final_cell": cell}
    return out


# ---------------------------------------------------------------- ค่าเฉลี่ย + CI
def _boot_idx(n: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def mean_ci(df: pd.DataFrame, metric: str, n_boot: int = 2000, seed: int = 42, labels=BOX_TYPES) -> tuple[float, float, float]:
    """ค่าเฉลี่ย [95% CI] — L1 macro/micro-F1 คิดทั้งชุด (corpus) แล้ว bootstrap รายภาพ"""
    if metric in CORPUS:
        P, T = sets(df.L1_pred), sets(df.L1_true)
        f = macro_f1 if CORPUS[metric] == "macro" else micro_f1
        est = f(P, T, labels)
        idx = _boot_idx(len(df), n_boot, seed)
        bs = np.array([f([P[i] for i in r], [T[i] for i in r], labels) for r in idx])
    else:
        v = df[metric].to_numpy(float)
        est = float(np.nanmean(v))
        idx = _boot_idx(len(v), n_boot, seed)
        bs = np.nanmean(v[idx], axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def table(store: Store, methods: dict | list, metrics=("L1_macro_f1", "L2_ndcg@5", "L2_hit@1", "L2_hit@5", "L3_ndcg@10"),
          n_boot: int = 2000, seed: int = 42) -> pd.DataFrame:
    """ตารางยาว: label, method, metric, mean, lo, hi (ข้าม method ที่ไม่มีผล)"""
    items = methods.items() if isinstance(methods, dict) else [(m, m) for m in methods]
    rows = []
    for lab, m in items:
        df = store.get(m)
        if df is None:
            continue
        for k in metrics:
            if k not in CORPUS and k not in df:
                continue
            est, lo, hi = mean_ci(df, k, n_boot, seed)
            rows.append({"label": lab, "method": m, "metric": k, "mean": est, "lo": lo, "hi": hi, "n": len(df)})
    return pd.DataFrame(rows)


def wide(t: pd.DataFrame, fmt: bool = True) -> pd.DataFrame:
    """ตารางยาว -> กว้าง (แถว = label, คอลัมน์ = ตัวชี้วัด) แสดง 'mean [lo, hi]'"""
    if not len(t):
        return pd.DataFrame()
    t = t.copy()
    t["v"] = t.apply(lambda r: f"{r['mean']:.3f} [{r.lo:.3f}, {r.hi:.3f}]" if fmt else r["mean"], axis=1)
    w = t.pivot_table(index="label", columns="metric", values="v", aggfunc="first", sort=False)
    return w[[c for c in t.metric.unique() if c in w]].rename(columns=METRICS)


def per_type_f1(df: pd.DataFrame, labels=BOX_TYPES) -> dict:
    return per_label_f1(sets(df.L1_pred), sets(df.L1_true), labels)


def pred_rate(df: pd.DataFrame, col: str = "L1_pred", labels=BOX_TYPES) -> dict:
    S = sets(df[col])
    return {t: float(np.mean([t in s for s in S])) for t in labels}


def failures(store: Store, models: list[str]) -> pd.DataFrame:
    """n_failed (VLM ตอบไม่ได้/JSON ผิด -> ใช้ลำดับสำรอง) ของทุก run ต่อโมเดล"""
    rows = []
    for m in models:
        for key, meth in names(m).items():
            if key.startswith("E3_R"):
                continue
            c = store.config(meth)
            df = store.get(meth)
            if c or df is not None:
                n = len(df) if df is not None else np.nan
                rows.append({"model": m, "run": key, "method": meth, "n_failed": int(c.get("n_failed", 0) or 0), "n": n})
    out = pd.DataFrame(rows)
    if len(out):
        out["rate"] = out.n_failed / out.n
    return out


def label_agreement(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """สัดส่วนภาพที่ชุดประเภท L1 ที่ทายตรงกันทุกตัว"""
    m = a.merge(b, on="image_id", suffixes=("_a", "_b"))
    return float(np.mean([x == y for x, y in zip(sets(m.L1_pred_a), sets(m.L1_pred_b))]))


def paired_delta(a: pd.DataFrame, b: pd.DataFrame, metric: str = "L2_ndcg@5") -> pd.Series:
    m = a[["image_id", metric]].merge(b[["image_id", metric]], on="image_id", suffixes=("_a", "_b"))
    return (m[f"{metric}_a"] - m[f"{metric}_b"]).set_axis(m.image_id)


def gini(x) -> float:
    x = np.sort(np.asarray(x, float))
    if not len(x) or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def parse_ci(s: str) -> tuple[float, float]:
    m = re.findall(r"-?\d+\.?\d*", str(s))
    return (float(m[0]), float(m[1])) if len(m) >= 2 else (np.nan, np.nan)


# ---------------------------------------------------------------- กราฟ
def setup_style():
    import matplotlib as mpl

    mpl.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6, "axes.titlesize": 11,
                         "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
                         "legend.frameon": False, "axes.titleweight": "bold", "figure.autolayout": False})


def forest(ax, df: pd.DataFrame, label_col: str = "label", est="diff", lo="lo", hi="hi", sig: str | None = "significant",
           color="#C9582A", xlabel="difference [95% CI]", title=None):
    """forest plot: จุด = ผลต่าง, เส้น = 95% CI, จุดทึบ = มีนัยสำคัญหลัง Holm"""
    d = df.reset_index(drop=True)
    y = np.arange(len(d))[::-1]
    cols = d[color] if isinstance(color, str) and color in d else [color] * len(d)
    for yi, (_, r), c in zip(y, d.iterrows(), cols):
        ax.plot([r[lo], r[hi]], [yi, yi], color=c, lw=1.6, solid_capstyle="round")
        filled = bool(r[sig]) if sig and sig in d else True
        ax.plot(r[est], yi, "o", ms=6, color=c, mfc=c if filled else "white", mew=1.5)
    ax.axvline(0, color="#444", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(d[label_col])
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", alpha=0)
    if title:
        ax.set_title(title)
    return ax


def heatmap(ax, mat: pd.DataFrame, fmt="{:.3f}", cmap="YlGnBu", center: float | None = None, vmin=None, vmax=None,
            title=None, cbar=True, fontsize=8, lim: float | None = None, rot: float | None = None):
    """ตารางสี + ตัวเลขในช่อง · center = ค่ากลางของสเกลสองฝั่ง (lim = ระยะจากค่ากลาง ใช้ร่วมกันหลายกราฟได้)"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize, TwoSlopeNorm

    v = mat.to_numpy(float)
    vals = v[np.isfinite(v)]
    if center is not None:
        L = lim or (np.nanmax(np.abs(vals - center)) if len(vals) else 1.0) or 1e-9
        norm = TwoSlopeNorm(vcenter=center, vmin=center - L, vmax=center + L)
        cmap = "RdBu_r" if cmap == "YlGnBu" else cmap
    else:
        lo = vmin if vmin is not None else (np.nanmin(vals) if len(vals) else 0)
        hi = vmax if vmax is not None else (np.nanmax(vals) if len(vals) else 1)
        norm = Normalize(lo, hi if hi > lo else lo + 1e-9)
    im = ax.imshow(v, cmap=cmap, norm=norm, aspect="auto")
    labels = [str(c) for c in mat.columns]
    r = rot if rot is not None else (30 if max(map(len, labels or [""])) > 3 else 0)
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(labels, rotation=r, ha="right" if r else "center")
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.grid(False)
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            if np.isfinite(v[i, j]):
                t = float(norm(v[i, j]))
                dark = abs(t - 0.5) > 0.3 if center is not None else t > 0.6
                ax.text(j, i, fmt.format(v[i, j]), ha="center", va="center", fontsize=fontsize,
                        color="white" if dark else "#222")
    if cbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    if title:
        ax.set_title(title)
    return im


def legend_below(ax, ncol=3, y=None, **kw):
    """legend ใต้กราฟ · ถ้าแกน x มีชื่อ เลื่อนลงอีกเพื่อไม่ทับ"""
    y = y if y is not None else (-0.2 if ax.get_xlabel() else -0.12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, **kw)


def spread(values, min_gap: float) -> list[float]:
    """เลื่อนตำแหน่งป้ายให้ห่างกันอย่างน้อย min_gap (คงลำดับเดิม) — ป้ายท้ายเส้นไม่ทับกัน"""
    order = np.argsort(values)
    out = np.array(values, float)
    for a, b in zip(order[:-1], order[1:]):
        if out[b] - out[a] < min_gap:
            out[b] = out[a] + min_gap
    return out.tolist()


def bars_ci(ax, t: pd.DataFrame, labels: list[str], colors: list[str], metric: str, title=None, ref: dict | None = None,
            hatch=None):
    """แท่ง + 95% CI ของตัวชี้วัดเดียว (t = ตารางยาวจาก table())"""
    d = t[t.metric == metric].set_index("label").reindex(labels)
    x = np.arange(len(labels))
    ax.bar(x, d["mean"], color=colors, edgecolor="white", hatch=hatch)
    ax.errorbar(x, d["mean"], yerr=[d["mean"] - d.lo, d.hi - d["mean"]], fmt="none", ecolor="#333", capsize=3, lw=1)
    for xi, v in zip(x, d["mean"]):
        if np.isfinite(v):
            ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for name, (val, ls) in (ref or {}).items():
        ax.axhline(val, ls=ls, color="#555", lw=1, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_title(title or METRICS.get(metric, metric))
    if ref:
        ax.legend(loc="lower right")
    return ax


class Saver:
    """บันทึกกราฟเป็น figures/09/<ลำดับ>_<ชื่อ>.png และจดรายการไว้ทำสารบัญ"""

    def __init__(self, root: str | Path = "figures/09"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.items: list[tuple[str, str]] = []

    def __call__(self, fig, name: str, caption: str = ""):
        p = self.root / f"{len(self.items) + 1:02d}_{name}.png"
        fig.savefig(p, bbox_inches="tight")
        self.items.append((str(p), caption))
        return p

    def index_md(self) -> str:
        return "\n".join(f"{i:02d}. `{p}` — {c}" for i, (p, c) in enumerate(self.items, 1))
