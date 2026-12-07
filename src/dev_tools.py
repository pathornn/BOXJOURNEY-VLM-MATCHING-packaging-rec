"""เครื่องมือวิเคราะห์สำหรับเฟส 3 (03_pipeline_dev.ipynb) — ใช้กับ dev set เท่านั้น

- dev_baselines      B0 / B1 บนภาพ dev (เป็นจุดเทียบระหว่างออกแบบ prompt)
- stage1_sweep       เลือก tau จากคะแนน stage 1 ที่เก็บไว้ (ไม่ต้องเรียก VLM ซ้ำ)
- dev_summary        ตารางค่าเฉลี่ย + 95% bootstrap CI บน dev
- single_perm_preds  ผลแบบรอบเดียว (perm 0) เทียบกับ Borda หลายรอบ
- position_bias      ตำแหน่งใน grid ที่ VLM เลือก (ควรกระจายเท่าๆ กันถ้าไม่มี bias)
- perm_agreement / repeat_stability   ความคงที่ระหว่างรอบสลับ และระหว่างการรันซ้ำ
- call_stats         เวลา/token/JSON ผิดรูปแบบ จาก runs/<name>.jsonl
- freeze             เขียน prompt v1 + FROZEN.json + ค่าใน config.yaml + config ของ E1
v2:
- ordering_sweep     ลอง alpha (น้ำหนักประเภท) x beta (ความนิยม) ของ stage 2 แบบไม่เรียก VLM
- loo_choose         ประเมินแบบ leave-one-out ว่าการเลือกค่าบน dev 30 ภาพ "มองโลกในแง่ดี" เกินไปแค่ไหน
- refuse / lambda_sweep   ผสมผล VLM กับคะแนน stage 2 ด้วย lambda ต่างๆ จากผลที่เก็บไว้ (ไม่เรียก VLM ซ้ำ)
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from .metrics import macro_f1, micro_f1
from .stats import bootstrap_ci

KEY_METRICS = ["L1_jaccard", "L1_f1", "L2_ndcg@5", "L2_hit@1", "L2_hit@5", "L2_mrr", "L3_ndcg@10"]


# ---------------------------------------------------------------- baseline บน dev


def dev_baselines(data, index) -> dict[str, dict]:
    """B0_dev: ความนิยมจากภาพใน 5 fold (ไม่ใช่ dev) · B1_dev: SigLIP ตามค่าที่เลือกในเฟส 2 (results/B1_config.json)"""
    from .baselines.popular import _popularity
    from .baselines.siglip import l1_from_probs, type_probs

    train = [i for k in range(data.n_folds) for i in data.fold_images(k)]
    groups, skus = list(data.groups.group_id), list(data.skus.sku)
    l1 = _popularity(data.gt1, train, data.box_types, data.thr)
    rate = {t: sum(data.gt1.get(i, {}).get(t, 0) >= data.thr for i in train) / len(train) for t in data.box_types}
    b0 = {"L1_rank": l1, "L1_pred": [t for t in l1 if rate[t] >= 0.5] or l1[:1],
          "L2": _popularity(data.gt2, train, groups, data.thr), "L3": _popularity(data.gt3, train, skus, data.thr)}
    preds = {"B0_dev": {i: b0 for i in data.dev_images}}

    p = Path(data.cfg.get("paths", {}).get("results", "results")) / "B1_config.json"
    b1cfg = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"L1_prompt_set": "name", "L1_tau": 0.25}
    X = np.stack([index.E[i] for i in data.dev_images])
    ranks, l1p = l1_from_probs(type_probs(X, index.txt, b1cfg["L1_prompt_set"], data.box_types, index.meta["logit_scale"]),
                               data.box_types, float(b1cfg["L1_tau"]))
    b1 = {}
    for n, img in enumerate(data.dev_images):
        order = np.argsort(-(index.G_rep @ index.E[img]))
        ss = index.sku_sims(img)
        b1[img] = {"L1_rank": ranks[n], "L1_pred": l1p[n], "L2": [index.gids[j] for j in order],
                   "L3": sorted(index.sku_list, key=lambda s: -ss[s])}
    preds["B1_dev"] = b1
    return preds


# ---------------------------------------------------------------- stage 1


def stage1_sweep(records: list[dict], data, taus=None) -> pd.DataFrame:
    """macro/micro-F1, Jaccard, exact ของ L1 ที่ tau ต่างๆ จากคะแนนที่เก็บไว้"""
    from .stage1_type import l1_from_scores

    taus = taus if taus is not None else [round(x, 2) for x in np.arange(0.1, 0.91, 0.05)]
    recs = [r for r in records if r.get("stage1", {}).get("scores")]
    trues = [{t for t, v in data.gt1.get(r["image_id"], {}).items() if v >= data.thr} for r in recs]
    rows = []
    for tau in taus:
        preds = [set(l1_from_scores(r["stage1"]["scores"], data.box_types, tau)[1]) for r in recs]
        jac = np.mean([len(p & t) / len(p | t) if (p | t) else 1.0 for p, t in zip(preds, trues)])
        rows.append({"tau": tau, "macro_f1": macro_f1(preds, trues, data.box_types), "micro_f1": micro_f1(preds, trues, data.box_types),
                     "jaccard": jac, "exact": np.mean([p == t for p, t in zip(preds, trues)]),
                     "mean_n_pred": np.mean([len(p) for p in preds]), "n": len(recs)})
    return pd.DataFrame(rows)


def best_tau(sweep: pd.DataFrame, metric: str = "macro_f1") -> float:
    """ค่าที่ดีที่สุด เสมอกันเลือก tau ที่อยู่กลางช่วงที่ดีที่สุด (ทนกว่าการเลือกขอบ)"""
    top = sweep[np.isclose(sweep[metric], sweep[metric].max())]
    return float(top.tau.iloc[len(top) // 2])


def stage1_type_scores(records: list[dict]) -> dict[str, dict]:
    return {r["image_id"]: r["stage1"]["scores"] for r in records if r.get("stage1", {}).get("scores")}


def stage1_per_type(records: list[dict], data, tau: float) -> pd.DataFrame:
    from .stage1_type import l1_from_scores

    rows = []
    for t in data.box_types:
        tp = fp = fn = 0
        s_pos, s_neg = [], []
        for r in records:
            sc = r.get("stage1", {}).get("scores")
            if not sc:
                continue
            truth = data.gt1.get(r["image_id"], {}).get(t, 0) >= data.thr
            pred = t in l1_from_scores(sc, data.box_types, tau)[1]
            tp += truth and pred
            fp += pred and not truth
            fn += truth and not pred
            (s_pos if truth else s_neg).append(sc[t])
        rows.append({"type": t, "n_true": tp + fn, "TP": tp, "FP": fp, "FN": fn,
                     "F1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan,
                     "mean score | positive": np.mean(s_pos) if s_pos else np.nan,
                     "mean score | negative": np.mean(s_neg) if s_neg else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- ตารางผล dev


def dev_summary(per_images: dict[str, pd.DataFrame], data=None, n_boot: int = 2000) -> pd.DataFrame:
    rows = []
    for name, df in per_images.items():
        row = {"method": name, "n": len(df)}
        if data is not None:
            P = [set(x.split(";")) - {""} for x in df.L1_pred.fillna("")]
            T = [set(x.split(";")) - {""} for x in df.L1_true.fillna("")]
            row["L1_macro_f1"] = macro_f1(P, T, data.box_types)
        for m in KEY_METRICS:
            if m in df:
                est, lo, hi = bootstrap_ci(df[m], n_boot=n_boot)
                row[m] = est
                row[f"{m} CI"] = f"[{lo:.2f}, {hi:.2f}]"
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


# ---------------------------------------------------------------- stage 3


def single_perm_preds(records: list[dict], pipe, perm: int = 0) -> dict[str, dict]:
    """สร้างผลทำนายเหมือนใช้แค่รอบ perm เดียว (ไม่เรียก VLM ใหม่)"""
    from .stage3_rerank import borda

    out = {}
    for r in records:
        p = next((x for x in r["stage3"].get("perms", []) if x["perm"] == perm), None)
        cands = r["stage2"]["candidates"]
        s3 = None
        if p and p["ok"]:
            order, pts = borda([p["picked"]], pipe.cfg["stage3"]["top_n"], cands)
            s3 = {"ok": True, "order": order, "points": pts}
        s2 = {"candidates": cands, "order": cands + [g for g in r["pred"]["L2"] if g not in set(cands)]}
        out[r["image_id"]] = pipe.assemble(r["image_id"], r["stage1"].get("scores") if r.get("stage1") else None, s2, s3)
    return out


def position_bias(records: list[dict], K: int) -> dict:
    """ตำแหน่ง (1..K) ที่ถูกเลือกเป็นอันดับ 1 และที่ถูกเลือกใน top_n รวมทุกรอบ + chi-square เทียบกับสม่ำเสมอ"""
    first, any_ = np.zeros(K, int), np.zeros(K, int)
    for r in records:
        for p in r.get("stage3", {}).get("perms", []):
            if p.get("ok") and p["positions"]:
                first[p["positions"][0] - 1] += 1
                for pos in p["positions"]:
                    any_[pos - 1] += 1
    out = {"first": first, "any": any_}
    for k, v in (("first", first), ("any", any_)):
        out[f"p_{k}"] = float(st.chisquare(v).pvalue) if v.sum() >= K else np.nan
    return out


def _jac(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a | b) else 1.0


def perm_agreement(records: list[dict], k: int = 5) -> pd.DataFrame:
    """Jaccard ของ top-k ระหว่างรอบสลับ (คู่ละรอบ) และสัดส่วนที่อันดับ 1 ตรงกัน"""
    rows = []
    for r in records:
        ps = [p for p in r.get("stage3", {}).get("perms", []) if p.get("ok")]
        for a, b in combinations(ps, 2):
            rows.append({"image_id": r["image_id"], "pair": f"{a['perm']}-{b['perm']}", f"jaccard@{k}": _jac(a["picked"][:k], b["picked"][:k]),
                         "same_top1": float(a["picked"][:1] == b["picked"][:1])})
    return pd.DataFrame(rows)


def repeat_stability(rec_sets: list[list[dict]], k: int = 5) -> pd.DataFrame:
    """เทียบผลสุดท้าย (L2) ระหว่างการรันซ้ำ: Jaccard top-k, อันดับ 1 ตรงกัน, Kendall tau บนกลุ่มที่ VLM เลือก"""
    by = [{r["image_id"]: r for r in rs} for rs in rec_sets]
    rows = []
    for img in sorted(set.intersection(*[set(b) for b in by])):
        for i, j in combinations(range(len(by)), 2):
            a, b = by[i][img]["pred"]["L2"], by[j][img]["pred"]["L2"]
            common = [g for g in a[:10] if g in b[:10]]
            tau = st.kendalltau([a.index(g) for g in common], [b.index(g) for g in common]).statistic if len(common) >= 3 else np.nan
            rows.append({"image_id": img, "pair": f"r{i}-r{j}", f"jaccard@{k}": _jac(a[:k], b[:k]),
                         "same_top1": float(a[0] == b[0]), "kendall_top10": tau})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- v2: เลือกค่าแบบไม่เรียก VLM


def ordering_sweep(index, data, images: list[str], type_scores: dict[str, dict], alphas, betas, exclude=None,
                   metrics=("ndcg@5", "hit@1", "hit@5", "mrr")) -> pd.DataFrame:
    """ผลต่อภาพของการเรียง L2 ด้วย z(sim) + alpha*ประเภท + beta*ความนิยม (คือ Z1 ของ v2) -> long table"""
    from .metrics import ranking_metrics
    from .stage2_candidates import popularity_counts, prior_vector, select_candidates

    prior = prior_vector(index.gids, popularity_counts(data.gt2, data.thr, exclude if exclude is not None else images))
    rows = []
    for a in alphas:
        for b in betas:
            for img in images:
                rel = data.gt2.get(img, {})
                if not rel:
                    continue
                r = select_candidates(index, img, 24, type_scores.get(img), mode="score", alpha=a, prior=prior, beta=b)
                m = ranking_metrics(r["order"], rel, data.thr)
                rows.append({"alpha": a, "beta": b, "image_id": img, **{k: m[k] for k in metrics}})
    return pd.DataFrame(rows)


def loo_choose(long: pd.DataFrame, keys: list[str], metric: str = "ndcg@5") -> dict:
    """เลือกค่าที่ดีที่สุดบน dev + ค่าประมาณแบบ leave-one-out (เลือกจาก 29 ภาพ วัดกับภาพที่เหลือ)"""
    wide = long.pivot_table(index="image_id", columns=keys, values=metric)
    means = wide.mean()
    best = means.idxmax()
    picks, loo = [], []
    for img in wide.index:
        b = wide.drop(img).mean().idxmax()
        picks.append(b)
        loo.append(wide.loc[img, b])
    return {"best": best if isinstance(best, tuple) else (best,), "in_sample": float(means.max()), "loo": float(np.nanmean(loo)),
            "loo_picks": pd.Series([str(p) for p in picks]).value_counts().to_dict(), "table": means.unstack() if len(keys) == 2 else means}


def refuse(records: list[dict], pipe, lam) -> dict[str, dict]:
    """สร้างผลทำนายใหม่จากผลที่เก็บไว้ ด้วย fusion_lambda = lam (ต้องเป็นผลจาก v2 ที่เก็บคะแนน stage 2 ไว้)"""
    out = {}
    for r in records:
        sc = r["stage2"].get("score")
        if not sc:
            raise ValueError("ผลนี้ไม่มีคะแนน stage 2 (รันด้วยโค้ด v1) — ใช้กับผลจาก 03_pipeline_v2 เท่านั้น")
        order = sorted(sc, key=lambda g: -sc[g])
        s2 = {"candidates": r["stage2"]["candidates"], "order": order, "score": sc}
        out[r["image_id"]] = pipe.assemble(r["image_id"], (r.get("stage1") or {}).get("scores"), s2, r.get("stage3") or None,
                                           fusion_lambda=lam)
    return out


def lambda_sweep(records: list[dict], pipe, data, lams=(0, 0.25, 0.5, 1, 2, 4, 8), metrics=("ndcg@5", "hit@1", "hit@5", "mrr")) -> pd.DataFrame:
    from .metrics import ranking_metrics

    rows = []
    for lam in lams:
        preds = refuse(records, pipe, lam)
        for img, p in preds.items():
            rel = data.gt2.get(img, {})
            if rel:
                m = ranking_metrics(p["L2"], rel, data.thr)
                rows.append({"lambda": lam, "image_id": img, **{k: m[k] for k in metrics}})
    return pd.DataFrame(rows)


def score_position_bias(records: list[dict], K: int) -> pd.Series:
    """โหมด score: คะแนนเฉลี่ยตามตำแหน่งใน grid (ถ้าไม่มี bias ควรใกล้กันทุกช่อง)"""
    acc = [[] for _ in range(K)]
    for r in records:
        for p in (r.get("stage3") or {}).get("perms", []):
            for i, v in enumerate(p.get("scores") or []):
                if v is not None and i < K:
                    acc[i].append(v)
    return pd.Series([np.mean(a) if a else np.nan for a in acc], index=range(1, K + 1))


# ---------------------------------------------------------------- log ของ vlm_client


def call_stats(run_id: str, runs: str | Path = "runs") -> pd.DataFrame:
    p = Path(runs) / f"{run_id}.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m, t = r.get("meta", {}), r.get("tokens") or {}
        rows.append({"stage": m.get("stage"), "image_id": m.get("image_id"), "repeat": m.get("repeat"), "perm": m.get("perm"),
                     "model_id": r.get("model_id"), "prompt_version": r.get("prompt_version"), "gpu": r.get("gpu"),
                     "elapsed_s": r.get("elapsed_s"), "prompt_tokens": t.get("prompt_tokens"),
                     "completion_tokens": t.get("completion_tokens"), "json_retries": r.get("json_retries", 0),
                     "error": r.get("error", ""), "timestamp": r.get("timestamp")})
    return pd.DataFrame(rows)


def call_summary(run_ids: list[str], runs: str | Path = "runs") -> pd.DataFrame:
    rows = []
    for rid in run_ids:
        df = call_stats(rid, runs)
        if df.empty:
            continue
        for stage, g in df.groupby(df.stage.astype(str)):          # stage 1, 3 หรือ "size" (E4 S4)
            rows.append({"experiment": rid, "stage": int(stage) if stage.isdigit() else stage, "calls": len(g), "gpu": g.gpu.mode().iat[0],
                         "sec/call": g.elapsed_s.mean(), "p90 sec": g.elapsed_s.quantile(0.9),
                         "prompt tok": g.prompt_tokens.mean(), "output tok": g.completion_tokens.mean(),
                         "JSON retry %": 100 * (g.json_retries > 0).mean(), "JSON fail %": 100 * (g.error == "json_invalid").mean()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- freeze


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(stage1_prompt: str, stage3_prompt: str, settings: dict, models: list[str], config_path: str = "config.yaml",
           prompt_dir: str = "prompts", configs_dir: str = "configs") -> list[str]:
    """คัดลอก prompt ที่เลือกเป็น stage1_v1 / stage3_v1, เขียน FROZEN.json, ใส่ค่าที่เลือกลง config.yaml
    และสร้าง configs/E1/z1|z2|z3_<model>.yaml — คืนรายการไฟล์ที่เขียน"""
    P = Path(prompt_dir)
    written = []
    for src, dst in ((stage1_prompt, "stage1_v1"), (stage3_prompt, "stage3_v1")):
        if src != dst:
            if (P / f"{dst}.txt").exists() and _sha(P / f"{dst}.txt") != _sha(P / f"{src}.txt"):
                raise SystemExit(f"{dst}.txt มีอยู่แล้วและต่างจาก {src}.txt — ห้ามเขียนทับ prompt ที่ freeze แล้ว")
            shutil.copyfile(P / f"{src}.txt", P / f"{dst}.txt")
            written.append(str(P / f"{dst}.txt"))
    fz = {"stage1_v1": _sha(P / "stage1_v1.txt"), "stage3_v1": _sha(P / "stage3_v1.txt"), "box_types": _sha(P / "box_types.json"),
          "_from": {"stage1_v1": stage1_prompt, "stage3_v1": stage3_prompt}, "_frozen_at": datetime.now().isoformat(timespec="seconds")}
    (P / "FROZEN.json").write_text(json.dumps(fz, indent=2), encoding="utf-8")
    written.append(str(P / "FROZEN.json"))

    s = settings
    raw = Path(config_path).read_bytes().decode("utf-8")
    crlf = "\r\n" in raw                         # คงรูปแบบขึ้นบรรทัดเดิม (ไฟล์จาก Windows เป็น CRLF)
    text = raw.replace("\r\n", "\n")
    for key, val in (("tau", s["tau"]), ("K", s["stage2"]["K"]), ("top_n", s["stage3"]["top_n"]),
                     ("permutations", s["stage3"]["permutations"])):
        text, n = re.subn(rf"(?m)^(  {key}:\s*)[^\s#]+", rf"\g<1>{val}", text)
        if n != 1:
            raise SystemExit(f"หา '{key}:' ใน pipeline ของ config.yaml ไม่เจอ")
    block = ("  # >>> frozen (03_pipeline_dev) — อย่าแก้ด้วยมือ\n"
             f"  stage1: {{enabled: true, prompt: stage1_v1}}\n"
             f"  stage2: {{sim: {s['stage2']['sim']}, mode: {s['stage2']['mode']}, alpha: {s['stage2'].get('alpha', 4.0)}, "
             f"floor: {s['stage2'].get('floor', 2)}, beta: {s['stage2'].get('beta', 0.0)}}}\n"
             f"  stage3: {{enabled: true, prompt: stage3_v1, mode: {s['stage3'].get('mode', 'rank')}, "
             f"fusion_lambda: {'null' if s['stage3'].get('fusion_lambda') is None else s['stage3']['fusion_lambda']}, "
             f"cell: {s['stage3'].get('cell', 224)}}}\n"
             "  # <<< frozen\n")
    text = re.sub(r"(?s)  # >>> frozen.*?  # <<< frozen\n", "", text)
    text = re.sub(r"(?m)^(  repeats:.*\n)", lambda m: m.group(1) + block, text, count=1)
    text = re.sub(r"(?m)^prompt_version:.*$", "prompt_version: v1", text)
    Path(config_path).write_bytes((text.replace("\n", "\r\n") if crlf else text).encode("utf-8"))
    written.append(config_path)

    E1 = Path(configs_dir) / "E1"
    E1.mkdir(parents=True, exist_ok=True)
    variants = {"z1": {"stage1": True, "stage3": {"enabled": False}},
                "z2": {"stage1": True, "stage3": {"enabled": True}},
                "z3": {"stage1": False, "stage3": {"enabled": True}}}
    for m in models:
        for z, v in variants.items():
            p = E1 / f"{z}_{m}.yaml"
            p.write_text(f"# สร้างโดย src.dev_tools.freeze — ค่าอื่นมาจาก pipeline ใน config.yaml (frozen)\n"
                         f"name: E1_{z.upper()}_{m}\nmodel: {m}\nstage1: {str(v['stage1']).lower()}\n"
                         f"stage3: {{enabled: {str(v['stage3']['enabled']).lower()}}}\n", encoding="utf-8")
            written.append(str(p))
    return written
