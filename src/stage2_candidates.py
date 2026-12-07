"""Stage 2 — คัดกลุ่มกล่อง (ประเภท, ขนาด) เหลือ K กลุ่มด้วย SigLIP + คะแนนประเภทจาก stage 1

ความคล้าย (sim) ระหว่างภาพขนมกับกลุ่ม ใช้ embedding ที่สกัดไว้ในเฟส 2 (CPU พอ ไม่ต้องใช้ GPU):
    rep  = cosine กับภาพตัวแทนกลุ่ม (ภาพเดียวกับที่ VLM เห็นใน grid ของ stage 3)
    mean = cosine กับค่าเฉลี่ย embedding ทุกภาพในกลุ่ม
    max  = cosine สูงสุดกับภาพใดก็ได้ในกลุ่ม
sim ถูก z-score ต่อภาพขนมก่อนรวมกับคะแนนประเภท

วิธีใช้คะแนนประเภท (mode):
    none   ไม่ใช้ประเภท เรียงตาม sim อย่างเดียว (Z3 / ไม่มี stage 1)
    hard   เก็บเฉพาะกลุ่มของประเภทที่คะแนน >= tau (ไม่มีเลยใช้อันดับ 1) แล้วเติมด้วยประเภทอื่นถ้าไม่ครบ K
    soft   คะแนน = z(sim) + alpha * คะแนนประเภทของกลุ่ม
    quota  แบ่งช่อง K ให้แต่ละประเภทตามสัดส่วนคะแนน โดยทุกประเภทได้อย่างน้อย floor ช่อง (ทนต่อ stage 1 ที่ผิด)
    score  (v2) คะแนน = z(sim) + alpha * คะแนนประเภท + beta * z(ความนิยม) แล้วเอา K อันดับแรก

ความนิยม (prior, v2): log(1 + จำนวนภาพที่กลุ่มนั้นเป็น positive) แล้ว z-score — นับจากภาพที่มี label
ยกเว้นภาพที่กำลังประเมิน (dev -> นับจาก 5 fold, fold k -> นับจาก dev + fold อื่น) เหมือนที่ B0 ใช้ train fold
beta > 0 ใช้ได้กับทุก mode (บวกเข้ากับ z ของความคล้ายก่อนเลือก) · beta = 0 ได้ผลเหมือน v1 ทุกประการ
size_ok (E4): ฟังก์ชัน group_id -> bool — กลุ่มที่ใส่ไม่ลงถูกเรียงไว้ท้ายทั้งใน order และ score (ไม่ลบทิ้ง)

ใช้:  python -m src.stage2_candidates --split dev --K 24 --report-recall
          [--types siglip|none|run:<ชื่อการทดลอง dev>] [--mode quota] [--sim rep]
      รายงาน candidate recall บน dev: Hit@K (มี positive อย่างน้อย 1 กลุ่มใน K), R@K, nDCG@5 สูงสุดที่ทำได้ (oracle)
"""
from __future__ import annotations

import argparse
import math
from typing import Callable

import numpy as np
import pandas as pd

SIM_MODES = ("rep", "mean", "max")
FILTER_MODES = ("none", "hard", "soft", "quota", "score")


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


class CandidateIndex:
    """โหลด embedding ครั้งเดียว (อ่าน npz ทั้งก้อนเข้าหน่วยความจำ — อ่านทีละ key จาก npz จะคลาย zip ใหม่ทุกครั้ง)"""

    def __init__(self, data, sim: str = "rep", dessert_variant: str | None = None, box_variant: str | None = None):
        """dessert_variant / box_variant (E3): ใช้ embedding ของภาพที่ตัดพื้นหลัง เช่น "seg-sam3" (None = ภาพดิบ)"""
        from .baselines.siglip import load_embeddings

        if sim not in SIM_MODES:
            raise ValueError(f"sim ต้องเป็น {SIM_MODES}")
        self.data, self.sim = data, sim
        self.variant = (dessert_variant, box_variant)
        des, pkg, txt, meta = load_embeddings(data, dessert_variant, box_variant)
        self.meta = meta
        self.txt = {k: txt[k] for k in txt.files}
        self.E = dict(zip(des["image_id"], des["emb"]))
        emb, paths = pkg["emb"], pkg["path"]
        skus, gids_of_img = pkg["sku"].astype(str), pkg["group_id"]
        p2e = dict(zip(paths, emb))
        self.gids = list(data.groups.group_id)
        self.gtype = np.array(data.groups.box_type)
        self.rep_image = dict(zip(data.groups.group_id, data.groups.rep_image))
        self.G_rep = _norm(np.stack([p2e[p] for p in data.groups.rep_image]))
        idx = {g: np.where(gids_of_img == g)[0] for g in self.gids}
        self.G_mean = _norm(np.stack([emb[idx[g]].mean(axis=0) for g in self.gids]))
        self._img_emb, self._img_group = emb, np.array([self.gids.index(g) if g in idx else -1 for g in gids_of_img])
        self.sku_list = list(data.skus.sku.astype(str))
        sidx = {s: np.where(skus == s)[0] for s in self.sku_list}
        self.S_mean = _norm(np.stack([emb[sidx[s]].mean(axis=0) for s in self.sku_list]))
        self.sku_group = dict(zip(data.skus.sku.astype(str), data.skus.group_id))
        self.group_skus: dict[str, list[str]] = {}
        for s in self.sku_list:
            self.group_skus.setdefault(self.sku_group[s], []).append(s)

    def group_sims(self, image_id: str) -> np.ndarray:
        e = self.E[image_id]
        if self.sim == "rep":
            return self.G_rep @ e
        if self.sim == "mean":
            return self.G_mean @ e
        s = self._img_emb @ e
        out = np.full(len(self.gids), -1.0)
        np.maximum.at(out, self._img_group[self._img_group >= 0], s[self._img_group >= 0])
        return out

    def sku_sims(self, image_id: str) -> dict[str, float]:
        return dict(zip(self.sku_list, (self.S_mean @ self.E[image_id]).tolist()))

    def siglip_type_scores(self, image_id: str, prompt_set: str = "name") -> dict[str, float]:
        """คะแนนประเภทจาก SigLIP (softmax ข้อความ 4 ประเภท) — ใช้เป็นตัวเทียบ/สำรอง ไม่ใช่ส่วนของไปป์ไลน์ VLM"""
        from .baselines.siglip import type_probs

        p = type_probs(self.E[image_id][None], self.txt, prompt_set, self.data.box_types, self.meta["logit_scale"])[0]
        return dict(zip(self.data.box_types, p.tolist()))


def popularity_counts(gt: dict[str, dict[str, float]], thr: float, exclude) -> dict[str, int]:
    """จำนวนภาพที่แต่ละ id เป็น positive (r >= thr) โดยไม่นับภาพใน exclude"""
    ex, out = set(exclude), {}
    for img, rel in gt.items():
        if img in ex:
            continue
        for k, r in rel.items():
            if r >= thr:
                out[k] = out.get(k, 0) + 1
    return out


def prior_vector(ids: list[str], counts: dict[str, int]) -> np.ndarray:
    """z-score ของ log(1 + จำนวน) เรียงตาม ids"""
    v = np.log1p(np.array([counts.get(i, 0) for i in ids], dtype=float))
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def _zscore(s: np.ndarray) -> np.ndarray:
    sd = s.std()
    return (s - s.mean()) / (sd if sd > 0 else 1.0)


def _quota(weights: np.ndarray, K: int, floor: int, avail: np.ndarray) -> np.ndarray:
    """แบ่ง K ช่องตามน้ำหนัก (largest remainder) ทุกประเภทได้อย่างน้อย floor และไม่เกินจำนวนกลุ่มที่มี"""
    T = len(weights)
    base = np.minimum(np.full(T, floor), avail)
    rest = K - base.sum()
    w = np.clip(weights, 0, None) + 1e-9
    q = base.copy()
    while rest > 0:
        room = avail - q
        if room.sum() == 0:
            break
        share = np.where(room > 0, w, 0)
        share = share / share.sum() * rest
        add = np.minimum(np.floor(share).astype(int), room)
        if add.sum() == 0:                         # เหลือเศษ: ให้ประเภทที่เศษมากที่สุด (ที่ยังมีที่ว่าง) ทีละช่อง
            frac = np.where(room > 0, share - np.floor(share), -1)
            add = np.zeros(T, dtype=int)
            add[int(np.argmax(frac))] = 1
        q += add
        rest -= int(add.sum())
    return q


def select_candidates(index: CandidateIndex, image_id: str, K: int, type_scores: dict[str, float] | None = None,
                      mode: str = "quota", tau: float = 0.5, alpha: float = 4.0, floor: int = 2,
                      size_ok: Callable[[str], bool] | None = None, prior: np.ndarray | None = None,
                      beta: float = 0.0) -> dict:
    """คืน {"candidates": [group_id x K], "order": [group_id ทั้งหมด], "score": {group_id: คะแนนที่ใช้เรียง (ทุกกลุ่ม)},
    "z": {group_id: z-sim ของ candidate}, "mode": ...}"""
    if mode not in FILTER_MODES:
        raise ValueError(f"mode ต้องเป็น {FILTER_MODES}")
    gids, gtype = index.gids, index.gtype
    z_sim = _zscore(index.group_sims(image_id))
    z = z_sim + (beta * prior if prior is not None and beta else 0.0)
    if type_scores is None:
        mode = "none"
    ok = np.ones(len(gids), dtype=bool) if size_ok is None else np.array([bool(size_ok(g)) for g in gids])
    types = index.data.box_types
    ts = np.array([type_scores[t] for t in gtype]) if type_scores is not None else np.zeros(len(gids))

    if mode in ("none", "soft", "score"):
        score = z + (alpha * ts if mode in ("soft", "score") else 0)
        order = sorted(range(len(gids)), key=lambda j: (not ok[j], -score[j], gids[j]))
        cands = order[:K]
    elif mode == "hard":
        allowed = {t for t in types if type_scores[t] >= tau} or {max(types, key=lambda t: type_scores[t])}
        inside = np.isin(gtype, list(allowed))
        score = z + 100.0 * inside
        order = sorted(range(len(gids)), key=lambda j: (not ok[j], not inside[j], -z[j], gids[j]))
        cands = order[:K]
    else:  # quota
        avail = np.array([int(((gtype == t) & ok).sum()) for t in types])
        q = _quota(np.array([type_scores[t] for t in types]), min(K, int(avail.sum())), floor, avail)
        cands = []
        for t, k in zip(types, q):
            idx = [j for j in np.argsort(-z) if gtype[j] == t and ok[j]][:k]
            cands += list(idx)
        cands = sorted(cands, key=lambda j: -z[j])
        cset = set(cands)
        rest = sorted((j for j in range(len(gids)) if j not in cset), key=lambda j: (not ok[j], -(z[j] + ts[j]), gids[j]))
        order = cands + rest
        score = z + ts + 100.0 * np.isin(np.arange(len(gids)), cands)
    if not ok.all():                # E4: กลุ่มที่ใส่ขนมไม่ลงอยู่ท้ายเสมอ — ทั้งใน order และใน score (L2 แบบ fusion เรียงด้วย score)
        score = score - 1000.0 * (~ok)
    return {"candidates": [gids[j] for j in cands], "order": [gids[j] for j in order],
            "score": {gids[j]: round(float(score[j]), 4) for j in range(len(gids))},
            "z": {gids[j]: round(float(z_sim[j]), 4) for j in cands}, "mode": mode}


# ---------------------------------------------------------------- recall report


def _dcg(g):
    return float(sum(v / math.log2(i + 2) for i, v in enumerate(g)))


def candidate_recall(cands: list[str], rel: dict[str, float], thr: float) -> dict:
    """Hit = มี positive ใน candidate อย่างน้อย 1 · R = สัดส่วน positive ที่อยู่ใน candidate
    oracle_ndcg5 = nDCG@5 สูงสุดถ้า stage 3 เรียง candidate ได้สมบูรณ์ (เพดานของไปป์ไลน์)"""
    pos = {g for g, r in rel.items() if r >= thr}
    ideal = _dcg(sorted(rel.values(), reverse=True)[:5])
    return {
        "hit": float(any(c in pos for c in cands)) if pos else math.nan,
        "recall": sum(c in pos for c in cands) / len(pos) if pos else math.nan,
        "n_pos_in": sum(c in pos for c in cands),
        "oracle_ndcg5": _dcg(sorted((rel.get(c, 0.0) for c in cands), reverse=True)[:5]) / ideal if ideal > 0 else math.nan,
    }


def recall_table(index: CandidateIndex, images: list[str], type_scores: dict[str, dict] | None, Ks=(16, 24, 32, 48),
                 **kw) -> pd.DataFrame:
    """ค่าเฉลี่ยบนชุดภาพ ต่อ K — type_scores = {image_id: {ประเภท: คะแนน}} หรือ None (mode none)"""
    d = index.data
    rows = []
    for K in Ks:
        per = []
        for img in images:
            ts = type_scores.get(img) if type_scores is not None else None
            c = select_candidates(index, img, K, ts, **kw)["candidates"]
            per.append(candidate_recall(c, d.gt2.get(img, {}), d.thr))
        df = pd.DataFrame(per)
        rows.append({"K": K, "Hit@K": df.hit.mean(), "R@K": df.recall.mean(), "oracle nDCG@5": df.oracle_ndcg5.mean(),
                     "n_images": len(images)})
    return pd.DataFrame(rows)


def main(argv=None):
    from .evaluation import load_eval_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", default="dev", choices=["dev"], help="เฟส 3 ใช้ dev เท่านั้น")
    ap.add_argument("--K", type=int, nargs="+", default=[24])
    ap.add_argument("--report-recall", action="store_true")
    ap.add_argument("--types", default="siglip", help="siglip | none | run:<ชื่อการทดลอง dev ที่มี stage 1>")
    ap.add_argument("--mode", default="quota", choices=FILTER_MODES)
    ap.add_argument("--sim", default="rep", choices=SIM_MODES)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--floor", type=int, default=2)
    ap.add_argument("--beta", type=float, default=0.0, help="น้ำหนักความนิยม (v2) · นับจากภาพที่ไม่ใช่ dev")
    args = ap.parse_args(argv)
    data = load_eval_data(args.config)
    tau = args.tau if args.tau is not None else float(data.cfg.get("pipeline", {}).get("tau", 0.5))
    index = CandidateIndex(data, args.sim)
    imgs = data.dev_images
    if args.types == "none":
        ts = None
    elif args.types == "siglip":
        ts = {i: index.siglip_type_scores(i) for i in imgs}
    elif args.types.startswith("run:"):
        from run_experiment import load_records
        recs = load_records(args.types[4:], "dev")
        ts = {r["image_id"]: r["stage1"]["scores"] for r in recs if r.get("stage1", {}).get("scores")}
        missing = [i for i in imgs if i not in ts]
        if missing:
            print(f"ไม่มีคะแนน stage 1 ของ {len(missing)} ภาพ -> ใช้ mode none กับภาพเหล่านั้น")
    else:
        raise SystemExit("--types ต้องเป็น siglip | none | run:<ชื่อ>")
    prior = prior_vector(index.gids, popularity_counts(data.gt2, data.thr, imgs)) if args.beta else None
    tab = recall_table(index, imgs, ts, tuple(args.K), mode=args.mode, tau=tau, alpha=args.alpha, floor=args.floor,
                       prior=prior, beta=args.beta)
    print(f"dev {len(imgs)} ภาพ · sim={args.sim} · types={args.types} · mode={args.mode} · tau={tau} · beta={args.beta}")
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
