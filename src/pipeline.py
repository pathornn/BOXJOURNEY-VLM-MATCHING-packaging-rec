"""ไปป์ไลน์เต็ม: stage 1 (ประเภท) -> stage 2 (คัด K กลุ่ม) -> stage 3 (VLM rerank + Borda) -> แตกเป็น SKU

ค่าตั้งของแต่ละการทดลอง (configs/**.yaml) เขียนเฉพาะค่าที่ต่างจาก DEFAULTS / config.yaml:

    name: dev_full_v0a
    model: qwen3vl-4b
    stage1: {enabled: true, prompt: stage1_v0a}
    stage2: {sim: rep, mode: quota, K: 24, alpha: 4.0, floor: 2}
    stage3: {enabled: true, prompt: stage3_v0a, top_n: 10, permutations: 3, cell: 224}
    tau: 0.5

E1: Z1 = stage1 + stage2 (stage3.enabled: false) · Z2 = เต็ม · Z3 = stage1.enabled: false (candidate จาก SigLIP อย่างเดียว)
E2: Z1 + few_shot: {k, selection: retrieval|random} (prompt ต้องมี {example_block}) · B_knn = stage1: {source: knn}
    ดู src/fewshot.py — ตัวอย่างมาจากภาพที่ไม่ได้กำลังประเมินเท่านั้น (ต้อง set_exclude ก่อน)

v2 (03_pipeline_v2):
    stage2: {mode: score, alpha: 4, beta: 2}   คะแนน = z(sim) + alpha*คะแนนประเภท + beta*z(ความนิยม)
    stage3: {mode: rank|score, fusion_lambda: 0.3}
        fusion_lambda = null -> แบบ v1 (กลุ่มที่ VLM เลือกขึ้นก่อนเสมอ)
        fusion_lambda = x    -> L2 เรียงด้วย คะแนน stage 2 + x * vote ของ VLM (0–1) · x = 0 คือไม่ใช้ผล VLM เลย
    ความนิยมนับจากภาพที่ไม่ได้กำลังประเมิน: ต้องเรียก pipe.set_exclude(ภาพที่ประเมิน) ก่อน (run_experiment ทำให้)

ผลทำนายต่อภาพ (รูปแบบเดียวกับ src/evaluation.py):
    L1_rank / L1_pred  จาก stage 1 (ถ้าปิด stage 1: เรียงประเภทตามคะแนน Borda รวม, L1_pred = ประเภทของ 3 อันดับแรก)
    L2  = กลุ่มที่ VLM เลือก (Borda) -> candidate ที่เหลือ (ลำดับ stage 2) -> กลุ่มอื่นทั้งหมด (ลำดับ stage 2)
    L3  = ไล่ตาม L2 แล้วแตกแต่ละกลุ่มเป็น SKU ที่มีภาพ เรียงด้วย SigLIP (ค่าเฉลี่ยภาพ SKU)
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .fewshot import SELECTIONS, example_block, fs_settings, get_pool, uses_examples
from .prompts import load_prompt
from .stage1_type import first_example_index, l1_from_scores, make_exemplar_sheet, run_stage1, uses_exemplars
from .stage2_candidates import CandidateIndex, popularity_counts, prior_vector, select_candidates
from .stage3_rerank import run_stage3

DEFAULTS = {
    "name": "unnamed",
    "model": "qwen3vl-4b",
    "stage1": {"enabled": True, "prompt": "stage1_v0a"},
    "stage2": {"sim": "rep", "mode": "quota", "K": None, "alpha": 4.0, "floor": 2, "beta": 0.0},
    "stage3": {"enabled": True, "prompt": "stage3_v0a", "mode": "rank", "top_n": None, "permutations": None, "cell": 224,
               "fusion_lambda": None},
    "tau": None,
    "repeats": 1,
    "few_shot": None,                                  # E2 (เฟส 5)
    "segmentation": {"dessert": False, "box": False},  # E3 (เฟส 6)
    "size": "none",                                    # E4 (เฟส 7)
}


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in (upd or {}).items():
        if isinstance(v, bool) and isinstance(base.get(k), dict):      # stage1: true/false แบบย่อ
            base[k] = {**base[k], "enabled": v}
        elif isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = _deep_update(dict(base[k]), v)
        else:
            base[k] = v
    return base


def set_dotted(cfg: dict, key: str, value) -> None:
    """--set stage2.K=32 -> cfg["stage2"]["K"] = 32 (แปลงชนิดด้วย yaml)"""
    *path, last = key.split(".")
    d = cfg
    for p in path:
        d = d.setdefault(p, {})
    d[last] = yaml.safe_load(value) if isinstance(value, str) else value


def resolve_config(exp: dict | str | Path, base_cfg: dict, overrides: dict | None = None) -> dict:
    """รวม DEFAULTS <- pipeline ใน config.yaml <- ไฟล์การทดลอง <- overrides"""
    if isinstance(exp, (str, Path)):
        exp = yaml.safe_load(Path(exp).read_text(encoding="utf-8")) or {}
    cfg = copy.deepcopy(DEFAULTS)
    pl = base_cfg.get("pipeline", {})
    cfg["tau"] = pl.get("tau", 0.5)
    cfg["stage2"]["K"] = pl.get("K", 24)
    cfg["stage3"]["top_n"] = pl.get("top_n", 10)
    cfg["stage3"]["permutations"] = pl.get("permutations", 3)
    for k in ("stage1", "stage2", "stage3"):              # ค่าตั้ง stage ที่ freeze แล้วใน config.yaml (ถ้ามี)
        if isinstance(pl.get(k), dict):
            cfg[k] = _deep_update(cfg[k], pl[k])
    cfg = _deep_update(cfg, exp)
    for k, v in (overrides or {}).items():
        set_dotted(cfg, k, v)
    _check_few_shot(cfg)
    if any((cfg.get("segmentation") or {}).values()):
        raise NotImplementedError("segmentation (E3) ยังไม่ได้ทำในเฟส 3 — จะเพิ่มใน 06_E3_segmentation")
    if cfg.get("size", "none") not in ("none", None):
        raise NotImplementedError("ข้อมูลขนาด (E4) ยังไม่ได้ทำในเฟส 3 — จะเพิ่มใน 07_E4_size")
    if not cfg["stage1"]["enabled"] and cfg["stage2"]["mode"] != "none":
        cfg["stage2"]["mode"] = "none"
    return cfg


def _check_few_shot(cfg: dict) -> None:
    """E2: เติมค่าเริ่มต้นของ few_shot และตรวจว่าใช้คู่กับ prompt / stage 1 ได้ (ไม่แตะ config ที่ไม่มี few_shot)"""
    fs = fs_settings(cfg)
    knn = cfg["stage1"].get("source", "vlm") == "knn"
    if knn and not fs:
        raise ValueError("stage1.source: knn ต้องมี few_shot: {k: ...}")
    if not fs:
        return
    cfg["few_shot"] = fs
    if not cfg["stage1"]["enabled"]:
        raise ValueError("few_shot ใช้กับ stage 1 — ต้องเปิด stage1")
    if int(fs["k"]) < 1 or fs["selection"] not in SELECTIONS:
        raise ValueError(f"few_shot ผิด: {fs} (k >= 1, selection ใน {SELECTIONS})")
    if knn and fs["selection"] != "retrieval":
        raise ValueError("B_knn ใช้ selection: retrieval เท่านั้น")
    if not knn and not uses_examples(load_prompt(cfg["stage1"]["prompt"])):
        raise ValueError(f"few_shot ต้องใช้ prompt ที่มีช่อง {{example_block}} — {cfg['stage1']['prompt']} ไม่มี")


def config_hash(cfg: dict) -> str:
    """hash ของค่าตั้งที่มีผลต่อผลลัพธ์ (ไม่รวม name/repeats) — ใช้ตอน --resume กันใช้ผลเก่าที่ค่าตั้งต่างกัน"""
    c = {k: v for k, v in cfg.items() if k not in ("name", "repeats")}
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:12]


def prompts_used(cfg: dict) -> list[str]:
    out = []
    if cfg["stage1"]["enabled"] and cfg["stage1"].get("source", "vlm") != "knn":
        out.append(cfg["stage1"]["prompt"])
    if cfg["stage3"]["enabled"]:
        out.append(cfg["stage3"]["prompt"])
    return out


class Pipeline:
    def __init__(self, cfg: dict, data, index: CandidateIndex | None = None, config_path: str = "config.yaml"):
        self.cfg, self.data, self.config_path = cfg, data, config_path
        self.seed = int(data.cfg.get("seed", 42))
        self.index = index if index is not None and index.sim == cfg["stage2"]["sim"] else CandidateIndex(data, cfg["stage2"]["sim"])
        runs = Path(data.cfg.get("paths", {}).get("runs", "runs"))
        self.grid_dir = runs / "grids"
        self.exemplar = None
        self.fs = fs_settings(cfg)
        self.knn = cfg["stage1"]["enabled"] and cfg["stage1"].get("source", "vlm") == "knn"
        self.pool = get_pool(data, self.fs) if self.fs else None
        if cfg["stage1"]["enabled"] and not self.knn and uses_exemplars(cfg["stage1"]["prompt"]):
            self.exemplar = str(make_exemplar_sheet(data, data.paths["processed"] / "pipeline" / "stage1_exemplars.jpg"))
        self.run_id = cfg["name"]
        self.cfg_hash = config_hash(cfg)
        self.prior = self.sku_prior = None
        self.excluded: set[str] | None = None

    def set_exclude(self, images) -> None:
        """ตั้งภาพที่กำลังประเมิน — ความนิยมจะนับจากภาพอื่นเท่านั้น (กันรั่ว)"""
        d = self.data
        self.excluded = set(images)
        self.prior = prior_vector(self.index.gids, popularity_counts(d.gt2, d.thr, self.excluded))
        self.sku_prior = dict(zip(self.index.sku_list, prior_vector(self.index.sku_list, popularity_counts(d.gt3, d.thr, self.excluded))))

    def _beta(self) -> float:
        b = float(self.cfg["stage2"].get("beta") or 0.0)
        if b and self.prior is None:
            raise RuntimeError("stage2.beta > 0 ต้องเรียก set_exclude(ภาพที่ประเมิน) ก่อน")
        return b

    def image_path(self, image_id: str) -> str:
        return str(self.data.paths["bakery_dir"] / image_id)

    def run_image(self, image_id: str, repeat: int = 0, cache_only: bool = False) -> dict:
        c, d = self.cfg, self.data
        t0 = time.time()
        tag = None if repeat == 0 else f"rep{repeat}"
        meta = {"image_id": image_id, "experiment": c["name"], "repeat": repeat}
        rec = {"image_id": image_id, "repeat": repeat, "cfg_hash": self.cfg_hash, "errors": []}

        # ---- stage 1
        s1 = None
        if self.knn:                             # B_knn: ป้ายของภาพข้างเคียงแทนคะแนน VLM (ไม่เรียก VLM)
            sc, nb = self.pool.knn_scores(image_id, int(self.fs["k"]), self.excluded)
            s1 = {"ok": True, "error": "", "scores": sc, "dessert": "", "reason": "knn", "examples": nb}
            rec["few_shot"] = nb
        elif c["stage1"]["enabled"]:
            ex = ex_paths = block = None
            if self.fs:
                ex = self.pool.select(image_id, int(self.fs["k"]), self.fs["selection"], self.excluded, self.seed)
                ex_paths = [self.pool.thumb(x) for x in ex]
                block = example_block(self.pool, ex, first_example_index(c["stage1"]["prompt"]))
                rec["few_shot"] = ex
            s1 = run_stage1(self.image_path(image_id), c["stage1"]["prompt"], c["model"], d.box_types, self.run_id,
                            exemplar_path=self.exemplar, meta=meta, cache_tag=tag, cache_only=cache_only,
                            config_path=self.config_path, examples=ex_paths, example_block=block)
            if not s1["ok"]:
                rec["errors"].append(f"stage1: {s1['error']}")
        rec["stage1"] = s1 or {}
        scores = s1["scores"] if s1 and s1["scores"] else None

        # ---- stage 2
        s2c = c["stage2"]
        if self.excluded is not None and image_id not in self.excluded:
            raise RuntimeError(f"{image_id} ไม่อยู่ในชุดที่ตั้งไว้ด้วย set_exclude — ความนิยมอาจรั่ว")
        s2 = select_candidates(self.index, image_id, int(s2c["K"]), scores, mode=s2c["mode"], tau=float(c["tau"]),
                               alpha=float(s2c.get("alpha", 4.0)), floor=int(s2c.get("floor", 2)),
                               prior=self.prior, beta=self._beta())
        rec["stage2"] = {"candidates": s2["candidates"], "mode": s2["mode"], "score": s2["score"]}

        # ---- stage 3
        s3 = None
        if c["stage3"]["enabled"]:
            hint = ", ".join(l1_from_scores(scores, d.box_types, float(c["tau"]))[1]) if scores else ""
            s3 = run_stage3(self.image_path(image_id), image_id, s2["candidates"], self.index.rep_image, c["stage3"]["prompt"],
                            c["model"], int(c["stage3"]["top_n"]), int(c["stage3"]["permutations"]), self.seed, self.run_id,
                            self.grid_dir, cell=int(c["stage3"].get("cell", 224)), dessert=(s1 or {}).get("dessert", ""),
                            type_hint=hint, tiebreak=s2["candidates"], cache_tag=tag, cache_only=cache_only, meta=meta,
                            config_path=self.config_path, mode=c["stage3"].get("mode", "rank"))
            for p in s3["perms"]:
                if not p["ok"]:
                    rec["errors"].append(f"stage3 perm {p['perm']}: {p['error']}")
        rec["stage3"] = s3 or {}

        rec["pred"] = self.assemble(image_id, scores, s2, s3)
        rec["ok"] = (not c["stage1"]["enabled"] or bool(s1 and s1["ok"])) and (not c["stage3"]["enabled"] or bool(s3 and s3["ok"]))
        rec["elapsed_s"] = round(time.time() - t0, 2)
        return rec

    def assemble(self, image_id: str, scores: dict | None, s2: dict, s3: dict | None, fusion_lambda="cfg") -> dict:
        d, c = self.data, self.cfg
        lam = c.get("stage3", {}).get("fusion_lambda") if fusion_lambda == "cfg" else fusion_lambda
        ok3 = bool(s3 and s3.get("ok"))
        if lam is not None and s2.get("score"):
            vote = (s3 or {}).get("vote") or {}
            fused = {g: s2["score"][g] + (float(lam) * vote.get(g, 0.0) if ok3 else 0.0) for g in self.index.gids}
            L2 = sorted(self.index.gids, key=lambda g: (-fused[g], g))
        else:
            top = list(s3["order"]) if ok3 else []
            seen = set(top)
            L2 = top + [g for g in s2["candidates"] if g not in seen]
            seen = set(L2)
            L2 += [g for g in s2["order"] if g not in seen]
        assert len(L2) == len(self.index.gids) and len(set(L2)) == len(L2)

        sku_sim = self.index.sku_sims(image_id)
        b = float(c.get("stage2", {}).get("beta") or 0.0)
        if b and getattr(self, "sku_prior", None) is not None:
            v = np.array(list(sku_sim.values()))
            mu, sd = v.mean(), (v.std() or 1.0)
            key = {s: (sku_sim[s] - mu) / sd + b * self.sku_prior[s] for s in sku_sim}
        else:
            key = sku_sim
        L3 = [s for g in L2 for s in sorted(self.index.group_skus.get(g, []), key=lambda s: -key[s])]
        seen3 = set(L3)
        L3 += sorted((s for s in self.index.sku_list if s not in seen3), key=lambda s: -key[s])

        if scores is not None:
            r1, p1 = l1_from_scores(scores, d.box_types, float(c["tau"]))
        else:                                   # ไม่มี stage 1 (Z3) หรือ stage 1 ล้ม: ใช้ประเภทของกลุ่มที่อันดับสูง
            gtype = dict(zip(self.index.gids, self.index.gtype))
            pts = (s3 or {}).get("vote") or (s3 or {}).get("points") or {}
            mass = {t: sum(v for g, v in pts.items() if gtype[g] == t) for t in d.box_types}
            first = {t: next((i for i, g in enumerate(L2) if gtype[g] == t), len(L2)) for t in d.box_types}
            r1 = sorted(d.box_types, key=lambda t: (-mass[t], first[t]))
            p1 = sorted({gtype[g] for g in L2[:3]}, key=r1.index)
        return {"L1_rank": r1, "L1_pred": p1, "L2": L2, "L3": L3}


def check_images(images: list[str], split: str, data, fold: int | None = None) -> None:
    """กันใช้ภาพผิดชุด: dev ต้องเป็นภาพ dev ทั้งหมด, fold k ต้องเป็นภาพของ fold k ทั้งหมด"""
    allowed = set(data.dev_images) if split == "dev" else set(data.fold_images(int(fold)))
    bad = [i for i in images if i not in allowed]
    if bad:
        raise ValueError(f"ภาพ {len(bad)} ภาพไม่อยู่ใน {split}{'' if fold is None else ' ' + str(fold)}: {bad[:5]}")
