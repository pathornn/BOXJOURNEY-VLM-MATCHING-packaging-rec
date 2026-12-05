"""E2 Few-shot — เลือกภาพตัวอย่าง (ขนม + ประเภทกล่องที่ผู้เชี่ยวชาญเลือก) ให้ VLM ดูก่อนตอบ stage 1

ค่าตั้งในไฟล์การทดลอง:
    few_shot: {k: 3, selection: retrieval}      # selection: retrieval (SigLIP คล้ายที่สุด) | random (สุ่ม seed คงที่ต่อภาพ)
    stage1: {prompt: stage1_fs_v1}              # prompt ต้องมีช่อง {example_block}
    stage1: {source: knn}                       # baseline B_knn: ไม่เรียก VLM ใช้ป้ายของภาพข้างเคียงแทนคะแนน stage 1

กันรั่ว (ตรวจทุกครั้งใน select):
    - คลังตัวอย่าง = ภาพที่มีเฉลย L1 ทั้งหมด ลบภาพที่กำลังประเมิน (pipe.set_exclude) -> fold k ใช้ได้แค่ dev + fold อื่น
    - ไม่ใช้ภาพตัวเอง และไม่ใช้ภาพที่ SigLIP คล้ายภาพที่ถามเกิน dup_thr (ภาพซ้ำ/เกือบซ้ำ เช่น bakery_22 กับ bakery_40)

ภาพตัวอย่างถูกย่อ (ด้านยาว thumb_px) เก็บไว้ที่ data/processed/pipeline/fewshot_thumbs/ เพื่อลด token และให้ cache คงที่
"""
from __future__ import annotations

import hashlib
import os
import random
import threading
from pathlib import Path

import numpy as np

FS_DEFAULTS = {"k": 3, "selection": "retrieval", "dup_thr": 0.95, "thumb_px": 448}
SELECTIONS = ("retrieval", "random")
_THUMB_LOCK = threading.Lock()
_POOLS: dict = {}


def fs_settings(cfg: dict) -> dict | None:
    fs = cfg.get("few_shot")
    return None if not fs else {**FS_DEFAULTS, **fs}


def uses_examples(prompt_text: str) -> bool:
    return "{example_block}" in prompt_text


class FewShotPool:
    """embedding ของภาพขนม (SigLIP) + ป้าย L1 ของผู้เชี่ยวชาญ สำหรับเลือกตัวอย่าง / kNN"""

    def __init__(self, data, emb_path: str | Path | None = None, dup_thr: float = 0.95, thumb_px: int = 448):
        self.data, self.dup_thr, self.thumb_px = data, float(dup_thr), int(thumb_px)
        P = data.paths["processed"]
        z = np.load(emb_path or (P / "embeddings" / "siglip_desserts.npz"), allow_pickle=True)
        ids = [str(x) for x in z["image_id"]]
        E = z["emb"].astype(np.float64)
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        labeled = set(data.gt1)
        keep = [i for i, x in enumerate(ids) if x in labeled]
        self.ids = [ids[i] for i in keep]
        self.pos = {x: i for i, x in enumerate(self.ids)}
        self.sim = E[keep] @ E[keep].T
        self.thumb_dir = P / "pipeline" / "fewshot_thumbs"

    # ---------------------------------------------------------------- ป้าย
    def positives(self, img: str) -> list[str]:
        """ประเภทที่ผู้เชี่ยวชาญโหวต >= threshold (เรียงตามลำดับใน config) · ถ้าไม่มีเลยใช้ประเภทที่ได้โหวตมากสุด"""
        r = self.data.gt1.get(img, {})
        pos = [t for t in self.data.box_types if r.get(t, 0) >= self.data.thr]
        if not pos and r:
            pos = [max(self.data.box_types, key=lambda t: (r.get(t, 0), -self.data.box_types.index(t)))]
        return pos

    def label_text(self, img: str) -> str:
        return ", ".join(self.positives(img)) or "none"

    # ---------------------------------------------------------------- คลังตัวอย่าง
    def near_duplicates(self, img: str) -> list[str]:
        if img not in self.pos:
            return []
        s = self.sim[self.pos[img]]
        return [self.ids[j] for j in np.where(s >= self.dup_thr)[0] if self.ids[j] != img]

    def pool_for(self, query: str, exclude: set[str]) -> list[str]:
        bad = set(exclude) | {query} | set(self.near_duplicates(query))
        return [x for x in self.ids if x not in bad]

    def select(self, query: str, k: int, selection: str, exclude: set[str] | None, seed: int = 42) -> list[str]:
        if exclude is None:
            raise RuntimeError("few-shot ต้องเรียก pipe.set_exclude(ภาพที่ประเมิน) ก่อน — กันใช้ภาพ test เป็นตัวอย่าง")
        if selection not in SELECTIONS:
            raise ValueError(f"few_shot.selection ต้องเป็น {SELECTIONS}")
        pool = self.pool_for(query, exclude)
        if len(pool) < k:
            raise RuntimeError(f"คลังตัวอย่างมีแค่ {len(pool)} ภาพ (ต้องการ {k})")
        if selection == "retrieval":
            if query not in self.pos:
                raise KeyError(f"ไม่มี embedding ของ {query}")
            s = self.sim[self.pos[query]]
            out = sorted(pool, key=lambda x: (-s[self.pos[x]], x))[:k]
        else:
            h = int(hashlib.sha256(f"{seed}:{query}".encode()).hexdigest()[:12], 16)
            out = random.Random(h).sample(sorted(pool), k)
        self.check(query, out, exclude)
        return out

    def check(self, query: str, examples: list[str], exclude: set[str]) -> None:
        """assert กันรั่ว — ตัวอย่างต้องไม่ใช่ภาพที่กำลังประเมิน ไม่ใช่ตัวเอง และไม่ใช่ภาพเกือบซ้ำ"""
        leak = set(examples) & (set(exclude) | {query})
        dup = set(examples) & set(self.near_duplicates(query))
        if leak or dup or len(set(examples)) != len(examples):
            raise AssertionError(f"few-shot รั่ว: {query} -> {sorted(leak | dup)}")

    # ---------------------------------------------------------------- kNN baseline
    def knn_scores(self, query: str, k: int, exclude: set[str] | None) -> tuple[dict[str, float], list[str]]:
        """คะแนนประเภท = ค่าเฉลี่ยสัดส่วนโหวตของผู้เชี่ยวชาญ (r) ในภาพข้างเคียง k ภาพ — แทนคะแนน stage 1 ของ VLM"""
        nb = self.select(query, k, "retrieval", exclude)
        sc = {t: float(np.mean([self.data.gt1.get(x, {}).get(t, 0.0) for x in nb])) for t in self.data.box_types}
        return sc, nb

    # ---------------------------------------------------------------- ภาพย่อ
    def thumb(self, img: str, src: str | Path | None = None, tag: str | None = None) -> str:
        """ภาพย่อของตัวอย่าง · E3: src = ภาพที่ตัดพื้นหลังแล้ว, tag = ชื่อชุด (โฟลเดอร์แยก ไม่ปนกับภาพดิบ)"""
        out = self.thumb_dir / (f"{self.thumb_px}" if tag is None else f"{self.thumb_px}_{tag}") / (Path(img).stem + ".jpg")
        if out.exists():
            return str(out)
        from PIL import Image

        with _THUMB_LOCK:
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                im = Image.open(src if src is not None else self.data.paths["bakery_dir"] / img).convert("RGB")
                im.thumbnail((self.thumb_px, self.thumb_px), Image.LANCZOS)
                tmp = out.with_suffix(f".tmp{os.getpid()}_{threading.get_ident()}.jpg")
                im.save(tmp, quality=90)
                os.replace(tmp, out)
        return str(out)


def get_pool(data, fs: dict) -> FewShotPool:
    """แชร์ pool ต่อ (data, dup_thr, thumb_px) — โหลด embedding ครั้งเดียว"""
    key = (id(data), float(fs["dup_thr"]), int(fs["thumb_px"]))
    if key not in _POOLS:
        _POOLS[key] = FewShotPool(data, dup_thr=fs["dup_thr"], thumb_px=fs["thumb_px"])
    return _POOLS[key]


def example_block(pool: FewShotPool, examples: list[str], start: int) -> str:
    return "\n".join(f"- Image {start + i}: {pool.label_text(x)}" for i, x in enumerate(examples))


def duplicate_pairs(pool: FewShotPool) -> list[tuple[str, str, float]]:
    out = []
    for i, a in enumerate(pool.ids):
        for j in range(i + 1, len(pool.ids)):
            if pool.sim[i, j] >= pool.dup_thr:
                out.append((a, pool.ids[j], float(pool.sim[i, j])))
    return sorted(out, key=lambda x: -x[2])
