"""SegStore — ชุดภาพที่ตัดพื้นหลังแล้ว 1 ชุด (kind x วิธี) และ map ภาพดิบ -> ภาพที่ใช้จริง

โครงสร้างบน Drive (data/processed/segmentation/<kind>/<วิธี>/):
    params.json      ค่าตั้งที่ใช้ตัด (ต้องตรงกันทุกครั้งที่ resume)
    progress.jsonl   ผลต่อภาพ (append + flush ทีละภาพ — session หลุดไม่เสียของที่ทำแล้ว)
    manifest.csv     สรุปเรียงตาม key (เขียนตอนจบ) — sha256 ของไฟล์นี้ถูกใส่ใน config hash ของการทดลอง
    images/...png    ภาพบนพื้นขาว · masks/...png  mask 0/255

key ของขนม = image_id (bakery_1.jpg) · key ของกล่อง = path ดิบตาม catalog (data/raw/images/packaging/...)
ภาพที่ status ไม่ใช่ ok (fallback) -> path() คืนภาพดิบ
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

MANIFEST_COLS = ["key", "src", "seg_path", "mask_path", "status", "area", "n_inst", "score_max", "w", "h"]   # ไม่มีเวลา (ไฟล์ต้องเหมือนเดิมเมื่อผลเดิม)


def seg_root(base_cfg: dict, kind: str, method: str) -> Path:
    from .masks import seg_cfg

    processed = Path((base_cfg or {}).get("paths", {}).get("processed", "data/processed"))
    return processed / seg_cfg(base_cfg)["dir"] / kind / method


def manifest_sha(root: Path) -> str:
    p = Path(root) / "manifest.csv"
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12] if p.exists() else "missing"


class SegStore:
    def __init__(self, root: str | Path, kind: str | None = None, method: str | None = None):
        self.root = Path(root)
        self.kind, self.method = kind or self.root.parent.name, method or self.root.name
        p = self.root / "manifest.csv"
        if not p.exists():
            raise FileNotFoundError(f"ไม่พบ {p} — รันการตัดภาพ ({self.kind}, {self.method}) ในส่วน 6.2 ก่อน")
        self.df = pd.read_csv(p, dtype={"key": str})
        self.rows = {r.key: r for r in self.df.itertuples(index=False)}

    @classmethod
    def open(cls, base_cfg: dict, kind: str, method: str) -> "SegStore":
        return cls(seg_root(base_cfg, kind, method), kind, method)

    def __contains__(self, key: str) -> bool:
        return key in self.rows

    def ok(self, key: str) -> bool:
        r = self.rows.get(key)
        return r is not None and r.status == "ok"

    def path(self, key: str, raw: str | Path | None = None) -> str:
        """ภาพที่ใช้จริง: ภาพที่ตัดแล้วถ้า ok ไม่งั้นภาพดิบ (raw หรือ src ใน manifest)"""
        r = self.rows.get(key)
        if r is None:
            if raw is None:
                raise KeyError(f"{key} ไม่อยู่ใน manifest ของ {self.kind}/{self.method}")
            return str(raw)
        return str(r.seg_path) if r.status == "ok" else str(raw if raw is not None else r.src)

    def mask_path(self, key: str) -> str | None:
        r = self.rows.get(key)
        return None if r is None or not isinstance(r.mask_path, str) else str(r.mask_path)

    def sha(self) -> str:
        return manifest_sha(self.root)

    def summary(self) -> dict:
        d = self.df
        return {"kind": self.kind, "method": self.method, "n": len(d), "ok": int((d.status == "ok").sum()),
                "fallback": int((d.status != "ok").sum()), "fallback_rate": float((d.status != "ok").mean()) if len(d) else 0.0,
                "area_median": float(d.loc[d.status == "ok", "area"].median()) if (d.status == "ok").any() else float("nan")}
