"""ตัดพื้นหลังทั้งชุดแล้วเก็บบน Drive (ทำครั้งเดียว การทดลอง E3 ใช้ผลที่เก็บไว้ ไม่ต้องรัน YOLO/SAM ซ้ำ)

ใช้:  python -m src.segmentation.run --kind dessert [--method yolo_foodseg103|sam3] [--limit 10] [--overwrite]
      python -m src.segmentation.run --kind box     [--method sam3]

resume: ภาพที่มีใน progress.jsonl แล้วจะถูกข้าม (ต้องใช้ค่าตั้งเดิม — params.json ต่างกันจะหยุดและบอกให้ใช้ --overwrite)
ภาพขนม = ทุกภาพใน images_meta.csv (ชุดเดียวกับที่สกัด SigLIP) · ภาพกล่อง = ทุกภาพที่เปิดได้ใน inventory/packaging_images.csv
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .masks import clean_mask, composite, decide, seg_kind_cfg
from .store import MANIFEST_COLS, SegStore, seg_root


def dessert_items(data) -> list[tuple[str, str, str]]:
    """(key, ภาพดิบ, ชื่อไฟล์ผล) ของภาพขนมทุกภาพ"""
    bdir = data.paths["bakery_dir"]
    return [(i, str(bdir / i), Path(i).stem + ".png") for i in sorted(data.meta.image_id)]


def box_items(data) -> list[tuple[str, str, str]]:
    """(key = path ดิบตาม catalog, ภาพดิบ, path ผลใต้ images/ ตามโครงสร้าง <ประเภท>/<ขนาด>/<SKU>/)"""
    inv = pd.read_csv(data.paths["inventory"] / "packaging_images.csv", dtype={"sku": str})
    inv = inv[inv.ok]
    pdir = str(data.paths["packaging_dir"]).replace("\\", "/").rstrip("/") + "/"
    out = []
    for p in sorted(inv.path.astype(str)):
        q = p.replace("\\", "/")
        rel = q[len(pdir):] if q.startswith(pdir) else Path(q).name
        out.append((p, p, str(Path(rel).with_suffix(".png"))))
    return out


def items_for(data, kind: str) -> list[tuple[str, str, str]]:
    return dessert_items(data) if kind == "dessert" else box_items(data)


def _params_key(kcfg: dict) -> str:
    return json.dumps(kcfg, sort_keys=True, ensure_ascii=False)


def prepare_root(root: Path, kcfg: dict, overwrite: bool = False) -> None:
    root = Path(root)
    pj = root / "params.json"
    if overwrite and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    if pj.exists():
        old = json.loads(pj.read_text(encoding="utf-8"))
        if _params_key(old) != _params_key(kcfg):
            raise SystemExit(f"{root}: ค่าตั้งต่างจากที่ตัดไว้แล้ว\n  เดิม: {old}\n  ใหม่: {kcfg}\n"
                             "-> ใช้ overwrite=True (ตัดใหม่ทั้งหมด) หรือแก้ config.yaml กลับเป็นค่าเดิม")
    else:
        pj.write_text(json.dumps(kcfg, indent=2, ensure_ascii=False), encoding="utf-8")


def load_progress(root: Path) -> dict[str, dict]:
    p = Path(root) / "progress.jsonl"
    done = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["key"]] = r
    return done


def segment_one(img, segmenter, kcfg: dict) -> tuple[np.ndarray, dict]:
    raw, info = segmenter.mask(img)
    m = clean_mask(raw, kcfg["min_component"], kcfg["fill_holes"])
    status = decide(m, int(info.get("n_inst", 0)), float(kcfg["fallback"]["min_area"]))
    return m, {"status": status, "area": round(float(m.mean()), 4), "n_inst": int(info.get("n_inst", 0)),
               "score_max": round(float(info.get("score_max", 0.0)), 4)}


def segment_set(items: list[tuple[str, str, str]], segmenter, kcfg: dict, root: str | Path, overwrite: bool = False,
                limit: int | None = None, verbose: bool = True) -> pd.DataFrame:
    """ตัดทุกภาพใน items (ข้ามที่ทำแล้ว) -> เขียน manifest.csv · คืน manifest"""
    from PIL import Image

    root = Path(root)
    prepare_root(root, kcfg, overwrite)
    done = load_progress(root)
    todo = [it for it in items if it[0] not in done][:limit] if limit else [it for it in items if it[0] not in done]
    if verbose:
        print(f"[{kcfg['kind']}/{kcfg['method']}] ทั้งหมด {len(items)} · ทำแล้ว {len(done)} · ต้องทำ {len(todo)}", flush=True)
    comp = kcfg["composite"]
    t_all = time.time()
    with open(root / "progress.jsonl", "a", encoding="utf-8") as f:
        for n, (key, src, rel) in enumerate(todo, 1):
            t0 = time.time()
            img = Image.open(src).convert("RGB")
            m, info = segment_one(img, segmenter, kcfg)
            seg_p, mask_p = root / "images" / rel, root / "masks" / rel
            seg_p.parent.mkdir(parents=True, exist_ok=True)
            mask_p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(m.astype(np.uint8) * 255).save(mask_p)
            if info["status"] == "ok":
                tmp = seg_p.with_name(seg_p.stem + f".tmp{os.getpid()}.png")
                composite(img, m, comp["bg"], comp["feather"], comp["crop"], comp["margin"]).save(tmp)
                os.replace(tmp, seg_p)
            rec = {"key": key, "src": src, "seg_path": str(seg_p) if info["status"] == "ok" else "", "mask_path": str(mask_p),
                   **info, "w": img.width, "h": img.height, "seconds": round(time.time() - t0, 3)}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[key] = rec
            if verbose and (n % 100 == 0 or n == len(todo)):
                el = time.time() - t_all
                print(f"  {n}/{len(todo)} · {el / n:.2f} s/ภาพ · เหลือ ~{el / n * (len(todo) - n) / 60:.1f} นาที", flush=True)
    keys = [it[0] for it in items]
    if all(k in done for k in keys):
        return write_manifest(root, [done[k] for k in keys])
    if verbose:
        print(f"ยังไม่ครบ ({sum(k in done for k in keys)}/{len(keys)}) — ยังไม่เขียน manifest.csv")
    return pd.DataFrame([done[k] for k in keys if k in done]).reindex(columns=MANIFEST_COLS)


def write_manifest(root: Path, rows: list[dict]) -> pd.DataFrame:
    """เรียงตาม key + ปัดทศนิยม ให้ไฟล์เหมือนเดิมทุกครั้งที่เขียนจากผลชุดเดิม (sha256 ใช้ใน config hash) · เวลาแยกไว้ใน timing.json"""
    df = pd.DataFrame(rows)
    secs = float(pd.to_numeric(df.get("seconds", pd.Series(dtype=float)), errors="coerce").sum())
    df = df.reindex(columns=MANIFEST_COLS).sort_values("key").reset_index(drop=True)
    df["seg_path"] = df.seg_path.fillna("")
    df.to_csv(Path(root) / "manifest.csv", index=False, float_format="%.4f")
    (Path(root) / "timing.json").write_text(json.dumps({"n": len(df), "seconds_total": round(secs, 1),
                                                        "seconds_per_image": round(secs / max(len(df), 1), 3)}), encoding="utf-8")
    return df


def run(data, kind: str, method: str | None = None, overwrite: bool = False, limit: int | None = None,
        segmenter=None, device: str | None = None) -> SegStore | pd.DataFrame:
    from .backends import make_segmenter

    kcfg = seg_kind_cfg(data.cfg, kind, method)
    root = seg_root(data.cfg, kind, kcfg["method"])
    items = items_for(data, kind)
    if segmenter is None and (overwrite or len(load_progress(root)) < len(items)):
        segmenter = make_segmenter(kcfg, device)        # ทำครบแล้ว -> ไม่ต้องโหลดโมเดล
    df = segment_set(items, segmenter, kcfg, root, overwrite=overwrite, limit=limit)
    return SegStore(root, kind, kcfg["method"]) if (root / "manifest.csv").exists() and len(df) == len(items) else df


def main(argv=None):
    from ..evaluation import load_eval_data

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--kind", required=True, choices=["dessert", "box"])
    ap.add_argument("--method", default=None, choices=["yolo_foodseg103", "sam3"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    out = run(load_eval_data(args.config), args.kind, args.method, args.overwrite, args.limit)
    if isinstance(out, SegStore):
        print(out.summary())


if __name__ == "__main__":
    main()
