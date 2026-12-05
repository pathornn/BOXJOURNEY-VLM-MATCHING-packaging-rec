"""รันไปป์ไลน์ VLM ตามไฟล์ config ของการทดลอง แล้วประเมินผลด้วยโปรโตคอลเดียวกับ baseline

ใช้:
  python run_experiment.py --config configs/dev/stage1_v0a.yaml --split dev
  python run_experiment.py --config configs/dev/full_v0.yaml --split dev --set stage2.K=32 --set tau=0.4
  python run_experiment.py --config configs/E1/z2_qwen3vl-4b.yaml --fold 0 --resume
  python run_experiment.py --config configs/final.yaml --fold 0 --cache-only      # ตรวจว่ารันซ้ำจาก cache ได้ตัวเลขเดิม

ผลต่อภาพ (append + flush ทีละภาพ):  runs/preds/<name>/<dev|fold{k}>_r{repeat}.jsonl
ผลประเมิน:  dev   -> results/dev/<name>[_r{repeat}]_per_image.csv, results/dev/rankings/, results/dev/<name>_config.json
            fold  -> results/<name>_per_image.csv เมื่อครบทั้ง 5 fold (repeat 0)
log ดิบของทุก call: runs/<name>.jsonl (จาก vlm_client)

กติกา: --fold (test) รันได้เฉพาะเมื่อ prompt ที่ใช้อยู่ใน prompts/FROZEN.json และไฟล์ไม่ถูกแก้หลัง freeze
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from src.data.common import load_cfg, natural_key
from src.evaluation import evaluate, load_eval_data, save_run
from src.pipeline import Pipeline, check_images, prompts_used, resolve_config
from src.prompts import check_frozen
from src.vlm_client import CacheMiss, QuotaExhausted

_LOCK = threading.Lock()


def runs_dir(cfg_base: dict) -> Path:
    return Path(cfg_base.get("paths", {}).get("runs", "runs"))


def results_dir(cfg_base: dict) -> Path:
    return Path(cfg_base.get("paths", {}).get("results", "results"))


def pred_file(name: str, tag: str, repeat: int = 0, config: str = "config.yaml") -> Path:
    return runs_dir(load_cfg(config)) / "preds" / name / f"{tag}_r{repeat}.jsonl"


def load_records(name: str, tag: str = "dev", repeat: int = 0, config: str = "config.yaml", only_ok: bool = False,
                 cfg_hash: str | None = None) -> list[dict]:
    """อ่านผลต่อภาพ (ถ้าภาพเดียวกันมีหลายบรรทัด ใช้บรรทัดล่าสุด) · cfg_hash: เอาเฉพาะผลของค่าตั้งนั้น"""
    p = pred_file(name, tag, repeat, config)
    if not p.exists():
        return []
    recs = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if cfg_hash is None or r.get("cfg_hash") == cfg_hash:
                recs[r["image_id"]] = r
    out = sorted(recs.values(), key=lambda r: natural_key(r["image_id"]))
    return [r for r in out if r.get("ok")] if only_ok else out


TRANSIENT = ("APIError", "InternalServerError", "RateLimitError", "APITimeoutError", "APIConnectionError",
             "ServiceUnavailable", "QuotaExhausted")


def needs_retry(rec: dict) -> bool:
    """ต้องรันภาพนี้ใหม่ไหม: ไม่ ok หรือมีบาง call ล้มเพราะเซิร์ฟเวอร์/เครือข่าย (เช่น 503, timeout)
    ส่วน JSON ผิดรูปแบบเป็นคำตอบของโมเดลเอง (ได้ผลเดิมจาก cache) จึงไม่นับ"""
    if not rec.get("ok"):
        return True
    return any(any(t in e for t in TRANSIENT) for e in rec.get("errors", []))


def _append(path: Path, rec: dict) -> None:
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


def run_images(pipe: Pipeline, images: list[str], out: Path, repeat: int = 0, resume: bool = True, cache_only: bool = False,
               workers: int = 1, verbose: bool = True) -> list[dict]:
    done = {}
    if resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("cfg_hash") == pipe.cfg_hash and not needs_retry(r):   # ค่าตั้งเปลี่ยน/ล้มชั่วคราว -> รันใหม่ (call ที่สำเร็จแล้วมาจาก cache)
                    done[r["image_id"]] = r
                else:
                    done.pop(r["image_id"], None)
    todo = [i for i in images if i not in done]
    if verbose:
        print(f"[{pipe.cfg['name']} r{repeat}] {len(images)} ภาพ · มีผลแล้ว {len(done)} · ต้องรัน {len(todo)}"
              f"{' (cache-only)' if cache_only else ''}", flush=True)
    misses, quota = [], []

    def one(img):
        if quota:                                    # โควตาหมดแล้ว ไม่ส่งต่อ
            return img, None, "skipped"
        try:
            rec = pipe.run_image(img, repeat=repeat, cache_only=cache_only)
        except CacheMiss as e:
            misses.append(img)
            return img, None, str(e)
        except QuotaExhausted as e:
            quota.append(str(e))
            return img, None, str(e)
        _append(out, rec)
        return img, rec, ""

    n = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for fut in as_completed([ex.submit(one, i) for i in todo]):
            img, rec, err = fut.result()
            if err == "skipped":
                continue
            n += 1
            if rec is not None:
                done[img] = rec
            if verbose and (rec is None or not rec["ok"] or rec["errors"] or n % 5 == 0 or n == len(todo)):
                msg = (err[:80] if err else "cache miss") if rec is None else ("ok" if not rec["errors"] else "; ".join(rec["errors"])[:150])
                print(f"  {n}/{len(todo)} {img}: {msg}", flush=True)
    if quota:
        raise SystemExit(f"หยุด: {quota[0]}\nภาพที่เสร็จแล้วถูกเก็บไว้ — รันเซลล์เดิมซ้ำเมื่อโควตากลับมา (ระบบข้ามภาพที่เสร็จแล้ว)")
    if misses:
        raise SystemExit(f"cache-only: ไม่มีใน cache {len(misses)} ภาพ เช่น {misses[:5]}")
    return [done[i] for i in images if i in done]


def evaluate_dev(name: str, recs: list[dict], data, cfg: dict, repeat: int = 0, verbose: bool = True) -> pd.DataFrame:
    method = name if repeat == 0 else f"{name}_r{repeat}"
    preds = {r["image_id"]: r["pred"] for r in recs}
    imgs = [i for i in data.dev_images if i in preds]
    per = evaluate(method, preds, data, images=imgs)
    R = results_dir(data.cfg) / "dev"
    (R / "rankings").mkdir(parents=True, exist_ok=True)
    per.to_csv(R / f"{method}_per_image.csv", index=False)
    (R / "rankings" / f"{method}.json").write_text(json.dumps(preds, ensure_ascii=False), encoding="utf-8")
    (R / f"{name}_config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    if verbose:
        print(f"{method} (dev {len(imgs)}/{len(data.dev_images)} ภาพ): L1 Jaccard {per.L1_jaccard.mean():.3f} · "
              f"L2 nDCG@5 {per['L2_ndcg@5'].mean():.3f} · L2 Hit@1 {per['L2_hit@1'].mean():.3f} · "
              f"L2 Hit@5 {per['L2_hit@5'].mean():.3f} · L3 nDCG@10 {per['L3_ndcg@10'].mean():.3f}")
    return per


def run_config(exp, split: str = "dev", fold: int | None = None, overrides: dict | None = None, repeats: int | None = None,
               resume: bool = True, cache_only: bool = False, workers: int = 1, limit: int | None = None,
               images: list[str] | None = None, allow_unfrozen: bool = False, config: str = "config.yaml",
               data=None, index=None, verbose: bool = True) -> dict:
    """เรียกจาก notebook ได้โดยตรง: คืน {"cfg", "records": {repeat: [...]}, "per_image": {repeat: DataFrame}}"""
    data = data or load_eval_data(config)
    if isinstance(exp, (str, Path)):
        path = Path(exp)
        exp = __import__("yaml").safe_load(path.read_text(encoding="utf-8")) or {}
        exp.setdefault("name", path.stem)
    cfg = resolve_config(exp, data.cfg, overrides)
    if split == "dev":
        imgs, tag = list(images or data.dev_images), "dev"
    else:
        if fold is None:
            raise SystemExit("ต้องระบุ --fold")
        problems = check_frozen(prompts_used(cfg))
        if problems and not allow_unfrozen:
            raise SystemExit("ห้ามรันบน test fold ก่อน freeze prompt:\n  " + "\n  ".join(problems))
        imgs, tag = list(images or data.fold_images(fold)), f"fold{fold}"
    check_images(imgs, split, data, fold)
    if limit:
        imgs = imgs[:limit]
    pipe = Pipeline(cfg, data, index=index, config_path=config)
    # ความนิยม (stage2.beta) นับจากภาพที่ไม่ได้ประเมิน: dev -> 5 fold · fold k -> dev + fold อื่น
    pipe.set_exclude(data.dev_images if split == "dev" else data.fold_images(fold))
    out = {"cfg": cfg, "records": {}, "per_image": {}}
    for r in range(int(repeats if repeats is not None else cfg.get("repeats", 1))):
        recs = run_images(pipe, imgs, pred_file(cfg["name"], tag, r, config), r, resume, cache_only, workers, verbose)
        out["records"][r] = recs
        if verbose:
            bad = [x for x in recs if not x["ok"]]
            if bad:
                print(f"  ภาพที่มี error {len(bad)}: {[x['image_id'] for x in bad][:8]}")
        if split == "dev" and recs:
            out["per_image"][r] = evaluate_dev(cfg["name"], recs, data, cfg, r, verbose)
    if split != "dev":
        _maybe_evaluate_folds(cfg, data, config, verbose)
    return out


def _maybe_evaluate_folds(cfg: dict, data, config: str, verbose: bool) -> None:
    """ประเมินรวมเมื่อทุกภาพของทั้ง 5 fold มีผล (ของค่าตั้งปัจจุบัน)
    ภาพที่ล้ม (ok = False) ยังนับ — ใช้ลำดับสำรองที่ pipeline สร้างไว้ (เช่น ลำดับ stage 2) และรายงานจำนวนไว้"""
    from src.pipeline import config_hash

    h = config_hash(cfg)
    preds, failed = {}, []
    for k in range(data.n_folds):
        recs = {r["image_id"]: r for r in load_records(cfg["name"], f"fold{k}", 0, config, cfg_hash=h)}
        missing = [i for i in data.fold_images(k) if i not in recs]
        if missing:
            if verbose:
                print(f"fold {k}: ยังไม่ครบ ({len(data.fold_images(k)) - len(missing)}/{len(data.fold_images(k))}) — ประเมินรวมเมื่อครบทุก fold")
            return
        preds.update({i: recs[i]["pred"] for i in data.fold_images(k)})
        failed += [i for i in data.fold_images(k) if not recs[i].get("ok")]
    per = evaluate(cfg["name"], preds, data)
    out = save_run(cfg["name"], preds, per, data, {**cfg, "n_failed": len(failed), "failed_images": failed})
    if verbose:
        print(f"ครบ 5 fold: {len(per)} ภาพ (ล้ม {len(failed)} ภาพ ใช้ลำดับสำรอง) · L2 nDCG@5 {per['L2_ndcg@5'].mean():.3f} -> {out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="ไฟล์ config ของการทดลอง")
    ap.add_argument("--base-config", default="config.yaml")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", choices=["dev"])
    g.add_argument("--fold", type=int)
    ap.add_argument("--model", default=None, help="แทนค่า model ในไฟล์ config")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="แทนค่า เช่น stage2.K=32")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="ข้ามภาพที่มีผล ok แล้ว (ค่าเริ่มต้นเปิดอยู่แล้ว ใส่ไว้ให้ตรง README)")
    ap.add_argument("--fresh", action="store_true", help="ไม่ข้ามภาพที่มีผลแล้ว (cache ของ VLM ยังใช้อยู่)")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--workers", type=int, default=2, help="จำนวน call พร้อมกัน (vLLM บน T4 ตั้ง --max-num-seqs 2)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--allow-unfrozen", action="store_true", help="(ไม่แนะนำ) รัน test fold ด้วย prompt ที่ยังไม่ freeze")
    args = ap.parse_args(argv)
    overrides = dict(kv.split("=", 1) for kv in args.set)
    if args.model:
        overrides["model"] = args.model
        overrides.setdefault("name", None)
    exp = __import__("yaml").safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    exp.setdefault("name", Path(args.config).stem)
    if args.model and overrides.get("name") is None:
        overrides["name"] = f"{exp.get('name', Path(args.config).stem)}_{args.model}"
    overrides = {k: v for k, v in overrides.items() if v is not None}
    run_config(exp, split="dev" if args.split else "fold", fold=args.fold, overrides=overrides, repeats=args.repeats,
               resume=not args.fresh, cache_only=args.cache_only, workers=args.workers, limit=args.limit,
               allow_unfrozen=args.allow_unfrozen, config=args.base_config)


if __name__ == "__main__":
    sys.exit(main())
