"""Stage 3 — VLM จัดอันดับ candidate K กลุ่มจาก grid ที่มีหมายเลข (Set-of-Mark)

1 call = [ภาพขนม, grid ภาพตัวแทนกลุ่ม K ช่อง (6 คอลัมน์) มีหมายเลข 1..K มุมซ้ายบน]
VLM ตอบหมายเลข top_n ช่อง เรียงจากเหมาะสุด + เหตุผล
ทำซ้ำ `permutations` รอบ โดยสลับตำแหน่ง candidate ใน grid ทุกรอบ (seed คงที่ต่อภาพ/รอบ) เพื่อลดผลของตำแหน่ง
รวมด้วย Borda count: อันดับที่ i (เริ่ม 0) ได้ top_n - i คะแนน · เสมอกัน -> ถูกเลือกบ่อยกว่า -> อันดับ stage 2

v2: mode = "score" ให้ VLM ให้คะแนน 0–10 ทุกช่อง (ไม่ต้องเลือกอันดับ — ลดผลของตำแหน่ง) รวมด้วยค่าเฉลี่ยข้ามรอบ
    prompt ที่มีคำว่า "notes" ในข้อความ จะได้ schema ที่มีช่อง notes ก่อนคำตอบ (ให้โมเดลคิดเรื่องขนมก่อนเลือก)
    ผลรวมทั้งสองโหมดคืน `vote` = ค่า 0–1 ต่อกลุ่ม (ใช้ผสมกับคะแนน stage 2 ใน pipeline ด้วยน้ำหนัก fusion_lambda)

grid เก็บเป็นไฟล์ (runs/grids/<hash>.jpg บน Drive) เพื่อให้ไบต์ภาพเหมือนเดิมทุก session -> cache ของ vlm_client ใช้ได้

ใช้:  python -m src.stage3_rerank --preview bakery_47.jpg --out figures/grid_preview.png [--K 24]
"""
from __future__ import annotations

import argparse
import hashlib
import threading
from pathlib import Path

import numpy as np

from .prompts import load_prompt, render
from .vlm_client import CacheMiss, QuotaExhausted, ask

# Pillow/FreeType ไม่ปลอดภัยเมื่อหลาย thread โหลดฟอนต์/วาดพร้อมกัน (kernel ตายเงียบๆ ตอนเริ่ม stage 3 ที่ workers > 1)
# -> สร้าง grid ทีละอัน (ใช้เวลาเสี้ยววินาที) ส่วนการเรียก VLM ยังทำพร้อมกันได้
_DRAW_LOCK = threading.RLock()
_FONTS: dict = {}

FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                   "DejaVuSans-Bold.ttf", "arialbd.ttf"]


def load_font(size: int):
    with _DRAW_LOCK:
        if size not in _FONTS:
            _FONTS[size] = _load_font(size)
        return _FONTS[size]


def _load_font(size: int):
    from PIL import ImageFont

    for f in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size) if hasattr(ImageFont, "load_default") else ImageFont.load_default()


def fit_into(canvas, im, x: int, y: int, cell: int, pad: int = 4) -> None:
    im = im.copy()
    im.thumbnail((cell - 2 * pad, cell - 2 * pad))
    canvas.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))


def make_grid(paths: list[str], cols: int = 6, cell: int = 224, captions: list[str] | None = None):
    """grid ภาพ มีหมายเลข 1..N ในกล่องดำมุมซ้ายบน (captions: ข้อความใต้ภาพ สำหรับ E4 ภายหลัง)"""
    from PIL import Image, ImageDraw

    with _DRAW_LOCK:
        return _make_grid(paths, cols, cell, captions)


def _make_grid(paths: list[str], cols: int, cell: int, captions: list[str] | None):
    from PIL import Image, ImageDraw

    rows = int(np.ceil(len(paths) / cols))
    grid = Image.new("RGB", (cell * cols, cell * rows), "white")
    draw = ImageDraw.Draw(grid)
    font, small = load_font(int(cell * 0.17)), load_font(int(cell * 0.08))
    for i, p in enumerate(paths):
        x, y = (i % cols) * cell, (i // cols) * cell
        fit_into(grid, Image.open(p).convert("RGB"), x, y, cell)
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(200, 200, 200), width=1)
        label = str(i + 1)
        tw = draw.textbbox((0, 0), label, font=font)[2]
        draw.rectangle([x, y, x + tw + 14, y + int(cell * 0.21)], fill="black")
        draw.text((x + 7, y + 2), label, fill="white", font=font)
        if captions:
            draw.rectangle([x, y + cell - int(cell * 0.11), x + cell, y + cell], fill="white")
            draw.text((x + 4, y + cell - int(cell * 0.105)), captions[i], fill="black", font=small)
    return grid


def grid_file(paths: list[str], grid_dir: str | Path, cols: int = 6, cell: int = 224, captions: list[str] | None = None) -> Path:
    """สร้าง grid ครั้งเดียวแล้วใช้ไฟล์เดิม (ชื่อไฟล์ = hash ของรายการภาพ + ค่าตั้ง)"""
    key = hashlib.sha256(("|".join(paths) + f"|{cols}|{cell}|" + "|".join(captions or [])).encode()).hexdigest()[:20]
    out = Path(grid_dir) / f"{key}.jpg"
    with _DRAW_LOCK:
        if not out.exists():
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(".tmp.jpg")
            make_grid(paths, cols, cell, captions).save(tmp, quality=90)
            tmp.replace(out)                 # เขียนเสร็จค่อยเปลี่ยนชื่อ กันอีก thread/session อ่านไฟล์ครึ่งๆ
    return out


def permute(items: list[str], image_id: str, p: int, seed: int) -> list[str]:
    """ลำดับใน grid ของรอบ p — สุ่มแบบกำหนดได้จาก (seed, ภาพ, รอบ)"""
    h = int(hashlib.sha256(f"{seed}|{image_id}|{p}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    return [items[i] for i in rng.permutation(len(items))]


def stage3_schema(top_n: int, mode: str = "rank", K: int = 24, notes: bool = False) -> dict:
    props = {"notes": {"type": "string"}} if notes else {}
    if mode == "score":
        props["scores"] = {"type": "array", "maxItems": K, "items": {
            "type": "object", "properties": {"box": {"type": "integer"}, "score": {"type": "number"}},
            "required": ["box", "score"], "additionalProperties": False}}
    else:
        props["ranking"] = {"type": "array", "maxItems": top_n, "items": {
            "type": "object", "properties": {"box": {"type": "integer"}, "reason": {"type": "string"}},
            "required": ["box", "reason"], "additionalProperties": False}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def uses_notes(prompt_name: str) -> bool:
    return '"notes"' in load_prompt(prompt_name)


def parse_scores(parsed: dict | None, K: int) -> dict:
    """คะแนน 0–10 ต่อช่อง (0-based) · ช่องที่ไม่มีคะแนนเติมด้วยค่าเฉลี่ยของช่องที่มี"""
    items = (parsed or {}).get("scores") if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        return {"scores": {}, "n_invalid": 0, "n_dup": 0, "n_missing": K, "ok": False}
    sc, n_invalid, n_dup = {}, 0, 0
    for it in items:
        try:
            b, v = int(it.get("box")), float(it.get("score"))
        except (TypeError, ValueError, AttributeError):
            n_invalid += 1
            continue
        if not 1 <= b <= K or v != v:
            n_invalid += 1
        elif b - 1 in sc:
            n_dup += 1
        else:
            sc[b - 1] = float(np.clip(v, 0, 10))
    n_missing = K - len(sc)
    if sc:
        fill = float(np.mean(list(sc.values())))
        sc.update({i: fill for i in range(K) if i not in sc})
    return {"scores": sc, "n_invalid": n_invalid, "n_dup": n_dup, "n_missing": n_missing, "ok": len(sc) > 0 and n_missing < K / 2}


def parse_ranking(parsed: dict | None, K: int, top_n: int) -> dict:
    """หมายเลขที่ใช้ได้ (0-based ตามตำแหน่งใน grid) + นับหมายเลขนอกช่วง/ซ้ำ"""
    items = (parsed or {}).get("ranking") if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        return {"idx": [], "reasons": [], "n_invalid": 0, "n_dup": 0, "n_items": 0, "ok": False}
    idx, reasons, seen, n_invalid, n_dup = [], [], set(), 0, 0
    for it in items:
        try:
            b = int(it.get("box")) if isinstance(it, dict) else int(it)
        except (TypeError, ValueError):
            n_invalid += 1
            continue
        if not 1 <= b <= K:
            n_invalid += 1
        elif b in seen:
            n_dup += 1
        else:
            seen.add(b)
            idx.append(b - 1)
            reasons.append(str(it.get("reason", "")) if isinstance(it, dict) else "")
        if len(idx) >= top_n:
            break
    return {"idx": idx, "reasons": reasons, "n_invalid": n_invalid, "n_dup": n_dup, "n_items": len(items), "ok": len(idx) > 0}


def borda(picks: list[list[str]], top_n: int, tiebreak: list[str]) -> tuple[list[str], dict[str, float]]:
    """picks = รายการ group_id ที่ VLM เลือก (เรียงแล้ว) ของแต่ละรอบ -> (อันดับรวม, คะแนน)
    เฉพาะกลุ่มที่ถูกเลือกอย่างน้อย 1 รอบ"""
    pts: dict[str, float] = {}
    cnt: dict[str, int] = {}
    for lst in picks:
        for i, g in enumerate(lst[:top_n]):
            pts[g] = pts.get(g, 0.0) + (top_n - i)
            cnt[g] = cnt.get(g, 0) + 1
    pos = {g: i for i, g in enumerate(tiebreak)}
    order = sorted(pts, key=lambda g: (-pts[g], -cnt[g], pos.get(g, len(pos)), g))
    return order, pts


def build_prompt(prompt_name: str, K: int, top_n: int, dessert: str = "", type_hint: str = "", extra: str = "") -> str:
    return render(prompt_name, K=K, top_n=top_n, dessert=dessert or "unknown dessert",
                  type_hint=type_hint or "no hint", extra_block=(" " + extra) if extra else "")


def run_stage3(image_path: str, image_id: str, candidates: list[str], rep_image: dict[str, str], prompt_name: str, model: str,
               top_n: int, permutations: int, seed: int, run_id: str, grid_dir: str | Path, cell: int = 224,
               dessert: str = "", type_hint: str = "", tiebreak: list[str] | None = None, cache_tag: str | None = None,
               cache_only: bool = False, meta: dict | None = None, config_path: str = "config.yaml", mode: str = "rank") -> dict:
    if mode == "score":
        return _run_stage3_score(image_path, image_id, candidates, rep_image, prompt_name, model, permutations, seed, run_id,
                                 grid_dir, cell, dessert, type_hint, tiebreak, cache_tag, cache_only, meta, config_path)
    K = len(candidates)
    prompt = build_prompt(prompt_name, K, top_n, dessert, type_hint)
    schema = stage3_schema(top_n, "rank", K, uses_notes(prompt_name))
    perms = []
    for p in range(permutations):
        order = permute(candidates, image_id, p, seed)
        gpath = grid_file([rep_image[g] for g in order], grid_dir, cell=cell)
        rec = {"perm": p, "grid": str(gpath), "order": order}
        try:
            parsed = ask(model=model, images=[image_path, str(gpath)], prompt=prompt, schema=schema,
                         run_id=run_id, meta={**(meta or {}), "stage": 3, "perm": p, "order": order},
                         cache_tag=cache_tag, prompt_version=prompt_name, cache_only=cache_only, config_path=config_path)
            pr = parse_ranking(parsed, K, top_n)
            rec.update({"picked": [order[i] for i in pr["idx"]], "positions": [i + 1 for i in pr["idx"]],
                        "notes": str((parsed or {}).get("notes", "")) if isinstance(parsed, dict) else "",
                        "reasons": pr["reasons"], "n_invalid": pr["n_invalid"], "n_dup": pr["n_dup"],
                        "n_items": pr["n_items"], "ok": pr["ok"], "error": "" if pr["ok"] else "empty_ranking"})
        except (CacheMiss, QuotaExhausted):
            raise
        except Exception as e:
            rec.update({"picked": [], "positions": [], "reasons": [], "n_invalid": 0, "n_dup": 0, "n_items": 0,
                        "ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        perms.append(rec)
    good = [r["picked"] for r in perms if r["ok"]]
    order, pts = borda(good, top_n, tiebreak or candidates)
    reasons = {}
    for r in perms:
        for g, why in zip(r["picked"], r["reasons"]):
            reasons.setdefault(g, why)
    vote = {g: v / (top_n * max(len(good), 1)) for g, v in pts.items()}        # 0–1
    return {"ok": bool(good), "mode": "rank", "n_ok_perms": len(good), "perms": perms, "order": order, "points": pts,
            "vote": vote, "reasons": {g: reasons.get(g, "") for g in order}}


def _run_stage3_score(image_path, image_id, candidates, rep_image, prompt_name, model, permutations, seed, run_id, grid_dir,
                      cell, dessert, type_hint, tiebreak, cache_tag, cache_only, meta, config_path) -> dict:
    K = len(candidates)
    prompt = build_prompt(prompt_name, K, 0, dessert, type_hint)
    schema = stage3_schema(0, "score", K, uses_notes(prompt_name))
    perms, sums, cnt = [], {}, {}
    for p in range(permutations):
        order = permute(candidates, image_id, p, seed)
        gpath = grid_file([rep_image[g] for g in order], grid_dir, cell=cell)
        rec = {"perm": p, "grid": str(gpath), "order": order}
        try:
            parsed = ask(model=model, images=[image_path, str(gpath)], prompt=prompt, schema=schema, run_id=run_id,
                         meta={**(meta or {}), "stage": 3, "perm": p, "order": order}, cache_tag=cache_tag,
                         prompt_version=prompt_name, cache_only=cache_only, config_path=config_path)
            ps = parse_scores(parsed, K)
            rec.update({"scores": [ps["scores"].get(i) for i in range(K)], "notes": str((parsed or {}).get("notes", "")),
                        "n_invalid": ps["n_invalid"], "n_dup": ps["n_dup"], "n_missing": ps["n_missing"], "ok": ps["ok"],
                        "error": "" if ps["ok"] else "too_many_missing_scores"})
            if ps["ok"]:
                for i, g in enumerate(order):
                    sums[g] = sums.get(g, 0.0) + ps["scores"][i]
                    cnt[g] = cnt.get(g, 0) + 1
        except (CacheMiss, QuotaExhausted):
            raise
        except Exception as e:
            rec.update({"scores": [], "notes": "", "n_invalid": 0, "n_dup": 0, "n_missing": K, "ok": False,
                        "error": f"{type(e).__name__}: {str(e)[:200]}"})
        perms.append(rec)
    vote = {g: sums[g] / cnt[g] / 10.0 for g in sums}                                    # 0–1
    pos = {g: i for i, g in enumerate(tiebreak or candidates)}
    order = sorted(vote, key=lambda g: (-vote[g], pos.get(g, len(pos)), g))
    n_ok = sum(r["ok"] for r in perms)
    return {"ok": n_ok > 0, "mode": "score", "n_ok_perms": n_ok, "perms": perms, "order": order,
            "points": {g: round(v * 10, 3) for g, v in vote.items()}, "vote": vote, "reasons": {}}


def main(argv=None):
    from .evaluation import load_eval_data
    from .stage2_candidates import CandidateIndex, select_candidates

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--preview", required=True, help="image_id ของภาพขนม เช่น bakery_47.jpg")
    ap.add_argument("--out", default="figures/grid_preview.png")
    ap.add_argument("--K", type=int, default=None)
    ap.add_argument("--cell", type=int, default=224)
    args = ap.parse_args(argv)
    data = load_eval_data(args.config)
    K = args.K or int(data.cfg.get("pipeline", {}).get("K", 24))
    idx = CandidateIndex(data, "rep")
    c = select_candidates(idx, args.preview, K, None, mode="none")["candidates"]
    from PIL import Image
    grid = make_grid([idx.rep_image[g] for g in c], cell=args.cell)
    des = Image.open(data.paths["bakery_dir"] / args.preview).convert("RGB")
    canvas = Image.new("RGB", (grid.width + grid.height, grid.height), "white")
    fit_into(canvas, des, 0, 0, grid.height)
    canvas.paste(grid, (grid.height, 0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"grid {K} ช่อง ({grid.width}x{grid.height}) -> {args.out}")
    for i, g in enumerate(c, 1):
        print(f"  {i:2d} {g}", end="\n" if i % 6 == 0 else "")


if __name__ == "__main__":
    main()
