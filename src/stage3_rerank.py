"""Stage 3 — VLM จัดอันดับ candidate K กลุ่มจาก grid ที่มีหมายเลข (Set-of-Mark)

1 call = [ภาพขนม, grid ภาพตัวแทนกลุ่ม K ช่อง (6 คอลัมน์) มีหมายเลข 1..K มุมซ้ายบน]
VLM ตอบหมายเลข top_n ช่อง เรียงจากเหมาะสุด + เหตุผล
ทำซ้ำ `permutations` รอบ โดยสลับตำแหน่ง candidate ใน grid ทุกรอบ (seed คงที่ต่อภาพ/รอบ) เพื่อลดผลของตำแหน่ง
รวมด้วย Borda count: อันดับที่ i (เริ่ม 0) ได้ top_n - i คะแนน · เสมอกัน -> ถูกเลือกบ่อยกว่า -> อันดับ stage 2

grid เก็บเป็นไฟล์ (runs/grids/<hash>.jpg บน Drive) เพื่อให้ไบต์ภาพเหมือนเดิมทุก session -> cache ของ vlm_client ใช้ได้

ใช้:  python -m src.stage3_rerank --preview bakery_47.jpg --out figures/grid_preview.png [--K 24]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .prompts import render
from .vlm_client import CacheMiss, ask

FONT_CANDIDATES = ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                   "DejaVuSans-Bold.ttf", "arialbd.ttf"]


def load_font(size: int):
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
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        make_grid(paths, cols, cell, captions).save(out, quality=90)
    return out


def permute(items: list[str], image_id: str, p: int, seed: int) -> list[str]:
    """ลำดับใน grid ของรอบ p — สุ่มแบบกำหนดได้จาก (seed, ภาพ, รอบ)"""
    h = int(hashlib.sha256(f"{seed}|{image_id}|{p}".encode()).hexdigest()[:12], 16)
    rng = np.random.default_rng(h)
    return [items[i] for i in rng.permutation(len(items))]


def stage3_schema(top_n: int) -> dict:
    return {"type": "object", "properties": {"ranking": {"type": "array", "maxItems": top_n, "items": {
        "type": "object", "properties": {"box": {"type": "integer"}, "reason": {"type": "string"}},
        "required": ["box", "reason"], "additionalProperties": False}}},
        "required": ["ranking"], "additionalProperties": False}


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
               cache_only: bool = False, meta: dict | None = None, config_path: str = "config.yaml") -> dict:
    K = len(candidates)
    prompt = build_prompt(prompt_name, K, top_n, dessert, type_hint)
    perms = []
    for p in range(permutations):
        order = permute(candidates, image_id, p, seed)
        gpath = grid_file([rep_image[g] for g in order], grid_dir, cell=cell)
        rec = {"perm": p, "grid": str(gpath), "order": order}
        try:
            parsed = ask(model=model, images=[image_path, str(gpath)], prompt=prompt, schema=stage3_schema(top_n),
                         run_id=run_id, meta={**(meta or {}), "stage": 3, "perm": p, "order": order},
                         cache_tag=cache_tag, prompt_version=prompt_name, cache_only=cache_only, config_path=config_path)
            pr = parse_ranking(parsed, K, top_n)
            rec.update({"picked": [order[i] for i in pr["idx"]], "positions": [i + 1 for i in pr["idx"]],
                        "reasons": pr["reasons"], "n_invalid": pr["n_invalid"], "n_dup": pr["n_dup"],
                        "n_items": pr["n_items"], "ok": pr["ok"], "error": "" if pr["ok"] else "empty_ranking"})
        except CacheMiss:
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
    return {"ok": bool(good), "n_ok_perms": len(good), "perms": perms, "order": order, "points": pts,
            "reasons": {g: reasons.get(g, "") for g in order}}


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
