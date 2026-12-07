"""เฟส 8 — สร้างชุดประเมินแบบ blind สำหรับผู้เชี่ยวชาญ

ขั้นตอน (ทั้งหมด deterministic จาก seed — สร้างซ้ำได้ตัวเลขเดิม):
1. ระบบที่ประเมิน: ชื่อย่อ (B1, B_knn, E1_best, final, ...) -> ชื่อผลใน results/rankings/<method>.json
2. สุ่มภาพจากภาพ test (5 fold, ไม่รวม dev) แบบแบ่งชั้นตามชนิดขนม (สัดส่วนเท่าชุด test)
3. ต่อภาพ: รวมกล่อง (กลุ่ม L2) top-k ของทุกระบบเป็นชุดเดียว (pool) — กล่องที่หลายระบบแนะนำซ้ำแสดงครั้งเดียว
   ผู้ประเมินให้คะแนนกล่องทีละใบ จึงไม่รู้ว่ากล่องไหนมาจากระบบไหน หรือระบบแนะนำเป็นอันดับเท่าไร
4. สลับลำดับภาพ และลำดับกล่องในแต่ละภาพ · เพิ่มหน้าซ้ำ (ภาพเดิม สลับกล่องใหม่) ไว้ช่วงหลัง เพื่อวัดความคงที่ของผู้ประเมินคนเดียว
5. เขียน
   - <blind>/blindform_<TAG>/   ภาพหน้า page_XX.jpg + build_form.gs (Apps Script) + คำชี้แจง — ส่วนที่ใช้ทำแบบฟอร์มได้
   - <blind>/key/               key.csv (หน้า, กล่อง -> ภาพ, กลุ่ม, ระบบ:อันดับ), pages.csv, design.json — ห้ามแชร์ผู้ประเมิน

CLI:  python -m src.blind.make_form --n 40 --systems B1 B_knn E1_best final [--tag v1]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.common import natural_key

# ----------------------------------------------------------------------------------------------- ค่าคงที่ของแบบฟอร์ม
SCALE = {0: "ไม่เหมาะ", 1: "พอใช้", 2: "เหมาะ"}
COLUMNS = [f"{k} = {v}" for k, v in SCALE.items()]          # คอลัมน์ของคำถาม grid (ขึ้นต้นด้วยตัวเลข -> อ่านคำตอบง่าย)
SCALE_HELP = {
    2: "เหมาะ — แนะนำให้ลูกค้าใช้กล่องนี้กับขนมในภาพได้เลย (ประเภทและขนาดเข้ากัน)",
    1: "พอใช้ — ใส่ได้แต่ไม่ใช่ตัวเลือกที่ดี (เช่น ใหญ่/เล็กไปบ้าง ทรงไม่ค่อยเข้ากับขนม)",
    0: "ไม่เหมาะ — ไม่ควรใช้กับขนมนี้ (ผิดประเภท ใส่ไม่ลง หรือใหญ่เกินไปมาก)",
}
TYPE_TH = {
    "CakeBox": "กล่องเค้ก",
    "FlatPastryBox": "กล่องแบน (เรียงขนมชั้นเดียว)",
    "SnackBox": "กล่องสแน็คบ็อกซ์",
    "CookieBagBox": "ถุง/กล่องคุกกี้",
}
RATER_Q = "รหัสผู้ประเมิน"
EXP_Q = "ประสบการณ์ด้านบรรจุภัณฑ์เบเกอรี่ (ปี)"


def grid_title(page: int) -> str:
    """ชื่อคำถาม grid ต้องไม่ซ้ำกันทุกหน้า (CSV ที่ export จาก Google Form ใช้ชื่อคำถามเป็นหัวคอลัมน์)"""
    return f"ภาพที่ {page} — ให้คะแนนกล่องแต่ละใบ"


def row_label(box: int, box_type: str, size_text: str) -> str:
    return f"กล่อง {box} · {TYPE_TH.get(box_type, box_type)} · {size_text}"


def size_text_th(W, L, H, flag) -> str:
    if str(flag) == "invalid" or not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (W, L, H)):
        return "ไม่ระบุขนาด"
    f = lambda x: f"{x:g}"
    return f"{f(W)} × {f(L)} × {f(H)} ซม."


def size_text_en(W, L, H, flag) -> str:
    if str(flag) == "invalid" or not all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (W, L, H)):
        return "size n/a"
    f = lambda x: f"{x:g}"
    return f"{f(W)} × {f(L)} × {f(H)} cm"


# ----------------------------------------------------------------------------------------------- ระบบที่ประเมิน
def resolve_systems(names: list[str], results: str | Path = "results", final_dir: str | Path = "configs/final",
                    main_model: str | None = None) -> dict[str, str]:
    """ชื่อย่อ -> ชื่อผล (ไฟล์ results/rankings/<method>.json)

    B0, B1                ตามชื่อ (baseline เฟส 2)
    B_knn                 E2_knn_k3 (ลอก label ของภาพ train ที่คล้ายที่สุด 3 ภาพ — baseline ที่ไม่ใช้ VLM ตัวที่ดีที่สุด)
    E1_best               E1 ของโมเดลหลัก open-weight (E1_selection.json): Z ที่ L2 nDCG@5 สูงสุดใน E1_summary.csv
    final                 configs/final/<โมเดลหลัก>.yaml (ค่าตั้งสุดท้ายจาก 07_E4)
    final:<model>         configs/final/<model>.yaml
    ชื่ออื่น              ใช้ตรงๆ เป็นชื่อผล
    """
    R = Path(results)
    if main_model is None and (R / "E1_selection.json").exists():
        main_model = json.loads((R / "E1_selection.json").read_text(encoding="utf-8"))["main_models"]["open_weight"]["model"]
    out = {}
    for n in names:
        if n in ("B0", "B1", "B1_groupmean", "B_random"):
            out[n] = n
        elif n == "B_knn":
            out[n] = "E2_knn_k3"
        elif n == "E1_best":
            if main_model is None:
                raise SystemExit("E1_best: ไม่รู้โมเดลหลัก (ไม่มี results/E1_selection.json) — ระบุ main_model")
            s = pd.read_csv(R / "E1_summary.csv")
            s = s[s.method.astype(str).str.match(rf"^E1_Z\d_{main_model}$")]
            if s.empty:
                raise SystemExit(f"E1_best: ไม่พบผล E1 ของ {main_model} ใน E1_summary.csv")
            out[n] = str(s.sort_values(["L2 nDCG@5", "method"], ascending=[False, True]).method.iloc[0])
        elif n == "final" or n.startswith("final:"):
            m = main_model if n == "final" else n.split(":", 1)[1]
            p = Path(final_dir) / f"{m}.yaml"
            if not p.exists():
                raise SystemExit(f"{n}: ไม่พบ {p} — ทำ 07_E4 ส่วน 7.3k ก่อน (หรือคืนไฟล์จาก frozen_e4 บน Drive)")
            import yaml
            out[n] = yaml.safe_load(p.read_text(encoding="utf-8"))["name"]
        else:
            out[n] = n
    if len(set(out.values())) < len(out):
        raise SystemExit(f"มีระบบซ้ำกัน: {out}")
    return out


def load_rankings(systems: dict[str, str], results: str | Path = "results") -> dict[str, dict]:
    R = Path(results) / "rankings"
    out = {}
    for label, method in systems.items():
        p = R / f"{method}.json"
        if not p.exists():
            raise SystemExit(f"{label}: ไม่พบ {p} — ยังไม่ได้รันระบบนี้บน test")
        out[label] = json.loads(p.read_text(encoding="utf-8"))
    return out


KEY_COLS = ["page", "box", "image_id", "group_id", "recs", "is_repeat", "box_type", "row_label"]


def key_sha(key: pd.DataFrame) -> str:
    """sha256 ของเฉลย (คอลัมน์ KEY_COLS) — ใช้ตรวจว่าเฉลยไม่ถูกแก้หลัง freeze"""
    return hashlib.sha256(key[KEY_COLS].to_csv(index=False).encode("utf-8")).hexdigest()


def file_sha(p: str | Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- สุ่มภาพ
def allocate(counts: dict[str, int], n: int) -> dict[str, int]:
    """แบ่ง n ตามสัดส่วนของแต่ละชั้น (largest remainder) · ไม่เกินจำนวนที่มี"""
    total = sum(counts.values())
    if n >= total:
        return dict(counts)
    quota = {k: n * v / total for k, v in counts.items()}
    alloc = {k: min(counts[k], int(math.floor(q))) for k, q in quota.items()}
    rest = n - sum(alloc.values())
    order = sorted(counts, key=lambda k: (-(quota[k] - math.floor(quota[k])), -counts[k], k))
    while rest > 0:
        progressed = False
        for k in order:
            if rest == 0:
                break
            if alloc[k] < counts[k]:
                alloc[k] += 1
                rest -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def sample_images(images: list[str], strata: dict[str, str], n: int, seed: int = 42) -> list[str]:
    """สุ่ม n ภาพแบบแบ่งชั้น (สัดส่วนตามชุดเดิม) · คืนรายการเรียงตามชื่อภาพ"""
    groups: dict[str, list[str]] = {}
    for img in sorted(images, key=natural_key):
        groups.setdefault(strata.get(img, "other"), []).append(img)
    alloc = allocate({k: len(v) for k, v in groups.items()}, n)
    rng = np.random.default_rng(seed)
    out = []
    for k in sorted(groups):
        pool = groups[k]
        take = alloc.get(k, 0)
        if take:
            out += [pool[i] for i in sorted(rng.choice(len(pool), size=take, replace=False))]
    return sorted(out, key=natural_key)


# ----------------------------------------------------------------------------------------------- pool + หน้าแบบฟอร์ม
def build_pool(rankings: dict[str, dict], images: list[str], k: int = 3) -> pd.DataFrame:
    """หนึ่งแถวต่อ (ภาพ, กลุ่ม) ที่อยู่ใน top-k ของอย่างน้อย 1 ระบบ · recs = 'ระบบ:อันดับ;...'"""
    rows = []
    for img in images:
        seen: dict[str, list[str]] = {}
        for label, rk in rankings.items():
            if img not in rk:
                raise KeyError(f"{label}: ไม่มีผลของ {img}")
            top = list(rk[img]["L2"])[:k]
            if len(top) < k:
                raise ValueError(f"{label}/{img}: อันดับ L2 มีไม่ถึง {k}")
            for r, g in enumerate(top, 1):
                seen.setdefault(g, []).append(f"{label}:{r}")
        for g, recs in seen.items():
            rows.append({"image_id": img, "group_id": g, "recs": ";".join(recs), "n_systems": len(recs)})
    return pd.DataFrame(rows)


def make_design(pool: pd.DataFrame, images: list[str], seed: int = 42, n_repeat: int = 4, min_gap: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """สลับลำดับภาพ/กล่อง + แทรกหน้าซ้ำ → (pages, key)

    pages: page, image_id, is_repeat, repeat_of (หน้าแรกของภาพนั้น)
    key:   page, box, image_id, group_id, recs, is_repeat
    หน้าซ้ำ: เลือก n_repeat ภาพแบบสุ่ม แทรกไว้หลังหน้าแรกของภาพนั้นอย่างน้อย min_gap หน้า (สลับลำดับกล่องใหม่)
    """
    rng = np.random.default_rng(seed + 1)
    order = [images[i] for i in rng.permutation(len(images))]
    seq = [(img, False) for img in order]
    n_repeat = min(n_repeat, len(images))
    if n_repeat:
        # เลือกจากภาพที่อยู่ช่วงแรกพอจะเว้นระยะได้
        cand = [img for i, img in enumerate(order) if i + min_gap < len(order)] or order
        reps = [cand[i] for i in sorted(rng.choice(len(cand), size=min(n_repeat, len(cand)), replace=False))]
        for img in reps:
            first = next(i for i, (x, r) in enumerate(seq) if x == img and not r)
            lo = min(first + min_gap + 1, len(seq))
            pos = int(rng.integers(lo, len(seq) + 1))
            seq.insert(pos, (img, True))
    pages, key = [], []
    first_page = {}
    by_img = {img: d for img, d in pool.groupby("image_id", sort=False)}
    for p, (img, rep) in enumerate(seq, 1):
        if not rep:
            first_page[img] = p
        pages.append({"page": p, "image_id": img, "is_repeat": rep})
        d = by_img[img].reset_index(drop=True)
        perm = rng.permutation(len(d))
        for b, i in enumerate(perm, 1):
            r = d.iloc[int(i)]
            key.append({"page": p, "box": b, "image_id": img, "group_id": r.group_id, "recs": r.recs, "is_repeat": rep})
    pages = pd.DataFrame(pages)
    pages["repeat_of"] = pd.array([first_page[i] if rep else None for i, rep in zip(pages.image_id, pages.is_repeat)], dtype="Int64")
    return pages, pd.DataFrame(key)


# ----------------------------------------------------------------------------------------------- ภาพหน้าแบบฟอร์ม
def _font(size: int, bold: bool = True):
    from PIL import ImageFont
    try:
        import matplotlib
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / name), size)
    except Exception:
        return ImageFont.load_default()


def _fit(im, w: int, h: int, bg=(255, 255, 255)):
    from PIL import Image
    im = im.convert("RGB")
    s = min(w / im.width, h / im.height)
    im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)
    canvas = Image.new("RGB", (w, h), bg)
    canvas.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return canvas


def render_page(dessert_path: str | Path, boxes: list[tuple[int, str | Path, str]], out: str | Path,
                width: int = 1480, cols: int = 4, dessert_h: int = 640, quality: int = 88) -> Path:
    """ภาพขนมด้านบน + กล่องเรียงเป็นตาราง มีหมายเลขใหญ่และขนาด (ตัวอักษรละติน/ตัวเลขเท่านั้น — ไม่พึ่งฟอนต์ไทย)

    boxes: [(หมายเลข, path ภาพตัวแทนกลุ่ม, ข้อความขนาด)]
    """
    from PIL import Image, ImageDraw, ImageOps
    pad, gap = 24, 18
    cw = (width - 2 * pad - (cols - 1) * gap) // cols
    img_h = int(cw * 0.82)
    cap_h = 56
    ch = img_h + cap_h
    rows = math.ceil(len(boxes) / cols)
    H = pad + dessert_h + 2 * gap + rows * ch + (rows - 1) * gap + pad
    page = Image.new("RGB", (width, H), (255, 255, 255))
    d = ImageDraw.Draw(page)
    dessert = ImageOps.exif_transpose(Image.open(dessert_path))
    page.paste(_fit(dessert, width - 2 * pad, dessert_h, bg=(245, 245, 245)), (pad, pad))
    y0 = pad + dessert_h + 2 * gap
    d.line([(pad, y0 - gap), (width - pad, y0 - gap)], fill=(200, 200, 200), width=2)
    f_num, f_cap = _font(46), _font(26, bold=False)
    for i, (num, path, cap) in enumerate(boxes):
        r, c = divmod(i, cols)
        x, y = pad + c * (cw + gap), y0 + r * (ch + gap)
        try:
            bim = ImageOps.exif_transpose(Image.open(path))
        except Exception:
            bim = Image.new("RGB", (cw, img_h), (230, 230, 230))
        page.paste(_fit(bim, cw, img_h), (x, y))
        d.rectangle([x, y, x + cw - 1, y + ch - 1], outline=(160, 160, 160), width=2)
        d.rectangle([x, y, x + 78, y + 68], fill=(31, 111, 117))
        tw = d.textlength(str(num), font=f_num)
        d.text((x + (78 - tw) / 2, y + 8), str(num), font=f_num, fill=(255, 255, 255))
        tw = d.textlength(cap, font=f_cap)
        d.text((x + (cw - tw) / 2, y + img_h + 12), cap, font=f_cap, fill=(40, 40, 40))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    page.save(out, "JPEG", quality=quality, optimize=True)
    return out


# ----------------------------------------------------------------------------------------------- Apps Script
INSTRUCTIONS = """แบบประเมินนี้ใช้ในโครงงานแนะนำกล่องบรรจุภัณฑ์จากภาพขนม

แต่ละหน้ามีภาพขนม 1 ภาพ (ด้านบน) และกล่องที่ระบบต่างๆ แนะนำ (ด้านล่าง มีหมายเลขกำกับ) — กล่องเรียงแบบสุ่ม
ไม่ได้เรียงตามความเหมาะสม และไม่ได้บอกว่ามาจากระบบใด

ให้คะแนนกล่องแต่ละใบว่าเหมาะกับการใส่ขนมในภาพสำหรับขายให้ลูกค้าแค่ไหน:
  2 = {s2}
  1 = {s1}
  0 = {s0}

ขนาดกล่อง (กว้าง × ยาว × สูง ซม.) มาจากข้อมูลสินค้า ค่าที่สามบางรายการเป็นความหนาของกล่องแบนตอนพับ ไม่ใช่ความสูงที่ใส่ขนมได้
ให้ตัดสินตามความรู้ของท่านเป็นหลัก — ตอบแยกกันแต่ละคน ไม่ปรึกษากัน ไม่มีคำตอบถูกผิด
ใช้เวลาประมาณ {minutes} นาที ({n_pages} หน้า) · บันทึกและทำต่อภายหลังได้ถ้าเข้าระบบ Google ไว้
"""


def instructions_text(n_pages: int, n_items: int) -> str:
    minutes = int(round((n_items * 5 + n_pages * 15) / 60 / 5.0) * 5) or 5
    return INSTRUCTIONS.format(s2=SCALE_HELP[2], s1=SCALE_HELP[1], s0=SCALE_HELP[0], minutes=minutes, n_pages=n_pages)


def build_form_gs(pages_meta: list[dict], folder_name: str, title: str, description: str) -> str:
    """Apps Script: สร้าง Google Form จากภาพในโฟลเดอร์ Drive ชื่อ folder_name (ค้นด้วยชื่อ จึงต้องไม่ซ้ำ)

    pages_meta: [{"page": 1, "file": "page_01.jpg", "rows": [...], "title": "..."}]
    """
    payload = json.dumps({"folder": folder_name, "title": title, "description": description, "columns": COLUMNS,
                          "rater_q": RATER_Q, "exp_q": EXP_Q, "pages": pages_meta}, ensure_ascii=False, indent=1)
    return """/**
 * สร้าง Google Form สำหรับประเมินแบบ blind (สร้างโดย src/blind/make_form.py — อย่าแก้ข้อมูลใน DATA)
 * วิธีใช้: script.google.com → New project → วางทั้งไฟล์ → เลือกฟังก์ชัน buildForm → Run → อนุญาตสิทธิ์
 * ลิงก์แบบฟอร์ม (แก้ไข / ส่งผู้ประเมิน) อยู่ใน Execution log
 * ถ้าเกินเวลา 6 นาที: รันซ้ำได้ — สคริปต์จะสร้างฟอร์มใหม่ทั้งหมด (ลบฟอร์มที่ไม่สมบูรณ์ทิ้งใน Drive)
 */
const DATA = """ + payload + """;

function buildForm() {
  const it = DriveApp.getFoldersByName(DATA.folder);
  if (!it.hasNext()) throw new Error('ไม่พบโฟลเดอร์ ' + DATA.folder + ' ใน Drive');
  const folder = it.next();
  if (it.hasNext()) throw new Error('มีโฟลเดอร์ชื่อ ' + DATA.folder + ' มากกว่า 1 โฟลเดอร์');
  const form = FormApp.create(DATA.title);
  form.setDescription(DATA.description)
      .setProgressBar(true)
      .setShuffleQuestions(false)
      .setAllowResponseEdits(false)
      .setLimitOneResponsePerUser(false);
  form.addTextItem().setTitle(DATA.rater_q).setHelpText('รหัสที่ทีมแจ้งให้ (เช่น E1) — ไม่ต้องใส่ชื่อ').setRequired(true);
  form.addTextItem().setTitle(DATA.exp_q).setRequired(false);
  DATA.pages.forEach(function (p) {
    form.addPageBreakItem().setTitle('หน้า ' + p.page + ' / ' + DATA.pages.length);
    const files = folder.getFilesByName(p.file);
    if (!files.hasNext()) throw new Error('ไม่พบไฟล์ ' + p.file);
    form.addImageItem().setImage(files.next().getBlob()).setWidth(740);
    form.addGridItem().setTitle(p.title).setRows(p.rows).setColumns(DATA.columns).setRequired(true);
  });
  form.addPageBreakItem().setTitle('เสร็จแล้ว');
  form.addParagraphTextItem().setTitle('ความเห็นเพิ่มเติม (ไม่บังคับ)').setRequired(false);
  Logger.log('แก้ไขฟอร์ม: ' + form.getEditUrl());
  Logger.log('ลิงก์สำหรับผู้ประเมิน: ' + form.getPublishedUrl());
}
"""


# ----------------------------------------------------------------------------------------------- ประกอบทั้งหมด
def blind_dirs(processed: str | Path, tag: str) -> dict[str, Path]:
    root = Path(processed) / "blind" / tag
    return {"root": root, "form": root / f"blindform_{tag}", "key": root / "key", "responses": root / "responses"}


def create(data, systems: dict[str, str], tag: str = "v1", n: int = 40, k: int = 3, seed: int = 42, n_repeat: int = 4,
           results: str | Path = "results", render: bool = True, force: bool = False, cols: int = 4) -> dict:
    """สร้าง (หรือตรวจ) ชุดประเมิน · ถ้ามี design.json แล้ว: สร้างใหม่ในหน่วยความจำแล้วต้องได้ key เดิมทุกตัว ไม่เขียนทับ"""
    D = blind_dirs(data.paths["processed"], tag)
    tags = pd.read_csv(data.paths["processed"] / "dessert_tags.csv")
    strata = dict(zip(tags.image_id, tags.dessert_type))
    images = sample_images(data.test_images, strata, n, seed)
    rankings = load_rankings(systems, results)
    pool = build_pool(rankings, images, k)
    pages, key = make_design(pool, images, seed, n_repeat)
    g = data.groups.set_index("group_id")
    key = key.join(g[["box_type", "W", "L", "H", "size_flag", "rep_image"]], on="group_id")
    if key.rep_image.isna().any():
        raise SystemExit(f"กลุ่มไม่มีภาพตัวแทน: {key[key.rep_image.isna()].group_id.unique()[:5]}")
    key["row_label"] = [row_label(b, t, size_text_th(W, L, H, f)) for b, t, W, L, H, f in
                        zip(key.box, key.box_type, key.W, key.L, key.H, key.size_flag)]
    key_csv = key[KEY_COLS]
    sha = key_sha(key_csv)
    design_p = D["key"] / "design.json"
    if design_p.exists() and not force:
        old = json.loads(design_p.read_text(encoding="utf-8"))
        if old["key_sha256"] != sha:
            raise SystemExit("design.json มีอยู่แล้วแต่สร้างใหม่ได้ key ไม่ตรง (ระบบ/ผลอันดับ/ภาพเปลี่ยน?) — "
                             "ห้ามเปลี่ยนหลังส่งแบบฟอร์ม · ถ้ายังไม่ได้ส่งจริงให้ใช้ TAG ใหม่ หรือ force=True")
        state = "ใช้ design เดิม (ตรวจแล้วตรงกัน)"
    else:
        state = "สร้างใหม่"
    D["key"].mkdir(parents=True, exist_ok=True)
    D["form"].mkdir(parents=True, exist_ok=True)
    D["responses"].mkdir(parents=True, exist_ok=True)
    key_csv.to_csv(D["key"] / "key.csv", index=False)
    pages.to_csv(D["key"] / "pages.csv", index=False)
    pool.to_csv(D["key"] / "pool.csv", index=False)

    pages_meta, n_items = [], 0
    for p in pages.itertuples(index=False):
        kk = key[key.page == p.page].sort_values("box")
        fname = f"page_{p.page:02d}.jpg"
        if render and (state == "สร้างใหม่" or not (D["form"] / fname).exists()):
            boxes = [(int(r.box), r.rep_image, size_text_en(r.W, r.L, r.H, r.size_flag)) for r in kk.itertuples(index=False)]
            render_page(data.paths["bakery_dir"] / p.image_id, boxes, D["form"] / fname, cols=cols)
        pages_meta.append({"page": int(p.page), "file": fname, "title": grid_title(int(p.page)), "rows": kk.row_label.tolist()})
        n_items += len(kk)
    title = f"ประเมินกล่องบรรจุภัณฑ์สำหรับขนม ({tag})"
    desc = instructions_text(len(pages), n_items)
    (D["form"] / "build_form.gs").write_text(build_form_gs(pages_meta, D["form"].name, title, desc), encoding="utf-8")
    (D["form"] / "form_pages.json").write_text(json.dumps(pages_meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (D["form"] / "instructions_th.txt").write_text(desc, encoding="utf-8")
    template = key_csv[["page", "box"]].assign(rater="", rating="")
    template[["rater", "page", "box", "rating"]].to_csv(D["form"] / "rating_sheet_template.csv", index=False)

    design = {
        "tag": tag, "seed": seed, "n_images": len(images), "k": k, "n_repeat": int(pages.is_repeat.sum()),
        "systems": systems, "images": images, "n_pages": len(pages), "n_items": n_items,
        "n_items_unique": int((~key.is_repeat).sum()), "key_sha256": sha,
        "rankings_sha256": {lab: file_sha(Path(results) / "rankings" / f"{m}.json") for lab, m in systems.items()},
        "scale": SCALE, "columns": COLUMNS, "form_folder": D["form"].name,
    }
    if state == "สร้างใหม่":
        design["created_at"] = datetime.now().isoformat(timespec="seconds")
        design_p.write_text(json.dumps(design, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        design = json.loads(design_p.read_text(encoding="utf-8"))
    design["state"] = state
    design["dirs"] = {k_: str(v) for k_, v in D.items()}
    return design


def workload(rankings: dict[str, dict], images: list[str], k: int = 3) -> dict:
    pool = build_pool(rankings, images, k)
    per = pool.groupby("image_id").size()
    return {"images": len(images), "boxes_per_image_mean": float(per.mean()), "boxes_per_image_max": int(per.max()),
            "ratings": int(len(pool)), "overlap_share": float(1 - len(pool) / (len(images) * k * len(rankings)))}


# ----------------------------------------------------------------------------------------------- จำลองคำตอบ (ทดสอบไปป์ไลน์เท่านั้น)
def simulate_responses(key: pd.DataFrame, gt2: dict, n_raters: int = 3, seed: int = 0, noise: float = 0.6,
                       rater_bias: float = 0.3) -> pd.DataFrame:
    """CSV รูปแบบเดียวกับที่ export จาก Google Form — คะแนนจำลองจาก r ของ ground truth + noise
    **ใช้ทดสอบโค้ดวิเคราะห์เท่านั้น ห้ามใช้เป็นผล**"""
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_raters):
        bias = rng.normal(0, rater_bias)
        row = {"Timestamp": f"2026/12/{10 + j} 10:00:00", RATER_Q: f"SIM{j + 1}", EXP_Q: str(3 + j)}
        for r in key.itertuples(index=False):
            latent = 2.2 * gt2.get(r.image_id, {}).get(r.group_id, 0.0) + bias + rng.normal(0, noise)
            v = int(np.clip(np.round(latent), 0, 2))
            row[f"{grid_title(int(r.page))} [{r.row_label}]"] = COLUMNS[v]
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None):
    from ..evaluation import load_eval_data
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--systems", nargs="+", default=["B1", "B_knn", "E1_best", "final"])
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args(argv)
    data = load_eval_data(a.config)
    systems = resolve_systems(a.systems, data.cfg.get("paths", {}).get("results", "results"))
    d = create(data, systems, a.tag, a.n, a.k, a.seed, a.repeat)
    print(json.dumps({k: d[k] for k in ("state", "systems", "n_pages", "n_items", "dirs")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
