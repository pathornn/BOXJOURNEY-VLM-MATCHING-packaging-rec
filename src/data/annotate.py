"""เครื่องมือเลเบลด้วยคนใน Colab (ipywidgets): tag ชนิดขนม, ขนาดขนม, ภาพตัวแทนกลุ่มกล่อง

ใช้ใน notebook:
    from src.data.annotate import annotate_tags, annotate_sizes, annotate_reps
    annotate_tags(annotator="a")          # คนที่ 1   -> annotations/tags_a.csv
    annotate_tags(annotator="b")          # คนที่ 2   -> annotations/tags_b.csv
    annotate_tags(annotator="c", only="data/processed/annotations/tags_to_adjudicate.csv")  # คนที่ 3 ตัดสิน
    annotate_sizes(annotator="a")         # -> annotations/sizes_a.csv
    annotate_reps(annotator="ab")         # -> annotations/rep_choices.csv

ทุกเครื่องมือบันทึกลง Drive ทันทีหลังกดแต่ละครั้ง และเปิดใหม่จะทำต่อจากภาพที่ยังไม่ได้ทำ
ผู้เลเบลแต่ละคนควรทำแยก session และไม่ดูไฟล์ของอีกคน
"""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .common import data_cfg, ensure_dirs, get_paths, load_cfg, natural_key

# ---------------------------------------------------------------- storage (ทดสอบได้โดยไม่ต้องมี widget)


class CsvStore:
    """เก็บคำตอบเป็น CSV หนึ่งแถวต่อ key เขียนทับทั้งไฟล์ทุกครั้ง (ไฟล์เล็ก ปลอดภัยกว่าการ append เมื่อ session หลุด)"""

    def __init__(self, path: Path, key: str, columns: list[str]):
        self.path, self.key, self.columns = Path(path), key, columns
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            df = pd.read_csv(self.path, dtype=str).fillna("")
            self.rows = {r[key]: {c: r.get(c, "") for c in columns} for _, r in df.iterrows()}
        else:
            self.rows = {}

    def done(self) -> set[str]:
        return set(self.rows)

    def get(self, k: str) -> dict | None:
        return self.rows.get(k)

    def put(self, k: str, **values) -> None:
        row = {c: "" for c in self.columns}
        row.update({self.key: k, **{c: ("" if v is None else v) for c, v in values.items()}})
        row["saved_at"] = datetime.now().isoformat(timespec="seconds")
        self.rows[k] = row
        tmp = self.path.with_suffix(".tmp")
        pd.DataFrame(list(self.rows.values()), columns=self.columns).to_csv(tmp, index=False)
        tmp.replace(self.path)


def _ctx(config: str):
    cfg = load_cfg(config)
    paths = get_paths(cfg)
    ensure_dirs(paths)
    return cfg, paths, data_cfg(cfg)


def _image_ids(paths, only: str | None) -> list[str]:
    meta = pd.read_csv(paths["processed"] / "images_meta.csv")
    ids = sorted(meta.image_id, key=natural_key)
    if only:
        keep = set(pd.read_csv(only, dtype=str).image_id)
        ids = [i for i in ids if i in keep]
    return ids


def _png_bytes(path: Path, size: int) -> bytes:
    with Image.open(path) as im:
        im = im.convert("RGB")
        scale = size / max(im.size)
        im = im.resize((max(1, round(im.width * scale)), max(1, round(im.height * scale))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()


def _contact_sheet(paths_list: list[str], cell: int = 180, cols: int = 4, highlight: int | None = None) -> bytes:
    rows = (len(paths_list) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, max(1, rows) * cell), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    for i, p in enumerate(paths_list):
        x, y = (i % cols) * cell, (i // cols) * cell
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                im.thumbnail((cell - 8, cell - 8))
                sheet.paste(im, (x + (cell - im.width) // 2, y + (cell - im.height) // 2))
        except Exception:  # noqa: BLE001
            draw.text((x + 10, y + cell // 2), "เปิดไม่ได้", fill="red")
        if highlight == i:
            draw.rectangle([x + 1, y + 1, x + cell - 2, y + cell - 2], outline="#e8590c", width=5)
        draw.rectangle([x, y, x + 40, y + 34], fill="black")
        draw.text((x + 6, y + 2), str(i + 1), fill="white", font=font)
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- 1.2 tag ชนิดขนม


def annotate_tags(annotator: str, only: str | None = None, config: str = "config.yaml", img_px: int = 320):
    import ipywidgets as w
    from IPython.display import display

    cfg, paths, dcfg = _ctx(config)
    cats = dcfg["dessert_categories"]
    cats = cats if isinstance(cats, dict) else {c: c for c in cats}
    ids = _image_ids(paths, only)
    store = CsvStore(paths["annotations"] / f"tags_{annotator}.csv", "image_id", ["image_id", "dessert_type", "note", "saved_at"])
    state = {"i": next((k for k, x in enumerate(ids) if x not in store.done()), 0)}

    img = w.Image(format="png", width=img_px)
    title, progress = w.HTML(), w.HTML()
    note = w.Text(placeholder="หมายเหตุ (ถ้ามี) เช่น มีหลายชนิดในภาพ", layout=w.Layout(width="420px"))
    buttons = [w.Button(description=f"{th} ({code})", layout=w.Layout(width="150px")) for code, th in cats.items()]
    prev_b, next_b = w.Button(description="◀ ก่อนหน้า"), w.Button(description="ถัดไป ▶")

    def render():
        i = state["i"]
        if i >= len(ids):
            title.value = f"<b>ครบ {len(ids)} ภาพแล้ว</b> — ไฟล์: {store.path}"
            return
        x = ids[i]
        img.value = _png_bytes(paths["bakery_dir"] / x, img_px)
        cur = store.get(x)
        title.value = f"<b>{x}</b> ({i + 1}/{len(ids)})" + (f" · เลือกไว้: <b>{cats.get(cur['dessert_type'], cur['dessert_type'])}</b>" if cur else "")
        note.value = (cur or {}).get("note", "") if cur else ""
        progress.value = f"ผู้ติด tag: <b>{annotator}</b> · ทำแล้ว {len(store.done() & set(ids))}/{len(ids)}"
        for b, code in zip(buttons, cats):
            b.button_style = "success" if cur and cur["dessert_type"] == code else ""

    def choose(code):
        def _f(_):
            if state["i"] < len(ids):
                store.put(ids[state["i"]], dessert_type=code, note=note.value)
                state["i"] += 1
                render()
        return _f

    for b, code in zip(buttons, cats):
        b.on_click(choose(code))
    prev_b.on_click(lambda _: (state.__setitem__("i", max(0, state["i"] - 1)), render()))
    next_b.on_click(lambda _: (state.__setitem__("i", min(len(ids), state["i"] + 1)), render()))
    render()
    display(w.VBox([progress, title, img, note, w.GridBox(buttons, layout=w.Layout(grid_template_columns="repeat(4, 160px)")),
                    w.HBox([prev_b, next_b])]))


# ---------------------------------------------------------------- 1.6 ขนาดขนม


def annotate_sizes(annotator: str, only: str | None = None, config: str = "config.yaml", img_px: int = 320):
    import ipywidgets as w
    from IPython.display import display

    cfg, paths, dcfg = _ctx(config)
    ids = _image_ids(paths, only)
    store = CsvStore(paths["annotations"] / f"sizes_{annotator}.csv", "image_id", ["image_id", "W", "L", "H", "note", "saved_at"])
    tags = {}
    tp = paths["processed"] / "dessert_tags.csv"
    if tp.exists():
        tags = pd.read_csv(tp, dtype=str).set_index("image_id")["dessert_type"].dropna().to_dict()
    ref = None
    rp = paths["processed"] / "dessert_size_reference.csv"
    if rp.exists():
        ref = pd.read_csv(rp).set_index("code")
    state = {"i": next((k for k, x in enumerate(ids) if x not in store.done()), 0)}

    img, title, hint, msg = w.Image(format="png", width=img_px), w.HTML(), w.HTML(), w.HTML()
    boxes = {c: w.BoundedFloatText(description=f"{c} (ซม.)", min=0, max=200, step=0.5, layout=w.Layout(width="200px"))
             for c in ("W", "L", "H")}
    note = w.Text(placeholder="หมายเหตุ เช่น อ้างอิงจากช้อนในภาพ", layout=w.Layout(width="420px"))
    save_b, prev_b, next_b = w.Button(description="บันทึก + ถัดไป", button_style="primary"), w.Button(description="◀"), w.Button(description="▶")

    def render():
        i = state["i"]
        if i >= len(ids):
            title.value = f"<b>ครบ {len(ids)} ภาพแล้ว</b> — ไฟล์: {store.path}"
            return
        x = ids[i]
        img.value = _png_bytes(paths["bakery_dir"] / x, img_px)
        cur = store.get(x) or {}
        for c, b in boxes.items():
            try:
                b.value = float(cur.get(c) or 0)
            except ValueError:
                b.value = 0
        note.value = cur.get("note", "")
        t = tags.get(x, "")
        h = f"ชนิดขนม: <b>{t or '-'}</b>"
        if ref is not None and t in ref.index:
            r = ref.loc[t]
            h += f" · ขนาดอ้างอิง: กว้าง {r.W_min_cm}–{r.W_max_cm} ซม., สูง {r.H_min_cm}–{r.H_max_cm} ซม. {r.note if isinstance(r.note, str) else ''}"
        hint.value = h + "<br>W = ด้านกว้าง, L = ด้านยาว (W ≤ L), H = ความสูง · ภาพมีหลายชิ้นให้ประมาณขนาดรวมที่ต้องใส่กล่อง"
        title.value = f"<b>{x}</b> ({i + 1}/{len(ids)}) · ผู้ประมาณ <b>{annotator}</b> · ทำแล้ว {len(store.done() & set(ids))}/{len(ids)}"
        msg.value = ""

    def save(_):
        vals = {c: b.value for c, b in boxes.items()}
        if min(vals.values()) <= 0:
            msg.value = "<span style='color:red'>กรอกให้ครบทั้ง 3 ด้าน (มากกว่า 0)</span>"
            return
        W, L = sorted([vals["W"], vals["L"]])
        store.put(ids[state["i"]], W=W, L=L, H=vals["H"], note=note.value)
        state["i"] += 1
        render()

    save_b.on_click(save)
    prev_b.on_click(lambda _: (state.__setitem__("i", max(0, state["i"] - 1)), render()))
    next_b.on_click(lambda _: (state.__setitem__("i", min(len(ids), state["i"] + 1)), render()))
    render()
    display(w.VBox([title, img, hint, w.HBox(list(boxes.values())), note, w.HBox([prev_b, save_b, next_b]), msg]))


# ---------------------------------------------------------------- 1.3 ภาพตัวแทนกลุ่มกล่อง


def annotate_reps(annotator: str = "ab", config: str = "config.yaml", max_candidates: int = 12, only_unreviewed: bool = True):
    """แสดงภาพของทุก SKU ในกลุ่ม (สูงสุด 12 ภาพ) กรอบส้ม = ตัวเลือกอัตโนมัติ กดเลขภาพที่เห็นตัวกล่องชัดที่สุด"""
    import ipywidgets as w
    from IPython.display import display

    cfg, paths, dcfg = _ctx(config)
    groups = pd.read_csv(paths["processed"] / "catalog_groups.csv")
    groups = groups[groups.has_image].reset_index(drop=True)
    skus = pd.read_csv(paths["processed"] / "catalog_skus.csv", dtype={"sku": str})
    store = CsvStore(paths["annotations"] / "rep_choices.csv", "group_id", ["group_id", "rep_image", "chosen_by", "note", "saved_at"])
    gids = [g for g in groups.group_id if not (only_unreviewed and g in store.done())] or list(groups.group_id)
    state = {"i": 0}

    def candidates(row) -> list[str]:
        out = [row.rep_image_auto] if isinstance(row.rep_image_auto, str) and row.rep_image_auto else []
        for s in row.skus.split(";"):
            d = paths["packaging_dir"] / row.box_type / row["size"] / s
            if d.exists():
                out += [str(p) for p in sorted(d.glob("*"), key=lambda p: natural_key(p.name))]
        seen, uniq = set(), []
        for p in out:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        return uniq[:max_candidates]

    sheet, title = w.Image(format="png"), w.HTML()
    note = w.Text(placeholder="หมายเหตุ (ถ้ามี)", layout=w.Layout(width="420px"))
    num_box = w.HBox()
    prev_b, next_b = w.Button(description="◀"), w.Button(description="▶ (ข้าม)")
    keep_b = w.Button(description="ใช้ตัวเลือกอัตโนมัติ (กรอบส้ม)", button_style="warning", layout=w.Layout(width="260px"))

    def render():
        if state["i"] >= len(gids):
            title.value = f"<b>ครบแล้ว</b> — {len(store.done())} กลุ่ม · ไฟล์: {store.path}"
            num_box.children = ()
            return
        row = groups.set_index("group_id").loc[gids[state["i"]]].copy()
        row["group_id"] = gids[state["i"]]
        cands = candidates(row)
        cur = store.get(row.group_id)
        hi = cands.index(cur["rep_image"]) if cur and cur["rep_image"] in cands else (0 if cands else None)
        sheet.value = _contact_sheet(cands, highlight=hi)
        title.value = (f"<b>{row.group_id}</b> · {row.box_type} · {row['size']} ซม. · {row.n_skus} SKU "
                       f"({state['i'] + 1}/{len(gids)}) · เลือกแล้วทั้งหมด {len(store.done())}/{len(groups)}")
        btns = []
        for k, p in enumerate(cands):
            b = w.Button(description=str(k + 1), layout=w.Layout(width="48px"))
            b.on_click(lambda _, p=p: pick(row.group_id, p))
            btns.append(b)
        num_box.children = tuple(btns)
        state["auto"] = cands[0] if cands else ""
        state["gid"] = row.group_id

    def pick(gid, p):
        store.put(gid, rep_image=p, chosen_by=annotator, note=note.value)
        note.value = ""
        state["i"] += 1
        render()

    keep_b.on_click(lambda _: pick(state["gid"], state["auto"]) if state.get("auto") else None)
    prev_b.on_click(lambda _: (state.__setitem__("i", max(0, state["i"] - 1)), render()))
    next_b.on_click(lambda _: (state.__setitem__("i", min(len(gids), state["i"] + 1)), render()))
    render()
    display(w.VBox([title, sheet, w.HTML("กดเลขภาพที่เห็นตัวกล่องชัดที่สุด (ไม่มีขนม/พร็อพบังมาก ไม่ใช่โลโก้หรือภาพกลาง)"),
                    num_box, w.HBox([keep_b, prev_b, next_b]), note]))
