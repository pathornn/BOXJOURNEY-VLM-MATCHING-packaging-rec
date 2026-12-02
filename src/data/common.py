"""ค่าคงที่และฟังก์ชันที่ใช้ร่วมกันในเฟส 1"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

DEFAULT_TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]
TYPE_ABBR = {"CakeBox": "CK", "FlatPastryBox": "FP", "SnackBox": "SN", "CookieBagBox": "CB"}

# รหัสชนิดขนม (ใช้ใน CSV) -> ชื่อไทย (ใช้แสดงผล)
DEFAULT_DESSERT_CATEGORIES = {
    "cake": "เค้กก้อน",
    "cupcake": "คัพเค้ก",
    "cookie": "คุกกี้",
    "donut": "โดนัท",
    "bread": "ขนมปัง",
    "macaron": "มาการอง",
    "pie_tart": "พาย/ทาร์ต",
    "pastry_bun": "ขนมเปี๊ยะ",
    "luk_chup": "ลูกชุบ",
    "cream_puff": "ชูครีม",
    "brownie": "บราวนี่",
    "other": "อื่นๆ",
}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def load_cfg(path: str | Path = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_cfg(cfg: dict) -> dict:
    """ค่าตั้งของเฟส 1 พร้อมค่า default ถ้า config.yaml ยังไม่มี section data"""
    d = dict(cfg.get("data") or {})
    d.setdefault("box_types", DEFAULT_TYPES)
    d.setdefault("dessert_categories", DEFAULT_DESSERT_CATEGORIES)
    d.setdefault("positive_threshold", 0.5)
    d.setdefault("dev_size", 30)
    d.setdefault("dev_min_labelers", 2)
    d.setdefault("n_folds", 5)
    d.setdefault("size_noise", 0.2)
    d.setdefault("annotators", ["a", "b"])
    return d


def get_paths(cfg: dict) -> dict[str, Path]:
    p = cfg.get("paths", {})
    raw = Path(p.get("raw", "data/raw"))
    processed = Path(p.get("processed", "data/processed"))
    return {
        "raw": raw,
        "processed": processed,
        "annotations": processed / "annotations",
        "inventory": processed / "inventory",
        "figures": Path(p.get("figures", "figures")),
        "bakery_dir": raw / "images" / "bakery",
        "packaging_dir": raw / "images" / "packaging",
        "user_state": raw / "user_state.json",
        "labeled_df": raw / "labeled_df.csv",
        "package_structure": raw / "package_structure.json",
        "packaging_data": raw / "packaging_data.json",
    }


def ensure_dirs(paths: dict[str, Path]) -> None:
    for k in ("processed", "annotations", "inventory", "figures"):
        paths[k].mkdir(parents=True, exist_ok=True)


_SIZE_RE = re.compile(r"^\s*([\d.]+)\s*x\s*([\d.]+)\s*x\s*([\d.]+)\s*$", re.I)


def parse_size(size: str) -> tuple[float, float, float] | None:
    """'40.00x21.50x3.00' -> (40.0, 21.5, 3.0); รูปแบบผิดคืน None"""
    m = _SIZE_RE.match(str(size))
    if not m:
        return None
    try:
        return tuple(float(x) for x in m.groups())  # type: ignore[return-value]
    except ValueError:
        return None


def size_flag(dims: tuple[float, float, float] | None) -> str:
    """ติดธงขนาดที่น่าสงสัย: invalid = ใช้ไม่ได้, check = ควรตรวจด้วยตา, '' = ปกติ"""
    if dims is None:
        return "invalid"
    if min(dims) <= 0:
        return "invalid"
    if len(set(dims)) == 1 and dims[0] <= 1.0:
        return "invalid"          # เช่น 1 x 1 x 1 (ค่า placeholder)
    a, b, c = sorted(dims)
    if c / b >= 6:
        return "check"            # ด้านหนึ่งยาวกว่าด้านอื่นมาก เช่น 25.50x3.20x4.00 (อาจพิมพ์ 32.0 ผิดเป็น 3.20)
    return ""                     # กล่องแบน (ด้านหนึ่งบางมาก) ถือว่าปกติ


def key_to_image_id(key: str) -> str:
    """key ใน user_state.json ('bakery_47__dot__jpg') -> ชื่อไฟล์ ('bakery_47.jpg')"""
    return key.replace("__dot__", ".")


def natural_key(name: str):
    """เรียง bakery_2 ก่อน bakery_10"""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(name))]


def md5_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
