"""unit test ของ E3 segmentation (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_e3.py -v"""
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from src import e3_tools as E3
from src.baselines.siglip import emb_files
from src.pipeline import Pipeline, config_hash, emb_variants, resolve_config, seg_settings
from src.segmentation.masks import clean_mask, composite, decide, seg_kind_cfg
from src.segmentation.run import segment_set
from src.segmentation.store import SegStore, manifest_sha

TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]
BASE = {"pipeline": {"tau": 0.7, "K": 16, "top_n": 10, "permutations": 3}}


# ---------------------------------------------------------------- mask / composite


def test_clean_mask_and_decide():
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True                     # วัตถุหลัก 25%
    m[90:92, 90:92] = True                     # จุดเล็ก 0.04% -> ตัดทิ้ง
    m[30:35, 30:35] = False                    # รูในวัตถุ
    c = clean_mask(m, min_component=0.01, fill_holes=False)
    assert not c[90, 90] and not c[32, 32] and c[20, 20]
    assert clean_mask(m, 0.01, fill_holes=True)[32, 32]
    assert decide(c, 2, 0.02) == "ok"
    assert decide(np.zeros_like(c), 0, 0.02) == "fallback_empty"
    tiny = np.zeros((100, 100), bool)
    tiny[0:5, 0:5] = True
    assert decide(tiny, 1, 0.02) == "fallback_small"
    all_small = np.zeros((100, 100), bool)
    all_small[0:2, 0:2] = True
    assert clean_mask(all_small, 0.5).sum() == 4           # ทุกชิ้นเล็กเกิน -> เก็บชิ้นใหญ่สุดไว้ให้ min_area ตัดสิน


def test_composite_white_background_same_size():
    img = Image.new("RGB", (40, 30), (10, 200, 30))
    m = np.zeros((30, 40), bool)
    m[5:25, 10:30] = True
    out = composite(img, m, feather=0)
    assert out.size == (40, 30)
    a = np.asarray(out)
    assert tuple(a[0, 0]) == (255, 255, 255) and tuple(a[15, 20]) == (10, 200, 30)
    assert composite(img, m, feather=0, crop=True, margin=0).size == (20, 20)
    with pytest.raises(ValueError):
        composite(img, np.ones((10, 10), bool))


def test_seg_kind_cfg_merges_and_validates():
    k = seg_kind_cfg({"segmentation": {"box": {"method": "sam3"}, "sam3": {"threshold": 0.4}}}, "box")
    assert k["method"] == "sam3" and k["model"]["threshold"] == 0.4 and k["model"]["prompts"] == ["box", "paper bag"]
    assert k["fill_holes"] is True and k["fallback"]["min_area"] == 0.02
    d = seg_kind_cfg({}, "dessert")
    assert d["method"] == "sam3" and d["model"]["prompts"] == ["dessert", "food"]
    with pytest.raises(ValueError):
        seg_kind_cfg({}, "dessert", "grabcut")
    with pytest.raises(ValueError):
        seg_kind_cfg({}, "plate")


# ---------------------------------------------------------------- segment_set / SegStore


class _FakeSeg:
    """ตัดสี่เหลี่ยมกลางภาพ ยกเว้นภาพชื่อ empty* (ไม่พบวัตถุ)"""

    def __init__(self):
        self.calls = 0

    def mask(self, img):
        self.calls += 1
        m = np.zeros((img.height, img.width), bool)
        if getattr(img, "_empty", False) or img.getpixel((0, 0)) == (0, 0, 0):
            return m, {"n_inst": 0, "score_max": 0.0}
        m[img.height // 4: 3 * img.height // 4, img.width // 4: 3 * img.width // 4] = True
        return m, {"n_inst": 1, "score_max": 0.9}


def _items(tmp_path, n=4):
    items = []
    for i in range(n):
        p = tmp_path / "raw" / f"bakery_{i}.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 48), (0, 0, 0) if i == 0 else (120, 80 + i, 40)).save(p)
        items.append((p.name, str(p), f"bakery_{i}.png"))
    return items


def test_segment_set_resume_fallback_and_manifest(tmp_path):
    items, seg = _items(tmp_path), _FakeSeg()
    k = seg_kind_cfg({}, "dessert", "sam3")
    root = tmp_path / "seg" / "dessert" / "sam3"
    part = segment_set(items, seg, k, root, limit=2, verbose=False)
    assert len(part) == 2 and not (root / "manifest.csv").exists() and seg.calls == 2
    df = segment_set(items, seg, k, root, verbose=False)                      # ทำต่อ: เรียกเฉพาะที่เหลือ
    assert seg.calls == 4 and len(df) == 4 and (root / "manifest.csv").exists()
    st = SegStore(root)
    assert st.kind == "dessert" and st.method == "sam3"
    assert not st.ok("bakery_0.jpg") and st.path("bakery_0.jpg", "RAW") == "RAW"           # fallback -> ภาพดิบ
    assert st.ok("bakery_1.jpg") and st.path("bakery_1.jpg").endswith("bakery_1.png") and Path(st.path("bakery_1.jpg")).exists()
    assert st.summary()["fallback"] == 1
    sha = manifest_sha(root)
    segment_set(items, seg, k, root, verbose=False)                           # ครบแล้ว: ไม่เรียกใหม่ และ manifest เหมือนเดิม
    assert seg.calls == 4 and manifest_sha(root) == sha
    k2 = seg_kind_cfg({"segmentation": {"sam3": {"threshold": 0.3}}}, "dessert", "sam3")
    with pytest.raises(SystemExit):                                           # ค่าตั้งเปลี่ยน -> ต้อง overwrite
        segment_set(items, seg, k2, root, verbose=False)
    segment_set(items, seg, k2, root, overwrite=True, verbose=False)
    assert seg.calls == 8
    with pytest.raises(KeyError):
        st.path("not_in_manifest.jpg")


# ---------------------------------------------------------------- config


def _seg_base(tmp_path):
    return {**BASE, "paths": {"processed": str(tmp_path / "processed")},
            "segmentation": {"dessert": {"method": "sam3"}, "box": {"method": "sam3"}}}


def test_resolve_config_segmentation(tmp_path):
    b = _seg_base(tmp_path)
    off = resolve_config({"name": "x", "stage3": {"enabled": False}}, b)
    assert off["segmentation"] == {"dessert": False, "box": False} and seg_settings(off) is None
    explicit_off = resolve_config({"name": "x", "stage3": {"enabled": False}, "segmentation": {"dessert": False, "box": False}}, b)
    assert config_hash(off) == config_hash(explicit_off)                      # R ของ E3 = config ฐานเดิม
    on = resolve_config({"name": "x", "stage3": {"enabled": False}, "segmentation": {"dessert": True}}, b)
    assert on["segmentation"] == {"dessert": True, "box": False, "dessert_method": "sam3", "dessert_manifest": "missing"}
    assert emb_variants(on) == ("seg-sam3", None) and emb_variants(off) == (None, None)
    root = tmp_path / "processed" / "segmentation" / "dessert" / "sam3"
    root.mkdir(parents=True)
    (root / "manifest.csv").write_text("key\na\n")
    on2 = resolve_config({"name": "x", "stage3": {"enabled": False}, "segmentation": {"dessert": True}}, b)
    assert config_hash(on2) != config_hash(on)                                # ตัดภาพใหม่ -> hash เปลี่ยน
    with pytest.raises(ValueError):
        resolve_config({"segmentation": {"dessert": True, "dessert_method": "grabcut"}}, b)
    with pytest.raises(ValueError):
        resolve_config({"segmentation": {"dessert": True, "crop": True}}, b)
    both = resolve_config({"segmentation": {"dessert": True, "box": True}}, b)
    assert both["segmentation"]["box_method"] == "sam3" and emb_variants(both) == ("seg-sam3", "seg-sam3")
    with pytest.raises(ValueError):                                          # ไม่ใช้ YOLO/FoodSeg103 แล้ว
        resolve_config({"segmentation": {"dessert": True, "dessert_method": "yolo_foodseg103"}}, b)


def test_emb_files_names():
    assert emb_files() == ("siglip_desserts.npz", "siglip_packaging.npz")
    assert emb_files("seg-sam3", None) == ("siglip_desserts__seg-sam3.npz", "siglip_packaging.npz")


# ---------------------------------------------------------------- pipeline paths


def test_pipeline_image_and_example_paths(tmp_path):
    store = types.SimpleNamespace(path=lambda k, raw=None: f"SEG/{k}", method="sam3", sha=lambda: "abc")
    p = Pipeline.__new__(Pipeline)
    p.data = types.SimpleNamespace(paths={"bakery_dir": Path("RAW")})
    p.dstore = None
    assert p.image_path("bakery_1.jpg") == str(Path("RAW") / "bakery_1.jpg")
    p.dstore, p.seg_tag = store, "seg-sam3-abc"
    assert p.image_path("bakery_1.jpg") == "SEG/bakery_1.jpg"
    calls = []
    p.pool = types.SimpleNamespace(thumb=lambda img, src=None, tag=None: calls.append((img, src, tag)) or "T")
    p.example_path("bakery_2.jpg")
    assert calls == [("bakery_2.jpg", "SEG/bakery_2.jpg", "seg-sam3-abc")]


def test_fewshot_thumb_variant_dir(tmp_path):
    from src.fewshot import FewShotPool

    raw = tmp_path / "bakery"
    raw.mkdir()
    Image.new("RGB", (800, 600), (200, 10, 10)).save(raw / "bakery_1.jpg")
    seg = tmp_path / "seg.png"
    Image.new("RGB", (800, 600), (255, 255, 255)).save(seg)
    pool = FewShotPool.__new__(FewShotPool)
    pool.thumb_px, pool.thumb_dir = 448, tmp_path / "thumbs"
    pool.data = types.SimpleNamespace(paths={"bakery_dir": raw})
    a, b = pool.thumb("bakery_1.jpg"), pool.thumb("bakery_1.jpg", src=seg, tag="seg-x")
    assert a != b and "448_seg-x" in b and Path(a).parent.name == "448"
    assert Image.open(a).getpixel((5, 5))[0] > 150 and Image.open(b).getpixel((5, 5)) == (255, 255, 255)


def test_exemplar_sheet_uses_rep_map(tmp_path):
    from src.stage1_type import make_exemplar_sheet

    rows = []
    for i, t in enumerate(TYPES):
        p = tmp_path / f"rep{i}.png"
        Image.new("RGB", (100, 100), (0, 0, 0)).save(p)
        rows.append({"group_id": f"G{i}", "box_type": t, "rep_image": str(p), "size_flag": "", "n_skus_with_images": 1, "n_images": 1})
    white = tmp_path / "white.png"
    Image.new("RGB", (100, 100), (255, 255, 255)).save(white)
    data = types.SimpleNamespace(groups=pd.DataFrame(rows), box_types=TYPES)
    a = make_exemplar_sheet(data, tmp_path / "a.jpg", n_per_type=1)
    b = make_exemplar_sheet(data, tmp_path / "b.jpg", n_per_type=1, rep_map={f"G{i}": str(white) for i in range(4)})
    pa, pb = np.asarray(Image.open(a)), np.asarray(Image.open(b))
    assert pa[100, 280].mean() < 60 and pb[100, 280].mean() > 200            # ช่องภาพกล่องแถวแรก: ดำ (ดิบ) vs ขาว (rep_map)


# ---------------------------------------------------------------- e3_tools


def test_write_configs_reuses_e2_for_r(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "E2").mkdir(parents=True)
    e2 = "name: E2_retrieval_k3_m-a\nmodel: m-a\nstage1: {enabled: true, prompt: stage1_fs_v1}\nstage3: {enabled: false}\nfew_shot: {k: 3, selection: retrieval}\n"
    (tmp_path / "configs" / "E2" / "retrieval_k3_m-a.yaml").write_text(e2, encoding="utf-8")
    w = E3.write_configs(["m-a", "new-vlm"])
    assert len(w) == 8
    specs = E3.e3_specs(["m-a", "new-vlm"])
    names = {(s["model"], s["cell"]): s["name"] for s in specs}
    assert names[("m-a", "R")] == "E2_retrieval_k3_m-a"                       # ใช้ผล E2 เดิม
    assert names[("m-a", "DB")] == "E3_retrieval_k3_DB_m-a" and names[("new-vlm", "R")] == "E3_retrieval_k3_R_new-vlm"
    r = yaml.safe_load(Path(specs[0]["path"]).read_text(encoding="utf-8"))
    assert r == yaml.safe_load(e2)                                            # R = config E2 ทุกค่า
    d = yaml.safe_load(Path(E3.cfg_path("retrieval_k3", "D", "m-a")).read_text(encoding="utf-8"))
    assert d["segmentation"] == {"dessert": True, "box": False} and d["few_shot"] == {"k": 3, "selection": "retrieval"}
    n = yaml.safe_load(Path(E3.cfg_path("retrieval_k3", "R", "new-vlm")).read_text(encoding="utf-8"))
    assert n["stage1"]["prompt"] == "stage1_fs_v1" and n["model"] == "new-vlm"
    z = E3.cell_exp("zeroshot", "B", "m-a")
    assert z["segmentation"] == {"dessert": False, "box": True} and "few_shot" not in z


def _cells(n=60, seed=0, d_eff=0.1, b_eff=0.0, inter=0.0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.6, n)
    out = {}
    for c, (ds, bs) in E3.SEG.items():
        v = base + d_eff * ds + b_eff * bs + inter * (ds and bs) + rng.normal(0, 0.01, n)
        true = ["CakeBox" if i % 2 else "SnackBox" for i in range(n)]
        pred = [t if (ds or i % 3) else "FlatPastryBox" for i, t in enumerate(true)]       # ขนมตัด -> L1 ถูกหมด
        out[c] = pd.DataFrame({"image_id": [f"i{i}" for i in range(n)], "L2_ndcg@5": v, "L3_ndcg@10": v,
                               "L2_hit@1": (v > 0.4).astype(float), "L2_hit@5": 1.0, "L1_true": true, "L1_pred": pred})
    return out


def test_factorial_recovers_effects():
    f = E3.factorial(_cells(d_eff=0.1, b_eff=-0.05, inter=0.04), TYPES, n_boot=500).set_index(["contrast", "metric"])
    assert f.loc[("dessert", "L2_ndcg@5"), "est"] == pytest.approx(0.1 + 0.02, abs=0.01)     # main effect รวมครึ่งหนึ่งของ interaction
    assert f.loc[("box", "L2_ndcg@5"), "est"] == pytest.approx(-0.05 + 0.02, abs=0.01)
    assert f.loc[("interaction", "L2_ndcg@5"), "est"] == pytest.approx(0.04, abs=0.01)
    assert f.loc[("dessert", "L2_ndcg@5"), "p"] < 0.01 and f.loc[("dessert", "L2_ndcg@5"), "lo"] > 0
    assert f.loc[("dessert", "L1_macro_f1"), "est"] > 0 and f.loc[("box", "L1_macro_f1"), "est"] == pytest.approx(0, abs=1e-9)
    assert f.loc[("box", "L2_hit@5"), "p"] == 1.0                                              # ไม่มีความต่าง


def test_choose_setting_rule():
    s = pd.DataFrame({"model": ["m"] * 4, "base": ["retrieval_k3"] * 4, "cell": list(E3.CELLS), "L2 nDCG@5": [0.46, 0.465, 0.44, 0.50]})
    out = E3.choose_setting(s, ["m"])
    assert out["m"]["use"] == "DB" and out["m"]["segmentation"] == {"dessert": True, "box": True}
    s.loc[3, "L2 nDCG@5"] = 0.468                                                               # ดีกว่า R ไม่ถึง 0.01 -> ใช้ R
    assert E3.choose_setting(s, ["m"])["m"]["use"] == "R"


def test_two_by_two_layout():
    rows = []
    for c, v in zip(E3.CELLS, (0.1, 0.2, 0.3, 0.4)):
        rows.append({"model": "m", "base": "retrieval_k3", "cell": c, "L2 nDCG@5": v, "L2 nDCG@5 lo": v, "L2 nDCG@5 hi": v})
    t = E3.two_by_two(pd.DataFrame(rows), "m", ci=False)
    assert t.loc["ขนมดิบ", "กล่องดิบ"] == 0.1 and t.loc["ขนมตัด", "กล่องดิบ"] == 0.2 and t.loc["ขนมดิบ", "กล่องตัด"] == 0.3
