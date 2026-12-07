"""unit test ของ E4 ขนาดขนม (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_e4.py -v"""
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import e4_tools as E4
from src import size as SZ
from src.pipeline import config_hash, prompts_used, resolve_config
from src.size_est import parse_size
from src.stage1_type import build_prompt, uses_size
from src.stage2_candidates import select_candidates

TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]
BASE = {"pipeline": {"tau": 0.7, "K": 16, "top_n": 10, "permutations": 3}}


def test_fit_rules():
    d = (10.0, 20.0, 6.0)
    assert SZ.fits(d, (20, 10, 3))                                  # หมุนในแนวนอนได้ · footprint ไม่ดูความสูง
    assert not SZ.fits(d, (20, 10, 3), rule="thesis")               # กฎ 3 ด้าน: กล่องเตี้ยกว่าขนม
    assert SZ.fits(d, (21, 11, 6), rule="thesis")
    assert not SZ.fits(d, (9, 30, 10))                              # ด้านสั้นของกล่องสั้นกว่าด้านสั้นของขนม
    assert SZ.fits(d, (9, 30, 10), tol=0.1)                         # ยอมให้เล็กกว่า 10%
    assert SZ.fits(d, None)                                         # ไม่รู้ขนาดกล่อง -> ไม่กรอง
    ok = SZ.size_ok_fn({"a": (30, 30, 5), "b": (5, 5, 5), "c": None}, d)
    assert ok("a") and not ok("b") and ok("c") and ok("unknown")
    assert SZ.size_ok_fn({"a": (1, 1, 1)}, None) is None
    assert SZ.size_text((18, 8.5, 5)) == "8.5 cm wide × 18 cm long × 5 cm high"


def test_normalize_and_resolve():
    assert SZ.normalize("none") == "none" and SZ.normalize(None) == "none" and SZ.normalize({"rule": "thesis"}) == "none"
    s = SZ.normalize({"filter": True})
    assert s == {"text": False, "filter": True, "source": "team", "rule": "footprint", "tol": 0.0, "est_prompt": None}
    with pytest.raises(ValueError):
        SZ.normalize({"filter": True, "source": "vlm"})                         # ต้องมี est_prompt
    with pytest.raises(ValueError):
        SZ.normalize({"text": True, "source": "vlm", "est_prompt": "x"})        # S4 ไม่ใส่ขนาดที่ VLM เดากลับเข้า prompt
    with pytest.raises(ValueError):
        SZ.normalize({"filter": True, "colour": 1})
    base_exp = {"name": "x", "stage1": {"enabled": True, "prompt": "stage1_fs_v1"}, "stage3": {"enabled": False},
                "few_shot": {"k": 3, "selection": "retrieval"}}
    a = resolve_config(base_exp, BASE)
    b = resolve_config({**base_exp, "size": "none"}, BASE)
    assert a["size"] == "none" and config_hash(a) == config_hash(b)               # S0 = config เดิม
    with pytest.raises(ValueError):                                               # S1 ต้องใช้ prompt ที่มี {size_block}
        resolve_config({**base_exp, "size": {"text": True}}, BASE)
    s1 = resolve_config({**base_exp, "stage1": {"enabled": True, "prompt": "stage1_fs_size_v0"}, "size": {"text": True}}, BASE)
    assert s1["size"]["text"] and s1["stage1"]["prompt"] == "stage1_fs_size_v0"
    with pytest.raises(ValueError):                                               # prompt ขนาดแต่ไม่ได้เปิด text
        resolve_config({**base_exp, "stage1": {"enabled": True, "prompt": "stage1_fs_size_v0"}}, BASE)
    s4 = resolve_config({**base_exp, "size": {"filter": True, "source": "vlm", "est_prompt": "size_est_v0a"}}, BASE)
    assert prompts_used(s4) == ["stage1_fs_v1", "size_est_v0a"]


def test_size_prompts_render():
    assert uses_size("stage1_fs_size_v0") and not uses_size("stage1_fs_v1")
    t = build_prompt("stage1_fs_size_v0", TYPES, "- Image 3: CakeBox", "8 cm wide × 18 cm long × 5 cm high")
    assert "measures about 8 cm wide" in t and "{" not in t
    for v in ("size_est_v0a", "size_est_v0b"):
        txt = Path(f"prompts/{v}.txt").read_text(encoding="utf-8")
        assert "width_cm" in txt and "{" not in txt


def test_parse_size():
    assert parse_size({"width_cm": 20, "length_cm": 10, "height_cm": 5}) == ((10.0, 20.0, 5.0), "")
    assert parse_size({"width_cm": 0.1, "length_cm": 10, "height_cm": 5})[0] is None
    assert parse_size({"width_cm": "x", "length_cm": 10, "height_cm": 5})[0] is None
    assert parse_size(None)[0] is None


class _Idx:
    def __init__(self):
        self.gids = ["g0", "g1", "g2", "g3"]
        self.gtype = np.array(["CakeBox", "CakeBox", "SnackBox", "SnackBox"])
        self.data = types.SimpleNamespace(box_types=TYPES)

    def group_sims(self, img):
        return np.array([0.9, 0.8, 0.7, 0.6])


def test_filter_moves_unfit_groups_last_in_order_and_score():
    sc = dict(zip(TYPES, [1.0, 0.0, 1.0, 0.0]))
    plain = select_candidates(_Idx(), "x", 2, sc, mode="score", alpha=1.0)
    s = select_candidates(_Idx(), "x", 2, sc, mode="score", alpha=1.0, size_ok=lambda g: g in ("g1", "g3"))
    assert plain["order"][:2] == ["g0", "g1"] and s["order"][:2] == ["g1", "g3"] and s["candidates"] == ["g1", "g3"]
    srt = sorted(s["score"], key=lambda g: -s["score"][g])
    assert srt[:2] == ["g1", "g3"]                                              # L2 แบบ fusion เรียงด้วย score -> ต้องได้ลำดับเดียวกัน
    allok = select_candidates(_Idx(), "x", 2, sc, mode="score", alpha=1.0, size_ok=lambda g: True)
    assert allok["score"] == plain["score"]                                     # ทุกกลุ่มใส่ลง = ไม่เปลี่ยนอะไร


def test_fit_metrics_and_errors():
    gd = {"a": (30, 30, 5), "b": (5, 5, 5), "c": None}
    assert SZ.fit_at_k(["a", "b", "c"], gd, (10, 10, 3), k=3) == 0.5             # c ไม่รู้ขนาด -> ไม่นับ
    assert np.isnan(SZ.fit_at_k(["a"], gd, None))
    fr = SZ.filter_recall({"i1": {"a": 1.0, "b": 0.6, "c": 0.1}}, 0.5, gd, {"i1": (10, 10, 3)}, ["i1"])
    assert fr["pass_rate"] == 0.5 and fr["pairs"] == 2
    e = SZ.size_errors({"i1": (20, 10, 6)}, {"i1": (10, 10, 3)})
    assert e.abs_W.iloc[0] == 0 and e.abs_L.iloc[0] == 10 and e.rel_H.iloc[0] == 1.0


def test_group_dims_invalid_is_none():
    g = pd.DataFrame({"group_id": ["A", "B"], "W": [10, 1], "L": [20, 1], "H": [3, 1], "size_flag": [np.nan, "invalid"]})
    gd = SZ.group_dims(types.SimpleNamespace(groups=g))
    assert gd == {"A": (10.0, 20.0, 3.0), "B": None}


def test_cond_exp_and_configs(tmp_path, monkeypatch):
    repo = Path.cwd()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "configs" / "E2").mkdir(parents=True)
    (tmp_path / "prompts").symlink_to(repo / "prompts")
    e2 = "name: E2_retrieval_k3_m\nmodel: m\nstage1: {enabled: true, prompt: stage1_fs_v1}\nstage3: {enabled: false}\nfew_shot: {k: 3, selection: retrieval}\n"
    (tmp_path / "configs" / "E2" / "retrieval_k3_m.yaml").write_text(e2, encoding="utf-8")
    assert E4.cond_exp("S0", "R", "m") == yaml.safe_load(e2)
    s1 = E4.cond_exp("S1", "D", "m", s1_prompt="stage1_fs_size_v0")
    assert s1["name"] == "E4_S1_D_m" and s1["stage1"]["prompt"] == "stage1_fs_size_v0" and s1["segmentation"]["dessert"]
    s4 = E4.cond_exp("S4", "B", "m", est_prompt="size_est_v0a")
    assert s4["size"] == {"filter": True, "source": "vlm", "est_prompt": "size_est_v0a"} and s4["stage1"]["prompt"] == "stage1_fs_v1"
    assert E4.cond_exp("S0", "DB", "m")["name"] == "E3_retrieval_k3_DB_m"
    w = E4.write_configs(["m"])
    assert len(w) == 4 * len(E4.ALL_CONDS)
    nm = E4.names("m")
    assert nm[("S0", "R")] == "E2_retrieval_k3_m" and nm[("S2h", "DB")] == "E4_S2h_DB_m"
    r = resolve_config(str(E4.cfg_path("S2n", "R", "m")), BASE)
    assert r["size"]["source"] == "noisy" and r["size"]["filter"]


def test_choose_final_rule():
    rows = [("S0", "R", 0.45), ("S0", "D", 0.47), ("S2", "D", 0.49), ("S2h", "D", 0.60)]
    s = pd.DataFrame([{"model": "m", "cond": c, "cell": k, "L2 nDCG@5": v} for c, k, v in rows])
    out = E4.choose_final(s, ["m"], {"m": {"use": "D"}})
    assert out["m"]["use"] == {"cond": "S2", "cell": "D"}                       # S2h (สำรวจ) ไม่ถูกเลือก
    s.loc[2, "L2 nDCG@5"] = 0.475
    assert E4.choose_final(s, ["m"], {"m": {"use": "D"}})["m"]["use"] == {"cond": "S0", "cell": "D"}
