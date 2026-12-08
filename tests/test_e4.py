"""unit test ของ E4 ขนาดขนม — S2 เท่านั้น (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_e4.py -v"""
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src import e4_tools as E4
from src import size as SZ
from src.pipeline import config_hash, prompts_used, resolve_config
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


def test_normalize_and_resolve_s2_only():
    assert SZ.normalize("none") == "none" and SZ.normalize(None) == "none" and SZ.normalize({"filter": False}) == "none"
    s = SZ.normalize({"filter": True})
    assert s == {"text": False, "filter": True, "source": "team", "rule": "footprint", "tol": 0.0, "est_prompt": None}
    assert SZ.normalize(s) == s                                                   # config ที่ resolve แล้วผ่านซ้ำได้
    for bad in ({"text": True}, {"filter": True, "text": True}, {"filter": True, "source": "vlm", "est_prompt": "x"},
                {"filter": True, "source": "noisy"}, {"filter": True, "rule": "thesis"}, {"filter": True, "colour": 1}):
        with pytest.raises(ValueError):                                           # S1, S3, S4, S2n, S2h ถูกตัดออก
            SZ.normalize(bad)
    base_exp = {"name": "x", "stage1": {"enabled": True, "prompt": "stage1_fs_v1"}, "stage3": {"enabled": False},
                "few_shot": {"k": 3, "selection": "retrieval"}}
    a = resolve_config(base_exp, BASE)
    b = resolve_config({**base_exp, "size": "none"}, BASE)
    assert a["size"] == "none" and config_hash(a) == config_hash(b)               # S0 = config เดิม
    s2 = resolve_config({**base_exp, "size": {"filter": True}}, BASE)
    assert s2["size"]["filter"] and prompts_used(s2) == ["stage1_fs_v1"]          # ไม่มี call เพิ่ม
    # hash ของ S2 เท่ากับรูปแบบเดิม (ผล S2 ที่รันแล้วใช้ต่อได้)
    assert config_hash(s2) == config_hash({**s2, "size": {"text": False, "filter": True, "source": "team", "rule": "footprint",
                                                          "tol": 0.0, "est_prompt": None}})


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


def test_fit_metrics():
    gd = {"a": (30, 30, 5), "b": (5, 5, 5), "c": None}
    assert SZ.fit_at_k(["a", "b", "c"], gd, (10, 10, 3), k=3) == 0.5             # c ไม่รู้ขนาด -> ไม่นับ
    assert np.isnan(SZ.fit_at_k(["a"], gd, None))
    fr = SZ.filter_recall({"i1": {"a": 1.0, "b": 0.6, "c": 0.1}}, 0.5, gd, {"i1": (10, 10, 3)}, ["i1"])
    assert fr["pass_rate"] == 0.5 and fr["pairs"] == 2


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
    s2 = E4.cond_exp("S2", "D", "m")
    assert s2["name"] == "E4_S2_D_m" and s2["size"] == {"filter": True} and s2["segmentation"]["dessert"]
    assert s2["stage1"]["prompt"] == "stage1_fs_v1"
    assert E4.cond_exp("S0", "DB", "m")["name"] == "E3_retrieval_k3_DB_m"
    for bad in ("S1", "S3", "S4", "S2n", "S2h"):
        with pytest.raises(ValueError):
            E4.cond_exp(bad, "R", "m")
    w = E4.write_configs(["m"])
    assert len(w) == 4 * 2 and E4.ALL_CONDS == ("S0", "S2")
    assert E4.write_configs(["m"]) == []                                          # ไม่เขียนทับไฟล์ที่มีอยู่
    nm = E4.names("m")
    assert nm[("S0", "R")] == "E2_retrieval_k3_m" and nm[("S2", "DB")] == "E4_S2_DB_m"
    r = resolve_config(str(E4.cfg_path("S2", "R", "m")), BASE)
    assert r["size"]["source"] == "team" and r["size"]["filter"]


def test_choose_final_rule_is_prespecified():
    rows = [("S0", "R", 0.45), ("S0", "D", 0.47), ("S2", "D", 0.46), ("S2", "R", 0.60)]
    s = pd.DataFrame([{"model": "m", "cond": c, "cell": k, "L2 nDCG@5": v} for c, k, v in rows])
    out = E4.choose_final(s, ["m", "x"], {"m": {"use": "D"}})
    assert out["m"]["use"] == {"cond": "S2", "cell": "D"}                       # cell ของ E3 + S2 แม้ S2 แย่กว่า/อีก cell ดีกว่า
    assert out["m"]["S0"] == 0.47 and out["m"]["S2"] == 0.46 and "x" not in out
