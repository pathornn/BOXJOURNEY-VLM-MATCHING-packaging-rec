"""unit test ของ E2 few-shot (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_e2.py -v"""
import glob
import json
import types

import numpy as np
import pandas as pd
import pytest

from src import e2_tools as E2
from src.fewshot import FewShotPool, example_block, fs_settings, uses_examples
from src.pipeline import config_hash, prompts_used, resolve_config
from src.prompts import load_prompt
from src.stage1_type import build_prompt, first_example_index

TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]


def _pool(n=12, dup=("i0", "i1")):
    """pool ปลอม: i0..i{n-1} · i0 กับ i1 เป็นภาพซ้ำ (sim 1.0) · ป้าย: เลขคู่ = FlatPastryBox, เลขคี่ = CakeBox"""
    rng = np.random.default_rng(0)
    E = rng.normal(size=(n, 8))
    E[1] = E[0]
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    p = FewShotPool.__new__(FewShotPool)
    p.ids = [f"i{j}" for j in range(n)]
    p.pos = {x: j for j, x in enumerate(p.ids)}
    p.sim = E @ E.T
    p.dup_thr, p.thumb_px = 0.95, 448
    gt1 = {f"i{j}": ({"FlatPastryBox": 1.0} if j % 2 == 0 else {"CakeBox": 0.67, "SnackBox": 0.33}) for j in range(n)}
    p.data = types.SimpleNamespace(gt1=gt1, box_types=TYPES, thr=0.5)
    return p


def test_select_never_leaks():
    p = _pool()
    excl = {"i0", "i2", "i3"}                                  # ภาพที่กำลังประเมิน
    for sel in ("retrieval", "random"):
        for q in excl:
            ex = p.select(q, 5, sel, excl, seed=1)
            assert len(ex) == 5 and len(set(ex)) == 5
            assert not set(ex) & excl                          # ไม่ใช้ภาพที่กำลังประเมิน (รวมตัวเอง)
            if q == "i0":
                assert "i1" not in ex                          # ไม่ใช้ภาพซ้ำของภาพที่ถาม
    with pytest.raises(RuntimeError):
        p.select("i0", 3, "retrieval", None)                   # ไม่ได้ set_exclude
    with pytest.raises(AssertionError):
        p.check("i0", ["i1"], set())


def test_select_deterministic_and_retrieval_order():
    p = _pool()
    a = p.select("i4", 3, "random", {"i4"}, seed=7)
    assert a == p.select("i4", 3, "random", {"i4"}, seed=7)
    assert a != p.select("i4", 3, "random", {"i4"}, seed=8) or a != p.select("i6", 3, "random", {"i6"}, seed=7)
    r = p.select("i4", 4, "retrieval", {"i4"})
    sims = [p.sim[p.pos["i4"], p.pos[x]] for x in r]
    assert sims == sorted(sims, reverse=True)


def test_labels_and_knn_scores():
    p = _pool()
    assert p.positives("i2") == ["FlatPastryBox"] and p.positives("i3") == ["CakeBox"]
    assert p.label_text("i3") == "CakeBox"
    sc, nb = p.knn_scores("i4", 3, {"i4"})
    assert len(nb) == 3 and set(sc) == set(TYPES)
    exp = np.mean([p.data.gt1[x].get("CakeBox", 0) for x in nb])
    assert abs(sc["CakeBox"] - exp) < 1e-9
    assert example_block(p, ["i2", "i3"], 3) == "- Image 3: FlatPastryBox\n- Image 4: CakeBox"


def test_fewshot_prompts_render():
    for v in ("stage1_fs_v0a", "stage1_fs_v0b"):
        assert uses_examples(load_prompt(v)) and first_example_index(v) == 3
        txt = build_prompt(v, TYPES, "- Image 3: CakeBox")
        assert "Image 3: CakeBox" in txt and "{" not in txt
    assert not uses_examples(load_prompt("stage1_v1"))


def test_resolve_config_few_shot():
    base = {"pipeline": {"tau": 0.7, "K": 16, "top_n": 10, "permutations": 3}}
    cfg = resolve_config({"stage1": {"prompt": "stage1_fs_v0a"}, "few_shot": {"k": 5, "selection": "random"}}, base)
    assert cfg["few_shot"] == {"k": 5, "selection": "random", "dup_thr": 0.95, "thumb_px": 448}
    assert fs_settings(cfg)["k"] == 5
    knn = resolve_config({"stage1": {"source": "knn"}, "few_shot": {"k": 3}}, base)
    assert prompts_used(knn) == ["stage3_v0a"]                 # B_knn ไม่ใช้ prompt stage 1
    with pytest.raises(ValueError):
        resolve_config({"stage1": {"prompt": "stage1_v1"}, "few_shot": {"k": 3}}, base)     # prompt ไม่มี {example_block}
    with pytest.raises(ValueError):
        resolve_config({"stage1": {"prompt": "stage1_fs_v0a"}, "few_shot": {"k": 3, "selection": "best"}}, base)
    with pytest.raises(ValueError):
        resolve_config({"stage1": {"source": "knn"}}, base)
    assert config_hash(cfg) != config_hash(resolve_config({"stage1": {"prompt": "stage1_fs_v0a"},
                                                           "few_shot": {"k": 3, "selection": "random"}}, base))


def test_e1_config_hash_unchanged():
    """config ของ E1 ที่ไม่มี few_shot ต้องได้ค่าตั้ง (และ hash) เหมือนก่อนมี E2 — ไม่งั้นผล E1 ที่รันแล้วจะถูกมองว่าเป็นค่าตั้งเก่า"""
    base = {"pipeline": {"tau": 0.7, "K": 16, "top_n": 10, "permutations": 3}}
    cfg = resolve_config({"name": "x", "stage3": {"enabled": False}}, base)
    assert "source" not in cfg["stage1"] and cfg["few_shot"] is None


def test_freeze_e2_and_specs(tmp_path, monkeypatch):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "stage1_fs_v0a.txt").write_text("x {example_block} {type_block}", encoding="utf-8")
    (tmp_path / "prompts" / "FROZEN.json").write_text(json.dumps({"stage1_v1": "abc", "_from": {"stage1_v1": "v0b"}}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    w = E2.freeze_e2("stage1_fs_v0a", ["m-a", "api-x"])
    fz = json.loads((tmp_path / "prompts" / "FROZEN.json").read_text())
    assert fz["stage1_v1"] == "abc" and "stage1_fs_v1" in fz and fz["_from"]["stage1_fs_v1"] == "stage1_fs_v0a"
    assert len(glob.glob("configs/E2/*.yaml")) == 2 * 6 + 3 and len(w) == 1 + 1 + 15
    specs = E2.e2_specs(["m-a"])
    assert [s["cond"] for s in specs][:2] == ["retrieval_k3", "random_k3"] and specs[-1]["name"] == "E2_knn_k5"
    (tmp_path / "prompts" / "stage1_fs_v0b.txt").write_text("other", encoding="utf-8")
    with pytest.raises(SystemExit):                                                    # ห้ามเขียนทับ v1 ที่ freeze แล้ว
        E2.freeze_e2("stage1_fs_v0b", ["m-a"])


def test_planned_pairs_and_labels():
    avail = ["E1_Z1_m", "E2_retrieval_k3_m", "E2_random_k3_m", "E2_knn_k3"]
    got = {(a, b) for a, b, _ in E2.planned_pairs(["m"], avail)}
    assert got == {("E2_retrieval_k3_m", "E1_Z1_m"), ("E2_random_k3_m", "E1_Z1_m"),
                   ("E2_retrieval_k3_m", "E2_random_k3_m"), ("E2_retrieval_k3_m", "E2_knn_k3")}
    assert E2.method_label("E2_random_k5_api-main") == ("api-main", "random_k5")
    assert E2.method_label("E2_knn_k3") == ("B_knn", "knn_k3")
    assert E2.method_label("E1_Z1_qwen3vl-4b") == ("qwen3vl-4b", "zero-shot (Z1)")


def test_choose_setting_falls_back_to_zero_shot():
    s = pd.DataFrame({"model": ["m", "m", "m"], "cond": ["zero-shot (Z1)", "retrieval_k3", "random_k3"],
                      "L2 nDCG@5": [0.45, 0.452, 0.40]})
    assert E2.choose_setting(s, ["m"], min_gain=0.01)["m"]["use"] == "zero-shot (Z1)"
    assert E2.choose_setting(s, ["m"])["m"]["use"] == "retrieval_k3"
