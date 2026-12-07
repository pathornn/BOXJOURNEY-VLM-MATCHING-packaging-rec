"""unit test ของไปป์ไลน์เฟส 3 (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_pipeline.py -v"""
import json

import numpy as np
import pandas as pd
import pytest

from src.pipeline import Pipeline, resolve_config, set_dotted
from src.prompts import check_frozen, load_box_types, render
from src.stage1_type import l1_from_scores, parse_scores, stage1_schema
from src.stage2_candidates import _quota, candidate_recall, select_candidates
from src.stage3_rerank import borda, make_grid, parse_ranking, permute, stage3_schema

TYPES = ["CakeBox", "FlatPastryBox", "SnackBox", "CookieBagBox"]


# ---------------------------------------------------------------- stage 3


def test_borda_points_and_tiebreak():
    order, pts = borda([["a", "b", "c"], ["b", "a", "d"], ["b", "c"]], top_n=3, tiebreak=["d", "c", "b", "a"])
    assert pts == {"a": 5, "b": 8, "c": 3, "d": 1}
    assert order == ["b", "a", "c", "d"]
    # เสมอกัน: ถูกเลือกบ่อยกว่าชนะ แล้วจึงดูลำดับ stage 2
    order, _ = borda([["x"], ["y", "z"]], top_n=2, tiebreak=["z", "y", "x"])
    assert order == ["x", "y", "z"] or order == ["y", "x", "z"]
    assert order[-1] == "z"


def test_parse_ranking_filters_invalid_and_duplicates():
    parsed = {"ranking": [{"box": 3, "reason": "a"}, {"box": 30, "reason": "x"}, {"box": 3, "reason": "dup"},
                          {"box": "7", "reason": "b"}, {"box": None, "reason": "?"}]}
    r = parse_ranking(parsed, K=24, top_n=10)
    assert r["idx"] == [2, 6] and r["n_invalid"] == 2 and r["n_dup"] == 1 and r["ok"]
    assert parse_ranking(None, 24, 10)["ok"] is False
    assert parse_ranking({"ranking": []}, 24, 10)["ok"] is False


def test_permute_deterministic_and_different_per_round():
    items = [f"g{i}" for i in range(24)]
    a0, a0b, a1 = permute(items, "img.jpg", 0, 42), permute(items, "img.jpg", 0, 42), permute(items, "img.jpg", 1, 42)
    assert a0 == a0b and sorted(a0) == sorted(items) and a0 != a1


def test_grid_size_and_schema(tmp_path):
    from PIL import Image
    paths = []
    for i in range(24):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (300, 200), (i * 10, 100, 100)).save(p)
        paths.append(str(p))
    g = make_grid(paths, cols=6, cell=100)
    assert g.size == (600, 400)
    s = stage3_schema(10)
    assert s["properties"]["ranking"]["maxItems"] == 10


# ---------------------------------------------------------------- stage 1


def test_parse_scores_and_l1():
    sc, bad = parse_scores({"CakeBox": 1.4, "FlatPastryBox": "0.6", "SnackBox": None, "CookieBagBox": 0.1}, TYPES)
    assert sc == {"CakeBox": 1.0, "FlatPastryBox": 0.6, "SnackBox": 0.0, "CookieBagBox": 0.1} and bad == 1
    rank, pred = l1_from_scores(sc, TYPES, 0.5)
    assert rank[:2] == ["CakeBox", "FlatPastryBox"] and pred == ["CakeBox", "FlatPastryBox"]
    assert l1_from_scores({t: 0.1 for t in TYPES}, TYPES, 0.5)[1] == ["CakeBox"]       # ไม่มีเกิน tau -> อันดับ 1
    assert set(stage1_schema(TYPES)["required"]) == {"dessert", "reason", *TYPES}


# ---------------------------------------------------------------- stage 2


def test_quota_respects_floor_and_total():
    q = _quota(np.array([0.9, 0.1, 0.0, 0.0]), 24, 2, np.array([100, 100, 100, 100]))
    assert q.sum() == 24 and (q >= 2).all() and q[0] > q[1]
    q = _quota(np.array([1.0, 1.0, 1.0, 1.0]), 24, 2, np.array([3, 100, 100, 100]))   # ประเภทที่กลุ่มน้อยไม่เกินที่มี
    assert q.sum() == 24 and q[0] <= 3


class _FakeIndex:
    def __init__(self):
        self.gids = [f"G{i}" for i in range(12)]
        self.gtype = np.array([TYPES[i % 4] for i in range(12)])
        self.data = type("D", (), {"box_types": TYPES})()
        self.sims = np.linspace(1, 0, 12)

    def group_sims(self, image_id):
        return self.sims


def test_select_candidates_modes():
    idx = _FakeIndex()
    ts = {"CakeBox": 0.9, "FlatPastryBox": 0.1, "SnackBox": 0.0, "CookieBagBox": 0.0}
    none = select_candidates(idx, "x", 4, None, mode="quota")
    assert none["mode"] == "none" and none["candidates"] == ["G0", "G1", "G2", "G3"]
    hard = select_candidates(idx, "x", 4, ts, mode="hard", tau=0.5)
    assert hard["candidates"][:3] == ["G0", "G4", "G8"]                                  # CakeBox ทั้ง 3 กลุ่มก่อน
    q = select_candidates(idx, "x", 8, ts, mode="quota", floor=1)
    assert len(q["candidates"]) == 8 and {idx.gtype[idx.gids.index(g)] for g in q["candidates"]} == set(TYPES)
    for r in (none, hard, q):
        assert len(r["order"]) == 12 and len(set(r["order"])) == 12 and r["order"][:len(r["candidates"])] == r["candidates"]


def test_candidate_recall():
    r = candidate_recall(["a", "b"], {"a": 1.0, "c": 0.5, "d": 0.2}, 0.5)
    assert r["hit"] == 1.0 and r["recall"] == 0.5 and 0 < r["oracle_ndcg5"] < 1
    assert np.isnan(candidate_recall(["a"], {"a": 0.2}, 0.5)["hit"])


# ---------------------------------------------------------------- config / prompts


def test_resolve_config_layers():
    base = {"pipeline": {"tau": 0.4, "K": 24, "top_n": 10, "permutations": 3}}
    cfg = resolve_config({"name": "x", "stage1": False, "stage3": {"permutations": 1}}, base, {"stage2.K": "32"})
    assert cfg["tau"] == 0.4 and cfg["stage2"]["K"] == 32 and cfg["stage3"]["permutations"] == 1
    assert cfg["stage1"]["enabled"] is False and cfg["stage2"]["mode"] == "none"      # ไม่มี stage 1 -> ไม่กรองประเภท
    with pytest.raises(ValueError):                                                     # few-shot ต้องใช้ prompt ที่มี {example_block}
        resolve_config({"few_shot": {"k": 3}}, base)
    with pytest.raises(ValueError):                                                     # E4: size ต้องเป็น none หรือ dict
        resolve_config({"size": "S2"}, base)
    d = {}
    set_dotted(d, "a.b", "0.5")
    assert d == {"a": {"b": 0.5}}


def test_prompts_render():
    assert set(load_box_types()) == set(TYPES)
    for name in ("stage1_v0a", "stage1_v0b"):
        assert "CakeBox" in render(name, type_block="- CakeBox: x")
    for name in ("stage3_v0a", "stage3_v0b"):
        txt = render(name, K=24, top_n=10, dessert="donut", type_hint="CakeBox", extra_block="")
        assert "24" in txt and "{" not in txt


def test_check_frozen_detects_unfrozen():
    assert check_frozen(["stage1_v0a"])          # ยังไม่ freeze -> มีปัญหา


def test_vlm_client_cache_key_backward_compatible():
    """ไม่ใส่ cache_tag -> payload ต้องเหมือนเวอร์ชันเดิม (cache เดิมจากเฟส 0 ยังใช้ได้)"""
    import inspect
    from src import vlm_client
    src = inspect.getsource(vlm_client.ask)
    assert 'if cache_tag is not None:\n        payload["cache_tag"]' in src


# ---------------------------------------------------------------- assemble


def test_assemble_full_rankings():
    class Idx(_FakeIndex):
        sku_list = [f"S{i}" for i in range(24)]
        group_skus = {f"G{i}": [f"S{2 * i}", f"S{2 * i + 1}"] for i in range(12)}

        def sku_sims(self, img):
            return {s: -i for i, s in enumerate(self.sku_list)}

    p = Pipeline.__new__(Pipeline)
    p.index = Idx()
    p.data = type("D", (), {"box_types": TYPES})()
    p.cfg = {"tau": 0.5}
    s2 = {"candidates": ["G3", "G1", "G2"], "order": ["G3", "G1", "G2"] + [f"G{i}" for i in range(12) if i not in (1, 2, 3)]}
    s3 = {"ok": True, "order": ["G2", "G3"], "points": {"G2": 5, "G3": 3}}
    out = p.assemble("x", {"CakeBox": 0.2, "FlatPastryBox": 0.8, "SnackBox": 0.6, "CookieBagBox": 0.0}, s2, s3)
    assert out["L2"][:3] == ["G2", "G3", "G1"] and len(out["L2"]) == 12
    assert out["L3"][:2] == ["S4", "S5"] and len(out["L3"]) == 24
    assert out["L1_pred"] == ["FlatPastryBox", "SnackBox"]
    out = p.assemble("x", None, s2, s3)                                                 # Z3: ไม่มี stage 1
    assert out["L1_rank"][0] == "SnackBox" and out["L1_pred"]


# ---------------------------------------------------------------- v2


def test_popularity_excludes_evaluated_images():
    from src.stage2_candidates import popularity_counts, prior_vector
    gt = {"a.jpg": {"G1": 1.0, "G2": 0.3}, "b.jpg": {"G1": 0.5}, "c.jpg": {"G2": 1.0}}
    assert popularity_counts(gt, 0.5, []) == {"G1": 2, "G2": 1}
    assert popularity_counts(gt, 0.5, ["a.jpg", "b.jpg"]) == {"G2": 1}       # label ของภาพที่ประเมินห้ามถูกนับ
    v = prior_vector(["G1", "G2", "G3"], {"G1": 5, "G2": 1})
    assert v[0] > v[1] > v[2] and abs(v.mean()) < 1e-9


def test_score_mode_uses_alpha_and_beta():
    idx = _FakeIndex()
    ts = {"CakeBox": 1.0, "FlatPastryBox": 0.0, "SnackBox": 0.0, "CookieBagBox": 0.0}
    prior = np.zeros(12); prior[11] = 50.0                                         # G11 นิยมมาก
    r = select_candidates(idx, "x", 3, ts, mode="score", alpha=10.0)
    assert r["candidates"] == ["G0", "G4", "G8"] and len(r["score"]) == 12
    r = select_candidates(idx, "x", 3, ts, mode="score", alpha=0.0, prior=prior, beta=1.0)
    assert r["candidates"][0] == "G11"
    r0 = select_candidates(idx, "x", 4, ts, mode="quota")
    r1 = select_candidates(idx, "x", 4, ts, mode="quota", prior=prior, beta=0.0)
    assert r0["candidates"] == r1["candidates"]                                     # beta = 0 เหมือน v1


def test_stage3_score_parse_and_schema():
    from src.stage3_rerank import parse_scores
    p = parse_scores({"scores": [{"box": 1, "score": 9}, {"box": 2, "score": 14}, {"box": 2, "score": 1},
                                 {"box": 40, "score": 3}, {"box": 3, "score": 3}]}, K=4)
    assert p["scores"][0] == 9 and p["scores"][1] == 10 and p["n_dup"] == 1 and p["n_invalid"] == 1
    assert p["n_missing"] == 1 and p["scores"][3] == pytest.approx((9 + 10 + 3) / 3) and p["ok"]
    assert not parse_scores({"scores": [{"box": 1, "score": 5}]}, K=8)["ok"]       # ขาดเกินครึ่ง
    s = stage3_schema(10, "score", 24, notes=True)
    assert s["required"] == ["notes", "scores"]
    from src.stage3_rerank import uses_notes
    assert uses_notes("stage3_s0") and uses_notes("stage3_v0c") and not uses_notes("stage3_v0a")


def test_fusion_lambda_assemble():
    class Idx(_FakeIndex):
        sku_list = [f"S{i}" for i in range(12)]
        group_skus = {f"G{i}": [f"S{i}"] for i in range(12)}

        def sku_sims(self, img):
            return {s: 0.0 for s in self.sku_list}

    p = Pipeline.__new__(Pipeline)
    p.index, p.data = Idx(), type("D", (), {"box_types": TYPES})()
    score = {f"G{i}": float(12 - i) for i in range(12)}                            # G0 ดีสุดตาม stage 2
    s2 = {"candidates": ["G0", "G1", "G2"], "order": sorted(score, key=lambda g: -score[g]), "score": score}
    s3 = {"ok": True, "order": ["G2"], "vote": {"G2": 1.0}, "points": {"G2": 10}}
    for lam, first in ((0, "G0"), (1.5, "G0"), (2.5, "G2")):
        p.cfg = {"tau": 0.5, "stage2": {"beta": 0}, "stage3": {"fusion_lambda": lam}}
        assert p.assemble("x", None, s2, s3)["L2"][0] == first
    p.cfg = {"tau": 0.5, "stage2": {"beta": 0}, "stage3": {"fusion_lambda": None}}         # v1: VLM ขึ้นก่อนเสมอ
    assert p.assemble("x", None, s2, s3)["L2"][0] == "G2"


def test_beta_requires_exclude():
    p = Pipeline.__new__(Pipeline)
    p.cfg, p.prior = {"stage2": {"beta": 2.0}}, None
    with pytest.raises(RuntimeError):
        p._beta()


def test_v2_prompts_render():
    assert "{" not in render("stage1_v0c", type_block="- CakeBox: x")
    for n in ("stage3_v0c", "stage3_s0"):
        t = render(n, K=16, top_n=10, dessert="donut", type_hint="CakeBox", extra_block="")
        assert "16" in t and "{" not in t.replace('"', "")


def test_grid_file_threadsafe(tmp_path):
    """สร้าง grid พร้อมกันหลาย thread ต้องไม่พังและได้ไฟล์ครบ (เคยทำ kernel ตายตอน workers > 1)"""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from src.stage3_rerank import grid_file
    paths = []
    for i in range(16):
        p = tmp_path / f"{i}.png"
        Image.new("RGB", (200, 150), (i * 15, 80, 120)).save(p)
        paths.append(str(p))
    jobs = [paths[k:] + paths[:k] for k in range(16)] * 2              # ซ้ำกัน 2 รอบ = อ่าน/เขียนไฟล์เดียวกันพร้อมกัน
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda ps: grid_file(ps, tmp_path / "grids", cell=96), jobs))
    assert all(o.exists() and o.stat().st_size > 0 for o in outs) and len(set(outs)) == 16
    assert not list((tmp_path / "grids").glob("*.tmp.jpg"))


def test_throttle_and_daily_quota_detection():
    import time
    from src.vlm_client import _is_daily_quota, _throttle
    t = time.time()
    for _ in range(3):
        _throttle("unit-test-model", 600)                                   # 600/นาที = ห่าง 0.1 วินาที
    assert time.time() - t >= 0.19
    assert _is_daily_quota(Exception("quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"))
    assert not _is_daily_quota(Exception("quotaId: GenerateRequestsPerMinutePerProjectPerModel-FreeTier"))
