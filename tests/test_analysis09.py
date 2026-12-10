"""unit test ของตัวช่วย notebook 09 (ไม่ต้องใช้ GPU/ข้อมูลจริง):  pytest tests/test_analysis09.py -v"""
import numpy as np
import pandas as pd

from src import analysis09 as A


def _df():
    return pd.DataFrame({
        "image_id": ["a", "b", "c", "d"],
        "L1_pred": ["CakeBox", "SnackBox;CookieBagBox", "CakeBox", "FlatPastryBox"],
        "L1_true": ["CakeBox", "SnackBox", "FlatPastryBox", "FlatPastryBox"],
        "L2_ndcg@5": [1.0, 0.5, 0.0, 0.5],
    })


def test_names_final_follows_e3_cell():
    n = A.names("qwen3-vl-4b", "DB")
    assert n["Z1"] == "E1_Z1_qwen3-vl-4b"
    assert n["E3_R"] == "E2_retrieval_k3_qwen3-vl-4b"          # R = ภาพดิบ = ผล E2 เดิม
    assert n["E3_sel"] == "E3_retrieval_k3_DB_qwen3-vl-4b"
    assert n["final"] == "E4_S2_DB_qwen3-vl-4b"


def test_mean_ci_per_image_metric():
    est, lo, hi = A.mean_ci(_df(), "L2_ndcg@5", n_boot=500)
    assert est == 0.5
    assert 0.0 <= lo <= est <= hi <= 1.0


def test_mean_ci_macro_f1_is_corpus_level():
    est, lo, hi = A.mean_ci(_df(), "L1_macro_f1", n_boot=200)
    # คิดทั้งชุด ไม่ใช่เฉลี่ยรายภาพ: Cake P=.5 R=1 → .667, Flat P=1 R=.5 → .667, Snack 1, CookieBag 0
    assert abs(est - (2 / 3 + 2 / 3 + 1 + 0) / 4) < 1e-9
    assert lo <= est <= hi


def test_gini_and_parse_ci():
    assert A.gini([1, 1, 1, 1]) == 0.0
    assert A.gini([0, 0, 0, 10]) > 0.7
    assert A.parse_ci("[-0.003, 0.027]") == (-0.003, 0.027)


def test_spread_keeps_order_and_gap():
    y = A.spread([0.50, 0.505, 0.507, 0.40], 0.01)
    assert y[3] == 0.40 and y[0] == 0.50
    assert y[1] - y[0] >= 0.01 - 1e-12 and y[2] - y[1] >= 0.01 - 1e-12
