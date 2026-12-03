"""unit test ของ metrics และ stats (เฟส 2): ตัวอย่างเล็กที่คำนวณมือได้   pytest tests/test_metrics.py -v"""
import math

import numpy as np
import pytest

from src.metrics import (example_f1, hit_at_k, jaccard, macro_f1, micro_f1, mrr, ndcg_at_k, precision_at_k,
                         ranking_metrics, recall_at_k)
from src.stats import bootstrap_ci, holm, mcnemar_p, paired_bootstrap, wilcoxon_p

REL = {"a": 1.0, "b": 0.5, "c": 0.25}          # r ของแต่ละรายการ; positive (r >= 0.5) = {a, b}


def test_perfect_ranking_is_one():
    m = ranking_metrics(["a", "b", "c", "x"], REL, thr=0.5, ks=(1, 3))
    assert m["hit@1"] == 1 and m["mrr"] == 1
    assert m["ndcg@3"] == pytest.approx(1.0)
    assert m["r@3"] == 1.0 and m["p@1"] == 1.0


def test_all_wrong_is_zero():
    m = ranking_metrics(["x", "y", "z"], REL, thr=0.5, ks=(1, 3))
    assert m["hit@3"] == 0 and m["p@3"] == 0 and m["r@3"] == 0 and m["mrr"] == 0
    assert m["ndcg@3"] == 0


def test_known_ndcg():
    # ranking c, a: DCG = 0.25/log2(2) + 1.0/log2(3) ; IDCG@2 = 1.0 + 0.5/log2(3)
    expected = (0.25 + 1.0 / math.log2(3)) / (1.0 + 0.5 / math.log2(3))
    assert ndcg_at_k(["c", "a"], REL, 2) == pytest.approx(expected)


def test_precision_recall_mrr():
    pos = {"a", "b"}
    assert precision_at_k(["x", "a", "y", "b"], pos, 4) == 0.5
    assert recall_at_k(["x", "a"], pos, 2) == 0.5
    assert mrr(["x", "y", "b"], pos) == pytest.approx(1 / 3)
    assert hit_at_k(["x", "y", "b"], pos, 2) == 0


def test_no_positive_is_nan():
    m = ranking_metrics(["a"], {"a": 0.2}, thr=0.5, ks=(1,))
    assert math.isnan(m["hit@1"]) and math.isnan(m["mrr"])
    assert m["ndcg@1"] == pytest.approx(1.0)            # ยังมี r > 0 จึงคำนวณ nDCG ได้
    assert math.isnan(ndcg_at_k(["a"], {}, 1))


def test_set_metrics_and_f1():
    assert jaccard({"A"}, {"A", "B"}) == 0.5
    assert example_f1({"A"}, {"A", "B"}) == pytest.approx(2 / 3)
    preds = [{"A"}, {"A"}, {"B"}]
    trues = [{"A"}, {"B"}, {"B"}]
    # A: TP1 FP1 FN0 -> F1 2/3 ; B: TP1 FP0 FN1 -> F1 2/3
    assert macro_f1(preds, trues, ["A", "B", "C"]) == pytest.approx(2 / 3)   # C ไม่ปรากฏเลย ไม่นับ
    assert micro_f1(preds, trues, ["A", "B"]) == pytest.approx(2 / 3)


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(0).normal(0.5, 0.1, 200)
    est, lo, hi = bootstrap_ci(v, n_boot=2000)
    assert lo < est < hi and est == pytest.approx(v.mean())


def test_paired_tests():
    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 0], dtype=float)
    b = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0], dtype=float)
    pb = paired_bootstrap(a, b, n_boot=2000)
    assert pb["diff"] == pytest.approx(0.7) and pb["lo"] > 0
    assert mcnemar_p(a, b) == pytest.approx(2 * 0.5 ** 7)     # 7 คู่ที่ต่างกัน ไปทางเดียวทั้งหมด
    assert mcnemar_p(a, a) == 1.0
    assert wilcoxon_p(a, a) == 1.0


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm([0.5, float("nan")])[0] == 0.5
