"""unit test ของสคริปต์เฟส 1 (รันได้โดยไม่ต้องมีข้อมูลจริง):  pytest tests/test_data.py -v"""
import pandas as pd
import pytest

from src.data.build_ground_truth import build, check_against_labeled_df, per_expert_labels
from src.data.common import key_to_image_id, natural_key, parse_size, size_flag
from src.data.make_sizes import combine
from src.data.make_splits import make_splits, validate
from src.data.merge_dessert_tags import merge


def test_parse_size_and_flag():
    assert parse_size("40.00x21.50x3.00") == (40.0, 21.5, 3.0)
    assert parse_size("abc") is None
    assert size_flag((1.0, 1.0, 1.0)) == "invalid"
    assert size_flag((25.5, 3.2, 4.0)) == "check"
    assert size_flag((31.2, 29.7, 0.8)) == ""          # กล่องแบนถือว่าปกติ
    assert size_flag(None) == "invalid"


def test_key_and_sort():
    assert key_to_image_id("bakery_47__dot__jpg") == "bakery_47.jpg"
    assert sorted(["bakery_10.jpg", "bakery_2.jpg"], key=natural_key) == ["bakery_2.jpg", "bakery_10.jpg"]


@pytest.fixture
def toy():
    user_state = [
        {"username": "u1", "labels": {"img_1__dot__jpg": ["A1", "A2"], "img_2__dot__jpg": ["B1"]}},
        {"username": "u2", "labels": {"img_1__dot__jpg": ["A1"], "img_2__dot__jpg": []}},
        {"username": "u3", "labels": {"img_1__dot__jpg": ["B1"]}},
    ]
    skus = pd.DataFrame({"sku": ["A1", "A2", "B1"], "box_type": ["TA", "TA", "TB"], "group_id": ["G1", "G1", "G2"]})
    return per_expert_labels(user_state), skus


def test_ground_truth_levels(toy):
    labels, skus = toy
    gts, meta, unknown = build(labels, skus, thr=0.5)
    assert unknown == []
    m = meta.set_index("image_id")
    assert m.loc["img_1.jpg", "n_labelers"] == 3 and m.loc["img_2.jpg", "n_labelers"] == 2
    l3 = gts[3].set_index(["image_id", "sku"])
    assert l3.loc[("img_1.jpg", "A1"), "r"] == pytest.approx(2 / 3)
    assert not l3.loc[("img_1.jpg", "A2"), "positive"]               # 1/3 < 0.5
    l2 = gts[2].set_index(["image_id", "group_id"])
    assert l2.loc[("img_1.jpg", "G1"), "votes"] == 2                   # u1 เลือก A1+A2 นับเป็น 1 โหวตของกลุ่ม
    l1 = gts[1].set_index(["image_id", "box_type"])
    assert l1.loc[("img_2.jpg", "TB"), "r"] == pytest.approx(0.5)      # รายการว่างของ u2 นับเป็นผู้เลเบล
    assert l1.loc[("img_2.jpg", "TB"), "positive"]


def test_labeled_df_check(toy):
    labels, _ = toy
    ok = pd.DataFrame({"ID": ["img_1.jpg", "img_2.jpg"], "A1": [2, 0], "A2": [1, 0], "B1": [1, 1]})
    assert check_against_labeled_df(labels, ok) == []
    bad = ok.assign(A1=[1, 0])
    assert len(check_against_labeled_df(labels, bad)) == 1


def test_merge_tags():
    ids = ["x1", "x2", "x3"]
    a = pd.Series({"x1": "cake", "x2": "cookie", "x3": "donut"})
    b = pd.Series({"x1": "cake", "x2": "bread", "x3": "donut"})
    df, st = merge(a, b, None, ids)
    assert st["to_adjudicate"] == 1 and st["final_tagged"] == 2
    df, st = merge(a, b, pd.Series({"x2": "bread"}), ids)
    assert st["final_tagged"] == 3 and df.set_index("image_id").loc["x2", "dessert_type"] == "bread"


def test_splits_disjoint_and_complete():
    n = 201
    meta = pd.DataFrame({"image_id": [f"b_{i}.jpg" for i in range(n)], "n_labelers": [1 if i < 20 else 3 for i in range(n)]})
    cats = ["cake", "cookie", "donut", "bread", "cupcake", "pie_tart", "macaron", "other"]
    tags = pd.Series({r: cats[i % 7] if i != 5 else "macaron" for i, r in enumerate(meta.image_id)})
    sp = make_splits(meta, tags, dev_size=30, min_labelers=2, n_folds=5, seed=42)
    assert len(sp["dev"]) == 30
    assert all(meta.set_index("image_id").loc[sp["dev"], "n_labelers"] >= 2)
    validate(sp, set(meta.image_id))
    sp2 = make_splits(meta, tags, dev_size=30, min_labelers=2, n_folds=5, seed=42)
    assert sp == sp2                                                     # ทำซ้ำได้ด้วย seed เดิม


def test_sizes_combine():
    a = pd.DataFrame({"W": [10, 4], "L": [12, 4], "H": [5, 2]}, index=["x1", "x2"])
    b = pd.DataFrame({"W": [8, 4], "L": [12, 6], "H": [5, 2]}, index=["x1", "x2"])
    df, st = combine(a, b, ["x1", "x2"], noise=0.2, seed=42)
    r = df.set_index("image_id")
    assert r.loc["x1", "W"] == 9 and r.loc["x1", "abs_diff_W"] == 2
    assert st["complete"] == 2
    assert ((r.W_noisy / r.W).between(0.8, 1.2)).all()
