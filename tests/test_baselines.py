"""unit test ของ B0 และการประเมินผล ด้วยข้อมูลจำลองขนาดเล็ก   pytest tests/test_baselines.py -v"""
import pandas as pd

from src.baselines.popular import _popularity, run_b0
from src.evaluation import EvalData, evaluate


def _toy() -> EvalData:
    imgs = [f"i{n}" for n in range(6)]
    gt2 = {i: {"G1": 1.0} for i in imgs[:4]} | {i: {"G2": 1.0} for i in imgs[4:]}
    gt1 = {i: {"T1": 1.0} for i in imgs[:4]} | {i: {"T2": 1.0} for i in imgs[4:]}
    gt3 = {i: {"S1": 1.0} for i in imgs[:4]} | {i: {"S2": 1.0} for i in imgs[4:]}
    splits = {"dev": [], "folds": {"0": ["i0", "i4"], "1": ["i1", "i5"], "2": ["i2", "i3"]}}
    return EvalData(
        cfg={}, paths={}, thr=0.5, box_types=["T1", "T2"], gt1=gt1, gt2=gt2, gt3=gt3,
        meta=pd.DataFrame({"image_id": imgs, "single_labeler": [False] * 6}), splits=splits,
        groups=pd.DataFrame({"group_id": ["G1", "G2"]}), skus=pd.DataFrame({"sku": ["S1", "S2"]}),
        fold_of={x: int(k) for k, v in splits["folds"].items() for x in v},
    )


def test_popularity_order():
    gt = {"a": {"G2": 1.0}, "b": {"G2": 0.6, "G1": 0.4}}
    assert _popularity(gt, ["a", "b"], ["G1", "G2", "G3"], 0.5) == ["G2", "G1", "G3"]


def test_b0_uses_train_folds_only():
    data = _toy()
    preds = run_b0(data)
    assert set(preds) == set(data.test_images)
    # fold 2 (i2, i3 = G1): train = i0, i4, i1, i5 -> G1 2 ภาพ, G2 2 ภาพ, เสมอกันแล้วเรียงตามผลรวม r แล้ว ID -> G1
    assert preds["i2"]["L2"][0] == "G1"
    per = evaluate("B0", preds, data)
    assert len(per) == 6 and {"L1_jaccard", "L2_ndcg@5", "L3_hit@1"} <= set(per.columns)
