"""unit test ของเฟส 8 (blind eval) — ไม่ใช้ข้อมูลจริง:  pytest tests/test_blind.py -v"""
import math
import types

import numpy as np
import pandas as pd
import pytest

from src.blind import analyze as AN
from src.blind import make_form as MF
from src.blind.agreement import alpha_ci, krippendorff_alpha


def test_alpha_reference_values():
    # ตัวอย่างใน Krippendorff (2011) "Computing Krippendorff's Alpha-Reliability" — 4 ผู้ประเมิน, 12 หน่วย, มีค่าว่าง
    n = np.nan
    d = np.array([[1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n], [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
                  [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n], [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n]])
    assert krippendorff_alpha(d, "nominal") == pytest.approx(0.743, abs=1e-3)
    assert krippendorff_alpha(d, "ordinal") == pytest.approx(0.815, abs=1e-3)
    assert krippendorff_alpha(d, "interval") == pytest.approx(0.849, abs=1e-3)
    assert krippendorff_alpha(np.array([[1, 2, 0, 1], [1, 2, 0, 1]]), "ordinal") == pytest.approx(1.0)
    assert math.isnan(krippendorff_alpha(np.ones((2, 5)), "ordinal"))          # ค่าเดียวทั้งหมด: ไม่นิยาม
    a, lo, hi = alpha_ci(d, "ordinal", n_boot=200)
    assert lo <= a <= hi


def test_allocate_and_sample():
    assert MF.allocate({"a": 10, "b": 5, "c": 1}, 8) == {"a": 5, "b": 3, "c": 0}
    al = MF.allocate({"cake": 33, "donut": 29, "other": 3}, 20)
    assert sum(al.values()) == 20 and al["cake"] >= al["donut"] >= al["other"]
    imgs = [f"bakery_{i}.jpg" for i in range(1, 61)]
    strata = {x: ["cake", "cookie", "donut"][i % 3] for i, x in enumerate(imgs)}
    s1, s2 = MF.sample_images(imgs, strata, 12, seed=1), MF.sample_images(imgs, strata, 12, seed=1)
    assert s1 == s2 and len(s1) == 12 and len(set(s1)) == 12
    assert pd.Series([strata[x] for x in s1]).value_counts().tolist() == [4, 4, 4]
    assert MF.sample_images(imgs, strata, 12, seed=2) != s1


def _rankings():
    imgs = [f"bakery_{i}.jpg" for i in range(1, 31)]
    groups = [f"G{j}" for j in range(12)]
    rng = np.random.default_rng(0)
    rk = {s: {x: {"L2": list(rng.permutation(groups))} for x in imgs} for s in ("A", "B", "final")}
    rk["B"] = {x: {"L2": rk["A"][x]["L2"][:2] + rk["final"][x]["L2"][:10]} for x in imgs}   # ซ้ำกับระบบอื่นบางส่วน
    return imgs, groups, rk


def test_pool_and_design():
    imgs, groups, rk = _rankings()
    pool = MF.build_pool(rk, imgs[:10], k=3)
    for x in imgs[:10]:
        p = pool[pool.image_id == x]
        tops = {g for s in rk for g in rk[s][x]["L2"][:3]}
        assert set(p.group_id) == tops and p.group_id.is_unique               # กล่องที่หลายระบบแนะนำ แสดงครั้งเดียว
        for s in rk:                                                          # recs ถอดกลับเป็น top-3 ของแต่ละระบบได้
            back = sorted((int(rr.split(":")[1]), g) for g, recs in zip(p.group_id, p.recs) for rr in recs.split(";")
                          if rr.split(":")[0] == s)
            assert [g for _, g in back] == rk[s][x]["L2"][:3]
    pages, key = MF.make_design(pool, imgs[:10], seed=3, n_repeat=2, min_gap=3)
    assert len(pages) == 12 and pages.is_repeat.sum() == 2 and pages.page.tolist() == list(range(1, 13))
    for r in pages[pages.is_repeat].itertuples():
        assert r.page - r.repeat_of > 3                                        # หน้าซ้ำห่างจากหน้าแรกพอ
        a = key[key.page == r.page].group_id.tolist()
        b = key[key.page == r.repeat_of].group_id.tolist()
        assert sorted(a) == sorted(b)
    assert not key[["page", "box"]].duplicated().any()
    p2, k2 = MF.make_design(pool, imgs[:10], seed=3, n_repeat=2, min_gap=3)
    assert k2.equals(key)                                                      # deterministic


def test_resolve_systems(tmp_path):
    R = tmp_path / "results"
    R.mkdir()
    (R / "E1_selection.json").write_text('{"main_models": {"open_weight": {"model": "m4"}}}')
    pd.DataFrame({"method": ["E1_Z1_m4", "E1_Z2_m4", "E1_Z1_m2"], "L2 nDCG@5": [0.45, 0.44, 0.9]}).to_csv(R / "E1_summary.csv", index=False)
    F = tmp_path / "final"
    F.mkdir()
    (F / "m4.yaml").write_text("name: E4_S3_B_m4\n")
    (F / "m2.yaml").write_text("name: E3_B_m2\n")
    s = MF.resolve_systems(["B1", "B_knn", "E1_best", "final", "final:m2"], R, F)
    assert s == {"B1": "B1", "B_knn": "E2_knn_k3", "E1_best": "E1_Z1_m4", "final": "E4_S3_B_m4", "final:m2": "E3_B_m2"}
    with pytest.raises(SystemExit):
        MF.resolve_systems(["E2_knn_k3", "B_knn"], R, F)                          # สองชื่อชี้ผลเดียวกัน


def _key(rk, imgs):
    pool = MF.build_pool(rk, imgs, k=3)
    pages, key = MF.make_design(pool, imgs, seed=0, n_repeat=2, min_gap=2)
    key["box_type"] = "CakeBox"
    key["row_label"] = [MF.row_label(b, "CakeBox", "10 × 10 × 5 ซม.") for b in key.box]
    return pages, key


def test_parse_decode_and_scores(tmp_path):
    imgs, groups, rk = _rankings()
    imgs = imgs[:8]
    pages, key = _key(rk, imgs)
    gt = {x: {g: (1.0 if g in rk["final"][x]["L2"][:3] else 0.0) for g in groups} for x in imgs}
    sim = MF.simulate_responses(key, gt, n_raters=3, seed=1, noise=0.01, rater_bias=0.0)
    p = tmp_path / "form.csv"
    sim.to_csv(p, index=False)
    long, notes = AN.load_responses([p])
    assert set(long.rater) == {"SIM1", "SIM2", "SIM3"} and long.rating.notna().all() and not notes
    dec = AN.decode(long, key)
    assert len(dec) == 3 * len(key)
    # คนที่ตอบซ้ำ: ใช้ครั้งล่าสุด
    again = sim.iloc[[0]].copy()
    again["Timestamp"] = "2026/12/31 10:00:00"
    again.iloc[0, 3:] = MF.COLUMNS[0]
    p2 = tmp_path / "late.csv"
    again.to_csv(p2, index=False)
    long2, notes2 = AN.load_responses([p, p2])
    assert notes2 and (long2[long2.rater == "SIM1"].rating == 0).all()
    items = AN.item_scores(dec)
    sd = AN.system_scores(items, rk, imgs, k=3)
    m = sd.groupby("system")["H@3"].mean()
    assert m["final"] == pytest.approx(1.0) and m["final"] > m["A"]            # คะแนนจำลองตาม GT = top-3 ของ final
    assert sd[sd.system == "final"]["H-nDCG@3"].eq(1.0).all()
    fr = AN.friedman(sd, ["A", "B", "final"])
    assert fr["p"] < 0.05 and 0 < fr["W"] <= 1
    pw = AN.pairwise(sd, AN.primary_pairs(["A", "B", "final"]), n_boot=500)
    assert list(pw["คู่"]) == ["final − A", "final − B"] and (pw["diff"] > 0).all()
    rel = AN.reliability(dec, n_boot=100)
    assert rel.set_index("ระดับ").loc["ordinal", "alpha"] > 0.95
    intra = AN.intra_rater(dec)
    assert (intra["ตรงกัน %"] == 100).all()
    rho, tab = AN.human_vs_gt(items, gt)
    assert rho["rho"] > 0.9


def test_form_script_and_long_format(tmp_path):
    meta = [{"page": 1, "file": "page_01.jpg", "title": MF.grid_title(1), "rows": ["กล่อง 1 · x", "กล่อง 2 · y"]}]
    gs = MF.build_form_gs(meta, "blindform_t", "title", "desc")
    assert "function buildForm" in gs and "blindform_t" in gs and MF.COLUMNS[2] in gs
    assert AN._GRID.match(f"{MF.grid_title(12)} [กล่อง 3 · กล่องเค้ก · 1 × 2 × 3 ซม.]").groups() == ("12", "3")
    p = tmp_path / "rater_x.csv"
    pd.DataFrame({"rater": ["x", "x"], "page": [1, 1], "box": [1, 2], "rating": [2, 0]}).to_csv(p, index=False)
    long, _ = AN.load_responses([p])
    assert long.rater.tolist() == ["X", "X"] and long.rating.tolist() == [2, 0]
    assert MF.size_text_th(10, 20, 5, "") == "10 × 20 × 5 ซม." and MF.size_text_th(1, 1, 1, "invalid") == "ไม่ระบุขนาด"


def test_render_page(tmp_path):
    from PIL import Image
    d = tmp_path / "d.jpg"
    Image.new("RGB", (640, 480), (200, 150, 100)).save(d)
    boxes = []
    for i in range(1, 6):
        b = tmp_path / f"b{i}.jpg"
        Image.new("RGB", (300, 200), (50 * i, 100, 100)).save(b)
        boxes.append((i, b, f"{i} × 2 × 3 cm"))
    out = MF.render_page(d, boxes + [(6, tmp_path / "missing.jpg", "n/a")], tmp_path / "p.jpg", cols=4)
    im = Image.open(out)
    assert im.width == 1480 and im.height > 640
