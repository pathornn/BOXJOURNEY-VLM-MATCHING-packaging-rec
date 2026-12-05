"""unit test ของเครื่องมือเฟส 4 (E1):  pytest tests/test_e1.py -v"""
import pandas as pd

from src import e1_tools as E


def _configs(tmp_path, models=("m-small", "api-x")):
    d = tmp_path / "configs" / "E1"
    d.mkdir(parents=True)
    for m in models:
        for z in ("z1", "z2", "z3"):
            (d / f"{z}_{m}.yaml").write_text(f"name: E1_{z.upper()}_{m}\nmodel: {m}\n", encoding="utf-8")
    return tmp_path


def test_names_and_planned_pairs(tmp_path, monkeypatch):
    monkeypatch.chdir(_configs(tmp_path))
    assert E.e1_names("m-small") == {"Z1": "E1_Z1_m-small", "Z2": "E1_Z2_m-small", "Z3": "E1_Z3_m-small"}
    avail = ["B0", "B1", "E1_Z1_m-small", "E1_Z2_m-small", "E1_Z3_m-small", "E1_Z2_api-x"]
    pairs = E.planned_pairs(["m-small", "api-x"], avail)
    got = {(a, b) for a, b, _ in pairs}
    assert ("E1_Z2_m-small", "B0") in got and ("E1_Z2_m-small", "E1_Z1_m-small") in got
    assert ("E1_Z1_m-small", "E1_Z3_m-small") in got
    assert ("E1_Z2_api-x", "B0") in got and ("E1_Z2_api-x", "E1_Z1_api-x") not in got   # Z1 ของ api ยังไม่มี


def test_choose_main_picks_best_per_backend():
    summ = pd.DataFrame({"model": ["a", "b", "c", "a"], "Z": ["Z2", "Z2", "Z2", "Z1"], "L2 nDCG@5": [0.40, 0.45, 0.50, 0.9]})
    cfg = {"models": {"a": {"backend": "vllm"}, "b": {"backend": "vllm"}, "c": {"backend": "api"}}}
    out = E.choose_main(summ, cfg)
    assert out["open_weight"]["model"] == "b" and out["api"]["model"] == "c"            # ใช้ Z2 เท่านั้น


def test_wall_log_roundtrip(tmp_path):
    p = tmp_path / "t.csv"
    E.log_wall(p, "m", "Z1", 0, 120.0, 35, "T4", 2)
    E.log_wall(p, "m", "Z1", 1, 0.5, 0, "T4", 2)                                         # รอบที่ไม่มีภาพต้องรัน ไม่นับ
    w = E.wall_table(p)
    assert len(w) == 1 and w.seconds.iloc[0] == 120.0


def test_needs_retry_transient_only():
    from run_experiment import needs_retry
    assert needs_retry({"ok": False, "errors": []})
    assert needs_retry({"ok": True, "errors": ["stage3 perm 1: InternalServerError: Error code: 503"]})
    assert needs_retry({"ok": True, "errors": ["stage3 perm 0: APITimeoutError: Request timed out."]})
    assert not needs_retry({"ok": True, "errors": ["stage3 perm 2: ValueError: JSON ผิดรูปแบบหลังลองซ้ำ 2 ครั้ง"]})
    assert not needs_retry({"ok": True, "errors": []})
