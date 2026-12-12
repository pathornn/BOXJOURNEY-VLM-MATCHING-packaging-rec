"""unit test ของรายชื่อโมเดล + คำสั่ง vLLM + ไฟล์การทดลองของโมเดลใหม่:  pytest tests/test_models.py -v"""
import json
from pathlib import Path

import pytest
import yaml

from src import models as MD
from src import vllm_server as V
from src.pipeline import resolve_config

NEW = ["gemma4-e4b", "internvl2.5-4b", "ovis2-4b"]


def test_experiment_models_from_config():
    ms = MD.experiment_models()
    assert ms == ["qwen3vl-4b", *NEW]
    assert "qwen3vl-2b" not in ms and "phi3.5-vision" not in ms             # ตัดออก ธ.ค. 2569
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert "api-main" not in ms and "qwen3vl-8b" not in ms
    for m in ms:
        assert cfg["models"][m]["backend"] == "vllm" and "_" not in m
        assert MD.color(m) and MD.label(m)


def test_build_cmd_per_model_settings():
    def cmd(m, gpu="NVIDIA L4"):
        return V.build_cmd(V.model_cfg(m), gpu)

    def arg(c, flag):
        return c[c.index(flag) + 1]

    q = cmd("qwen3vl-4b")                                   # Qwen เหมือนที่ใช้ใน E1–E3
    assert arg(q, "--dtype") == "auto" and arg(q, "--max-model-len") == "16384"
    assert json.loads(arg(q, "--limit-mm-per-prompt")) == {"image": 8}
    assert "--trust-remote-code" not in q and "--mm-processor-kwargs" not in q
    assert arg(cmd("qwen3vl-4b", "Tesla T4"), "--dtype") == "float16"
    g = cmd("gemma4-e4b")
    assert arg(g, "--dtype") == "bfloat16" and json.loads(arg(g, "--limit-mm-per-prompt")) == {"image": 8, "audio": 0}
    iv = cmd("internvl2.5-4b")
    assert "--trust-remote-code" in iv and json.loads(arg(iv, "--hf-overrides")) == {"max_dynamic_patch": 6}
    assert "--mm-processor-kwargs" not in iv and json.loads(arg(iv, "--limit-mm-per-prompt")) == {"image": 8, "video": 0}
    assert arg(iv, "--max-model-len") == "32768"
    assert "--trust-remote-code" in cmd("ovis2-4b")
    ph = cmd("phi3.5-vision")
    assert "--trust-remote-code" in ph and json.loads(arg(ph, "--mm-processor-kwargs")) == {"num_crops": 4}


def test_configs_exist_for_all_models_and_match_reference():
    ref = MD.REF_MODEL
    for m in MD.experiment_models():
        files = ([Path("configs/E1") / f"{z}_{m}.yaml" for z in MD.E1_FILES] +
                 [Path("configs/E2") / f"{f}_{m}.yaml" for f in MD.E2_FILES] +
                 [Path("configs/E3") / f"retrieval_k3_{c}_{m}.yaml" for c in ("R", "D", "B", "DB")] +
                 [Path("configs/E4") / f"{s}_{c}_{m}.yaml" for s in ("S0", "S2") for c in ("R", "D", "B", "DB")])
        for f in files:
            assert f.exists(), f
            d = yaml.safe_load(f.read_text(encoding="utf-8"))
            assert d["model"] == m and d["name"].endswith(f"_{m}")
            r = yaml.safe_load(Path(str(f).replace(m, ref)).read_text(encoding="utf-8"))
            assert {k: v for k, v in d.items() if k not in ("name", "model")} == \
                   {k: v for k, v in r.items() if k not in ("name", "model")}, f
    assert not [p for p in Path("configs/E4").glob("*.yaml") if not p.name.startswith(("S0_", "S2_"))]


def test_excluded_models_have_no_active_configs():
    """qwen3vl-2b / phi3.5-vision ตัดออกแล้ว: ไม่มีไฟล์ค่าตั้งในโฟลเดอร์ที่ notebook ใช้ (เก็บไว้ที่ configs/excluded/)"""
    for m in ("qwen3vl-2b", "phi3.5-vision"):
        assert m not in MD.experiment_models()
        for d in ("E1", "E2", "E3", "E4", "final"):
            assert not [p for p in Path("configs", d).glob("*.yaml") if m in p.name], (d, m)


def test_ensure_configs_clones_without_overwrite(tmp_path, monkeypatch):
    repo = Path.cwd()
    monkeypatch.chdir(tmp_path)
    for d in ("E1", "E2"):
        (tmp_path / "configs" / d).mkdir(parents=True)
        for f in (repo / "configs" / d).glob(f"*_{MD.REF_MODEL}.yaml"):
            (tmp_path / "configs" / d / f.name).write_text(f.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "prompts").symlink_to(repo / "prompts")
    w = MD.ensure_configs(["newvlm"], e3=False, e4=False)
    assert len(w) == len(MD.E1_FILES) + len(MD.E2_FILES)
    assert MD.ensure_configs(["newvlm"], e3=False, e4=False) == []
    d = yaml.safe_load((tmp_path / "configs/E2/retrieval_k3_newvlm.yaml").read_text(encoding="utf-8"))
    assert d["name"] == "E2_retrieval_k3_newvlm" and d["few_shot"] == {"k": 3, "selection": "retrieval"}
    base = {"pipeline": {"tau": 0.7, "K": 16, "top_n": 10, "permutations": 3}}
    assert resolve_config(str(tmp_path / "configs/E1/z1_newvlm.yaml"), base)["model"] == "newvlm"
    (tmp_path / "c.yaml").write_text("experiment_models: [bad_name]\nmodels: {bad_name: {backend: vllm}}\n")
    with pytest.raises(ValueError):                         # "_" ในชื่อโมเดลทำให้แยกชื่อการทดลองผิด
        V.experiment_models(str(tmp_path / "c.yaml"))


def test_final_configs_are_e3_cell_plus_s2():
    for m, cell in (("qwen3vl-4b", "D"),):
        d = yaml.safe_load(Path(f"configs/final/{m}.yaml").read_text(encoding="utf-8"))
        assert d["name"] == f"E4_S2_{cell}_{m}" and d["size"] == {"filter": True} and d["stage1"]["prompt"] == "stage1_fs_v1"


def test_vllm_models_point_to_local_server():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    for m in MD.experiment_models():                        # ไม่มี base_url -> OpenAI client ส่งไป api.openai.com (401)
        assert cfg["models"][m].get("base_url") == "http://localhost:8000/v1", m


def test_letterbox_makes_uniform_square():
    from PIL import Image
    from src.vlm_client import _letterbox

    a, b = _letterbox(Image.new("RGB", (300, 120), (0, 0, 0)), 896), _letterbox(Image.new("RGB", (90, 400), (0, 0, 0)), 896)
    assert a.size == b.size == (896, 896)
    assert a.getpixel((448, 5)) == (255, 255, 255) and a.getpixel((448, 448)) == (0, 0, 0)   # ขอบขาว เนื้อภาพอยู่กลาง
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    assert cfg["models"]["ovis2-4b"]["image_square"] == 896 and not cfg["models"]["qwen3vl-4b"].get("image_square")
