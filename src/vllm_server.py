"""เปิด/ปิด vLLM server ใน Colab จากค่าใน config.yaml — ใช้ได้กับ VLM open-weight ทุกตัว (เพิ่มโมเดลใหม่ = เพิ่ม entry ใน config)

ค่าต่อโมเดลใน config.yaml (models.<ชื่อ>) — ใส่เฉพาะที่ต่างจากค่าเริ่มต้น:
    backend: vllm                  # ต้องเป็น vllm
    model_id: "Qwen/Qwen3-VL-4B-Instruct"
    vllm_dtype: auto               # (ไม่บังคับ) ไม่ใส่ = กติกาเดียวกับ E1/E2: T4 -> float16, GPU อื่น -> auto (bf16)
                                   # ช่อง dtype เดิมใน config ไม่ถูกใช้ที่นี่ เพื่อให้ตัวเลขเทียบกับผล E2 ได้ (L4 รันด้วย auto)
    max_model_len: 16384           # T4 ใช้ 12288 ถ้าไม่ตั้ง
    limit_images: 8                # ภาพต่อ call (few-shot k = 5 ใช้ 7)
    gpu_memory_utilization: 0.90
    trust_remote_code: false       # บางโมเดล (เช่น InternVL, MiniCPM-V) ต้องเป็น true
    vllm_args: []                  # flag เพิ่มเติม เช่น ["--chat-template", "..."]
    min_gpu_gb: 16                 # (ไม่บังคับ) เตือนถ้า GPU เล็กกว่านี้

ใช้:
    from src import vllm_server as V
    info = V.ensure("qwen3vl-4b")          # เปิด (หรือใช้ตัวที่เปิดอยู่ถ้าเป็นโมเดลเดียวกัน) -> {"model_id", "gpu", "workers", ...}
    V.stop()
"""
from __future__ import annotations

import json
import subprocess
import time
import urllib.request

import yaml

PORT = 8000
LOG = "/content/vllm.log"


def model_cfg(model: str, config: str = "config.yaml") -> dict:
    m = (yaml.safe_load(open(config, encoding="utf-8")).get("models") or {}).get(model)
    if not m:
        raise KeyError(f"ไม่มีโมเดล {model} ใน {config}")
    if m.get("backend") != "vllm":
        raise ValueError(f"{model}: backend = {m.get('backend')} (ต้องเป็น vllm)")
    return m


def open_weight_models(config: str = "config.yaml", include_retired: bool = False) -> list[str]:
    ms = yaml.safe_load(open(config, encoding="utf-8")).get("models") or {}
    return [k for k, v in ms.items() if isinstance(v, dict) and v.get("backend") == "vllm"
            and (include_retired or not v.get("retired"))]


def health(port: int = PORT) -> bool:
    try:
        return urllib.request.urlopen(f"http://localhost:{port}/health", timeout=2).status == 200
    except Exception:
        return False


def served_model(port: int = PORT) -> str | None:
    try:
        return json.load(urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=3))["data"][0]["id"]
    except Exception:
        return None


def stop() -> None:
    subprocess.run(["pkill", "-9", "-f", "vllm serve"], check=False)
    time.sleep(5)


def gpu_name() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except ImportError:
        return ""


def build_cmd(m: dict, gpu: str, port: int = PORT, low_ram: bool = True) -> list[str]:
    t4 = "T4" in gpu
    dtype = str(m.get("vllm_dtype") or ("float16" if t4 else "auto"))
    cmd = ["vllm", "serve", m["model_id"], "--dtype", dtype,
           "--max-model-len", str(m.get("max_model_len", 12288 if t4 else 16384)),
           "--limit-mm-per-prompt", json.dumps({"image": int(m.get("limit_images", 8))}),
           "--gpu-memory-utilization", str(m.get("gpu_memory_utilization", 0.90)),
           "--max-num-seqs", str(m.get("max_num_seqs", 2 if t4 else 4)), "--port", str(port)]
    if t4:
        cmd.append("--enforce-eager")
    if m.get("trust_remote_code"):
        cmd.append("--trust-remote-code")
    if low_ram:
        cmd += ["--mm-processor-cache-gb", "0"]         # กัน RAM ฝั่ง CPU เต็ม (Colab มี RAM น้อย)
    cmd += [str(x) for x in (m.get("vllm_args") or [])]
    return cmd


def _start(cmd: list[str], log: str, timeout_s: int) -> bool:
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if health():
            print(f"vLLM พร้อม ({time.time() - t0:.0f}s)")
            return True
        if proc.poll() is not None:
            return False
        if int(time.time() - t0) % 60 < 5 and time.time() - t0 > 10:
            print(f"กำลังโหลดโมเดล... ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(5)
    raise RuntimeError(f"vLLM หมดเวลารอ {timeout_s}s — ดู {log}")


def recommended_workers(gpu: str) -> int:
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except ImportError:
        ram = 32e9
    return 1 if ("T4" in gpu and ram < 20e9) else (2 if "T4" in gpu else 4)


def ensure(model: str, config: str = "config.yaml", restart: bool = False, low_ram: bool = True, log: str = LOG,
           timeout_s: int = 1200) -> dict:
    m = model_cfg(model, config)
    gpu = gpu_name()
    if not gpu:
        raise RuntimeError("ไม่มี GPU — Runtime → Change runtime type")
    if m.get("min_gpu_gb"):
        import torch
        gb = torch.cuda.get_device_properties(0).total_memory / 1e9
        if gb < float(m["min_gpu_gb"]):
            print(f"⚠ {model} แนะนำ GPU ≥ {m['min_gpu_gb']} GB แต่มี {gb:.0f} GB")
    if restart or (health() and served_model() != m["model_id"]):
        stop()
    if health():
        print("ใช้ vLLM ที่เปิดอยู่:", served_model())
    else:
        stop()
        cmd = build_cmd(m, gpu, low_ram=low_ram)
        print("เปิด:", " ".join(cmd))
        if not _start(cmd, log, timeout_s):
            txt = open(log, encoding="utf-8", errors="ignore").read()
            if low_ram and "mm-processor-cache-gb" in txt and ("unrecognized" in txt or "no such option" in txt):
                print("vLLM เวอร์ชันนี้ไม่รู้จัก --mm-processor-cache-gb -> เปิดใหม่โดยไม่ใช้ flag")
                if not _start(build_cmd(m, gpu, low_ram=False), log, timeout_s):
                    raise RuntimeError("vLLM หยุดทำงาน:\n" + "\n".join(open(log).read().splitlines()[-20:]))
            else:
                err = [l for l in txt.splitlines() if "Error" in l or "ERROR" in l][-15:]
                raise RuntimeError("vLLM หยุดทำงาน:\n" + "\n".join(err or txt.splitlines()[-20:]))
    return {"model": model, "model_id": m["model_id"], "gpu": gpu, "workers": recommended_workers(gpu)}
