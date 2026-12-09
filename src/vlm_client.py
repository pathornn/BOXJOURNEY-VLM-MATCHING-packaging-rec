import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import APIError, OpenAI, RateLimitError

try:
    import torch
except ImportError:
    torch = None


_LOG_LOCK = threading.Lock()


class CacheMiss(RuntimeError):
    """ใช้กับ cache_only=True: คำถามนี้ไม่มีใน cache (ใช้ตรวจว่ารันซ้ำจาก cache ได้ครบ)"""


class QuotaExhausted(RuntimeError):
    """API แจ้งว่าโควตารายวันหมด — หยุดทั้งรอบ (ส่งต่อก็เสียเปล่า) แล้วค่อยรันต่อวันถัดไป/หลังเพิ่มโควตา"""


_RATE_LOCK = threading.Lock()
_NEXT_SLOT: dict[str, float] = {}


def _throttle(model: str, rpm: float | None) -> None:
    """เว้นระยะคำขอให้ไม่เกิน rpm คำขอ/นาที ต่อโมเดล (ใช้ได้กับหลาย thread)"""
    if not rpm:
        return
    gap = 60.0 / float(rpm)
    with _RATE_LOCK:
        now = time.time()
        slot = max(now, _NEXT_SLOT.get(model, 0.0))
        _NEXT_SLOT[model] = slot + gap
    if slot > now:
        time.sleep(slot - now)


def _is_daily_quota(err: Exception) -> bool:
    t = str(err)
    return "PerDay" in t or "per day" in t.lower() or "RequestsPerDay" in t


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_gpu_name() -> str:
    if torch is not None and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def _encode_image(img_input) -> tuple[str, str]:
    """รับ path ของไฟล์ภาพ หรือ PIL.Image แล้วแปลงเป็น (data_url, sha256_hash)"""
    if isinstance(img_input, (str, Path)):
        path = Path(img_input)
        raw_bytes = path.read_bytes()
        mime, _ = mimetypes.guess_type(str(path))
        mime = mime or "image/jpeg"
    else:
        buf = io.BytesIO()
        img_input.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        mime = "image/png"

    b64 = base64.b64encode(raw_bytes).decode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
    return f"data:{mime};base64,{b64}", digest


def _letterbox(img_input, side: int):
    """เติมขอบขาวให้เป็นสี่เหลี่ยมจัตุรัสแล้วย่อ/ขยายเป็น side x side (ไม่ตัด ไม่บิดสัดส่วน)
    ใช้กับโมเดลที่ vLLM รับหลายภาพต่อ call ได้ก็ต่อเมื่อทุกภาพแบ่งส่วนเท่ากัน (Ovis2: จำนวนส่วนขึ้นกับสัดส่วนภาพ)"""
    from PIL import Image

    im = (Image.open(img_input) if isinstance(img_input, (str, Path)) else img_input).convert("RGB")
    n = max(im.size)
    canvas = Image.new("RGB", (n, n), (255, 255, 255))
    canvas.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
    return canvas.resize((side, side), Image.BICUBIC)


def _extract_json(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def _write_log(log_path: Path, record: dict) -> None:
    with _LOG_LOCK:          # เรียกพร้อมกันหลาย thread ได้ (run_experiment --workers)
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(record, ensure_ascii=False) + "\n")
            lf.flush()


def ask(
    model: str,
    images: list,
    prompt: str,
    schema: dict | None = None,
    run_id: str = "default",
    meta: dict | None = None,
    use_cache: bool = True,
    config_path: str = "config.yaml",
    cache_tag: str | None = None,
    prompt_version: str | None = None,
    cache_only: bool = False,
) -> dict | str:
    """cache_tag: ใส่เมื่อต้องการเรียกซ้ำคำถามเดิมโดยไม่ใช้ cache เดิม (เช่น "rep1" สำหรับวัดความคงที่)
    prompt_version: ระบุเวอร์ชัน prompt ของ call นี้ (ไม่ใส่ = ใช้ค่าใน config.yaml)
    cache_only: ไม่เรียกโมเดลจริง ถ้าไม่มีใน cache ให้ raise CacheMiss
    ถ้าไม่ใส่ cache_tag/prompt_version cache key เหมือนเวอร์ชันก่อนทุกประการ (cache เดิมใช้ต่อได้)"""
    cfg = load_config(config_path)
    m_cfg = cfg["models"][model]
    seed = cfg.get("seed", 42)
    prompt_version = prompt_version or cfg.get("prompt_version", "v1")
    runs_dir = Path(cfg["paths"]["runs"])
    cache_dir = runs_dir / "cache"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    encoded_images = []
    image_hashes = []
    image_labels = []
    square = int(m_cfg.get("image_square") or 0)    # config.yaml -> image_square (เฉพาะบางโมเดล เช่น Ovis2)
    for img in images:
        data_url, digest = _encode_image(_letterbox(img, square) if square else img)
        encoded_images.append(data_url)
        image_hashes.append(digest)
        image_labels.append(str(img) if isinstance(img, (str, Path)) else f"pil:{digest}")

    # สร้าง Cache Key จาก model_id + prompt_version + prompt + ภาพ + schema
    payload = {
        "model_id": m_cfg["model_id"],
        "prompt_version": prompt_version,
        "prompt": prompt,
        "image_hashes": image_hashes,
        "schema": schema,
        "seed": seed,
    }
    if cache_tag is not None:
        payload["cache_tag"] = cache_tag
    cache_payload = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
    )
    cache_key = hashlib.sha256(cache_payload.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{cache_key}.json"

    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        if cached.get("error"):          # call ที่เคยล้ม (JSON ผิดรูปแบบหลัง retry) ให้ผลเดิม — รันซ้ำจาก cache ได้ตัวเลขเดิม
            raise ValueError(f"(cache) JSON ผิดรูปแบบ: {str(cached.get('raw_response'))[:200]}")
        return cached["parsed"] if schema else cached["raw_response"]
    if cache_only:
        raise CacheMiss(f"ไม่มีใน cache: {image_labels} ({model}, {prompt_version})")

    api_key = (
        "EMPTY"
        if m_cfg["backend"] == "vllm"
        else os.environ.get(m_cfg.get("api_key_env", "VLM_API_KEY"), "")
    )
    if m_cfg["backend"] != "vllm" and not api_key:
        raise RuntimeError(f"ไม่พบ API key ใน environment variable: {m_cfg.get('api_key_env')}")

    client = OpenAI(
        api_key=api_key,
        # vLLM: ไม่ใส่ base_url ใน config = server ในเครื่อง (ไม่งั้น OpenAI client ส่งไป api.openai.com -> 401)
        base_url=m_cfg.get("base_url") or ("http://localhost:8000/v1" if m_cfg["backend"] == "vllm" else None),
        timeout=float(m_cfg.get("timeout_s", 180)),   # grid 24 ช่องบน T4 ใช้ ~28 วินาที/call (30 วินาทีเดิมสั้นเกินไป)
        max_retries=0,
    )

    content = [{"type": "text", "text": prompt}]
    for data_url in encoded_images:
        content.append({"type": "image_url", "image_url": {"url": data_url}})

    req_kwargs = {
        "model": m_cfg["model_id"],
        "temperature": 0,
        "messages": [{"role": "user", "content": content}],
    }
    if m_cfg["backend"] == "vllm":
        req_kwargs["seed"] = seed
        # ค่าเฉพาะโมเดล (config.yaml -> chat_template_kwargs) เช่น ปิดโหมดคิดของ Gemma 4 · ไม่อยู่ใน cache key
        if m_cfg.get("chat_template_kwargs"):
            req_kwargs["extra_body"] = {"chat_template_kwargs": dict(m_cfg["chat_template_kwargs"])}
    # จำกัดความยาวคำตอบ: โมเดลเล็กบางครั้งวนพิมพ์ JSON ไม่จบ (เคยเจอ 2B generate ~10,000 token จน timeout 180 วินาที)
    # คำตอบปกติ ~200–600 token จึงไม่กระทบผลของคำตอบปกติ · ไม่อยู่ใน cache key (cache เดิมใช้ต่อได้)
    # โมเดล API ตั้งเองได้ใน config (models.<ชื่อ>.max_tokens) — ไม่ตั้ง = ไม่จำกัด (โมเดลที่ "คิดก่อนตอบ" อาจนับ token คิดด้วย)
    max_tokens = m_cfg.get("max_tokens", 1536 if m_cfg["backend"] == "vllm" else None)
    if max_tokens:
        req_kwargs["max_tokens"] = int(max_tokens)

    if schema is not None:
        req_kwargs["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "structured_output",
                "strict": True,
                "schema": schema,
            },
        }

    json_retries = 0
    max_json_attempts = 2 if schema is not None else 1
    raw_text = ""
    parsed = None
    tokens = {}
    elapsed_s = 0.0

    # จำกัดอัตราคำขอ: models.<ชื่อ>.rpm ใน config.yaml หรือ env VLM_RPM (ใช้กับโมเดล API ที่มีโควตาต่อนาที)
    rpm = m_cfg.get("rpm") or (os.environ.get("VLM_RPM") if m_cfg["backend"] != "vllm" else None)
    n_api_tries = 6
    for attempt in range(max_json_attempts):
        # Retry อัตโนมัติเมื่อติด API / Rate limit
        for api_try in range(n_api_tries):
            try:
                _throttle(model, rpm)
                t0 = time.time()
                resp = client.chat.completions.create(**req_kwargs)
                elapsed_s = round(time.time() - t0, 3)
                raw_text = resp.choices[0].message.content or ""
                if resp.usage:
                    tokens = {
                        "prompt_tokens": resp.usage.prompt_tokens,
                        "completion_tokens": resp.usage.completion_tokens,
                        "total_tokens": resp.usage.total_tokens,
                    }
                break
            except (RateLimitError, APIError) as e:
                if isinstance(e, RateLimitError) and _is_daily_quota(e):
                    raise QuotaExhausted(f"{model}: โควตารายวันของ API หมด — {str(e)[:200]}") from e
                if api_try == n_api_tries - 1:
                    raise
                # 429 (เกินโควตาต่อนาที) รอนานกว่า error อื่น ให้โควตาฟื้น
                wait_s = min(15 * (api_try + 1), 60) if isinstance(e, RateLimitError) else 2 ** (api_try + 1)
                print(f"[vlm_client] API error ({str(e)[:120]}), retrying in {wait_s}s...")
                time.sleep(wait_s)

        if schema is None:
            break

        try:
            parsed = _extract_json(raw_text)
            break
        except json.JSONDecodeError:
            json_retries += 1
            if attempt + 1 >= max_json_attempts:
                fail = {
                    "timestamp": datetime.now(timezone.utc).isoformat(), "cache_key": cache_key, "model": model,
                    "model_id": m_cfg["model_id"], "prompt_version": prompt_version, "images": image_labels,
                    "elapsed_s": elapsed_s, "gpu": get_gpu_name(), "tokens": tokens, "json_retries": json_retries,
                    "raw_response": raw_text, "parsed": None, "error": "json_invalid", "meta": meta or {}}
                _write_log(runs_dir / f"{run_id}.jsonl", fail)
                if use_cache:
                    cache_file.write_text(json.dumps(fail, ensure_ascii=False, indent=2), encoding="utf-8")
                raise ValueError(f"JSON ผิดรูปแบบหลังลองซ้ำ {json_retries} ครั้ง: {raw_text[:200]}")

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "cache_key": cache_key,
        "model": model,
        "model_id": m_cfg["model_id"],
        "prompt_version": prompt_version,
        "images": image_labels,
        "elapsed_s": elapsed_s,
        "gpu": get_gpu_name(),
        "tokens": tokens,
        "json_retries": json_retries,
        "raw_response": raw_text,
        "parsed": parsed,
        "meta": meta or {},
    }
    if cache_tag is not None:
        record["cache_tag"] = cache_tag

    # เขียน log ลง Drive และ flush ทันทีกันข้อมูลหายถ้า Colab หลุด
    _write_log(runs_dir / f"{run_id}.jsonl", record)

    # บันทึก cache
    cache_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    return parsed if schema is not None else raw_text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--json-schema", default=None)
    parser.add_argument("--run-id", default="setup_test")
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    schema_obj = None
    if args.json_schema:
        with open(args.json_schema, "r", encoding="utf-8") as sf:
            schema_obj = json.load(sf)

    out = ask(
        model=args.model,
        images=[args.image],
        prompt=args.prompt,
        schema=schema_obj,
        run_id=args.run_id,
        use_cache=not args.no_cache,
    )
    print(json.dumps(out, ensure_ascii=False, indent=2) if isinstance(out, dict) else out)