#!/usr/bin/env bash
# ใช้: bash scripts/start_vllm.sh <ชื่อโมเดลใน config.yaml>   เช่น gemma4-e4b
# เปิด vLLM ตามค่าของโมเดลใน config.yaml (dtype, context, trust_remote_code, ตัวแปลงภาพ) — เหมือนที่ notebook ใช้
set -e
MODEL=${1:?ระบุชื่อโมเดลใน config.yaml เช่น qwen3vl-4b}
python -c "from src import vllm_server as V; print(V.ensure('$MODEL'))"
