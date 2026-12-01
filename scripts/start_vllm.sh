#!/usr/bin/env bash
# ใช้: bash scripts/start_vllm.sh <model-id> [dtype]
MODEL_ID=$1
DTYPE=${2:-auto}               # T4 ใช้ float16
nohup vllm serve "$MODEL_ID" \
  --dtype "$DTYPE" \
  --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 8}' \
  --gpu-memory-utilization 0.90 \
  --port 8000 > /content/vllm.log 2>&1 &

# รอจน server พร้อม
for i in $(seq 1 120); do
  curl -s localhost:8000/health > /dev/null && echo "vLLM พร้อม" && exit 0
  sleep 5
done
echo "vLLM ไม่ขึ้น ดู /content/vllm.log"; tail -n 50 /content/vllm.log; exit 1
