#!/usr/bin/env bash
set -e
: "${DRIVE_ROOT:?ต้องตั้ง DRIVE_ROOT ก่อน}"

# เชื่อมข้อมูลและผลลัพธ์ทั้งหมดไปที่ Drive โดยตรง (symlink)
mkdir -p data
for d in raw processed; do
  mkdir -p "$DRIVE_ROOT/data/$d"
  ln -sfn "$DRIVE_ROOT/data/$d" "data/$d"
done

for d in runs results figures weights; do
  mkdir -p "$DRIVE_ROOT/$d"
  ln -sfn "$DRIVE_ROOT/$d" "$d"
done

# เก็บน้ำหนักโมเดลจาก Hugging Face ไว้บน Drive ไม่ต้องดาวน์โหลดใหม่ทุก session
mkdir -p "$DRIVE_ROOT/hf_cache"
echo "export HF_HOME=\"$DRIVE_ROOT/hf_cache\"" >> ~/.bashrc

echo "พร้อมใช้งาน: $(pwd)"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || echo "Runtime นี้ไม่มี GPU"