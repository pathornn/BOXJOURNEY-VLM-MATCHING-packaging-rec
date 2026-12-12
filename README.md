# boxjourney-vlm-matching

แนะนำกล่องบรรจุภัณฑ์จากภาพขนมด้วย Vision-Language Model (VLM) แบบ zero-shot และ few-shot
เทียบกับ baseline ที่ไม่ใช้ VLM บนชุดทดสอบเดียวกัน โดยใช้ข้อมูลดิบของ BoxJourney

**งานนี้รันบน Google Colab เป็นหลัก** โค้ดอยู่ใน GitHub ส่วนข้อมูล, log และผลลัพธ์เก็บใน Google Drive

> แผนงานฉบับเต็มอยู่ในเอกสาร **"การจับคู่บรรจุภัณฑ์กับภาพขนมด้วย Vision-Language Model (VLM)"**
> และรายการงานรายเฟสอยู่ใน **"To-do list การทดลอง VLM Matching"**

---

## สารบัญ

- [ภาพรวมไปป์ไลน์](#ภาพรวมไปป์ไลน์)
- [วิธีทำงานบน Colab](#วิธีทำงานบน-colab)
- [โครงสร้างโฟลเดอร์](#โครงสร้างโฟลเดอร์)
- [การติดตั้ง (เฟส 0)](#การติดตั้ง-เฟส-0)
- [config.yaml](#configyaml)
- [การรันแต่ละเฟส](#การรันแต่ละเฟส)
- [กติกาที่ใช้ตลอดงาน](#กติกาที่ใช้ตลอดงาน)
- [ตรวจก่อนเชื่อผล](#ตรวจก่อนเชื่อผล)

---

## ภาพรวมไปป์ไลน์

```
ภาพขนม ──► [0] เตรียมภาพ (ตัดพื้นหลัง: เฉพาะ E3)
          ──► [1] VLM ทายประเภทกล่อง  → คะแนน 0–1 ของ 4 ประเภท
          ──► [2] คัด candidate       → กรองประเภท (≥ τ) + กรองขนาด (E4) + เรียงด้วย SigLIP เหลือ K = 24 กลุ่ม
          ──► [3] VLM rerank          → grid 4×6 มีหมายเลข (Set-of-Mark), สลับ 3 รอบ, รวมด้วย Borda count
          ──► กลุ่ม (ประเภท, ขนาด) top-k + เหตุผล → แตกเป็น SKU
```

| การทดลอง | คำถาม | ปัจจัยที่เปลี่ยน |
|---|---|---|
| E0 Baseline | เกณฑ์เทียบ | B0 กลุ่มยอดนิยม / B1 SigLIP |
| E1 Zero-shot | RQ1 | Z1 เฉพาะ stage 1 / Z2 ไปป์ไลน์เต็ม / Z3 ข้าม stage 1 |
| E2 Few-shot | RQ2 | k = 1, 3, 5 × สุ่ม / retrieval |
| E3 Segmentation | RQ3 | ขนม ดิบ/seg × กล่อง ดิบ/seg |
| E4 ขนาด | RQ4 | S0 ไม่ใช้ขนาด / S2 ผู้ใช้กรอกขนาด → ดันกล่องที่ใส่ไม่ลงไปท้าย |

**VLM ที่ทดลอง** (`config.yaml → experiment_models`, open-weight ทั้งหมด ผ่าน vLLM): Qwen3-VL-4B, Gemma 4 E4B, InternVL2.5-4B, Ovis2-4B · Qwen3-VL-2B และ Phi-3.5-Vision ตัดออกเมื่อ ธ.ค. 2569 (ผลเดิมอยู่บน Drive, ค่าตั้งอยู่ที่ `configs/excluded/`)

---

## วิธีทำงานบน Colab

### ของอยู่ที่ไหน

| อะไร | เก็บที่ | เหตุผล |
|---|---|---|
| โค้ด, prompt, config | GitHub → clone ไปที่ `/content/boxjourney-vlm-matching` ทุก session | แก้โค้ดแล้ว push กลับ |
| ข้อมูลดิบ (`data/raw`) | Drive โดยตรง (symlink) | ไฟล์ขนาดใหญ่ (22 GB) อ่านข้อมูลหลักครั้งเดียวตอนสร้าง catalog และสกัด embedding จึงไม่ต้องเสียเวลา zip/คัดลอกทุก session |
| `data/processed`, `runs/`, `results/`, `figures/`, น้ำหนักโมเดลที่เทรนเอง | Drive โดยตรง (symlink) | Colab ลบทุกอย่างใน `/content` เมื่อ session หลุด |
| API key | Colab Secrets (รูปกุญแจทางซ้าย) | ไม่ต้องมีไฟล์ `.env` และไม่หลุดขึ้น GitHub |

### เลือก runtime ตามงาน

ไม่จำเป็นต้องเปิด GPU ทุกครั้ง งานที่ไม่ใช้ GPU ให้รันบน CPU เพื่อประหยัด compute units

| งาน | Runtime |
|---|---|
| เฟส 1 เตรียมข้อมูล, B0, metrics/stats, สรุปผล, ทำรูป | CPU |
| เรียก VLM ผ่าน API อย่างเดียว | CPU |
| B1 SigLIP (สกัด embedding) | GPU T4 พอ |
| VLM open-weight 2B / 4B | GPU T4 (16 GB) |
| VLM open-weight 8B | GPU L4 (24 GB) หรือ A100 (ต้องใช้ Colab Pro / compute units) หรือรุ่น quantized บน T4 |
| ตัดพื้นหลังด้วย SAM 3 (E3) | GPU L4 |

T4 ไม่รองรับ bf16 ถ้าต้องรันบน T4 ให้ใช้ `dtype: float16` ใน config

### รับมือ session หลุด

Colab ตัด session เมื่อไม่มีการใช้งานนาน หรือรันนานเกินเวลาที่กำหนด งานจึงต้องรันต่อจากจุดเดิมได้เสมอ:

- `runs/` และ cache ของ `vlm_client` อยู่บน Drive ทุก call ที่เสร็จแล้วจึงไม่หาย
- `run_experiment.py --resume` ข้ามภาพที่มีผลใน `runs/` แล้ว รันเฉพาะส่วนที่ขาด
- รันทีละ fold แทนการวนทุก fold ในเซลล์เดียว ถ้าหลุดจะเสียแค่ fold นั้น
- การตัดภาพ (E3) บันทึกทีละภาพบน Drive — รันซ้ำแล้วทำต่อจากภาพที่ค้าง

---

## โครงสร้างโฟลเดอร์

**GitHub (โค้ด)**

```
boxjourney-vlm-matching/
├── config.yaml              # path, seed, model ID, τ, K — แก้ที่นี่ที่เดียว
├── configs/                 # config ของแต่ละการทดลอง (override ค่าใน config.yaml)
│   ├── dev/                 #   ใช้ตอนออกแบบ prompt (เฟส 3)
│   ├── E1/ E2/ E3/ E4/
├── notebooks/               # notebook Colab หนึ่งไฟล์ต่อเฟส (ตั้งแต่ 06: VLM open-weight เท่านั้น)
│   ├── 00_setup_test.ipynb
│   ├── 01_data.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_pipeline_dev.ipynb
│   ├── 04_E1_zeroshot.ipynb
│   ├── 05_E2_fewshot.ipynb
│   ├── 06_E3_segmentation.ipynb
│   ├── 07_E4_size.ipynb
│   ├── 08_blind_eval.ipynb
│   └── 09_analysis.ipynb
├── prompts/                 # prompt ทุกเวอร์ชัน (freeze ด้วย git tag)
├── scripts/
│   ├── colab_setup.sh       # mount แล้ว, ทำ symlink ไป Drive
│   └── start_vllm.sh        # เปิด vLLM server เบื้องหลังใน Colab
├── src/
│   ├── vlm_client.py        # ask(model, images, prompt, schema) + log + cache
│   ├── data/                # สคริปต์เฟส 1
│   ├── baselines/           # B0, B1
│   ├── segmentation/        # SAM 3 ตัดพื้นหลังภาพขนมและภาพกล่อง (E3)
│   ├── stage1_type.py
│   ├── stage2_candidates.py
│   ├── stage3_rerank.py
│   ├── pipeline.py
│   ├── metrics.py
│   ├── stats.py
│   ├── summarize.py
│   └── blind/               # เฟส 8: แบบฟอร์ม blind + วิเคราะห์คะแนนผู้เชี่ยวชาญ
├── tests/
├── run_experiment.py
├── make_figures.py
├── requirements.txt
└── .gitignore
```

**Google Drive (ข้อมูลและผล)** — โฟลเดอร์ของกลุ่ม เช่น `MyDrive/2026/PROJECTS/UNIVERSITY/YEAR 3 Term 2/vlm_matching/`

```
vlm_matching/
├── data/
│   ├── raw/                 # สำเนาข้อมูลดิบ — ห้ามแก้ (symlink ไปใช้ใน Colab โดยตรง ไม่ต้อง zip)
│   └── processed/           # catalog, ground truth, splits, sizes, embeddings
├── runs/                    # log ดิบของทุก call (JSONL) + cache
├── results/
├── figures/
├── weights/                 # (สำรอง) น้ำหนักโมเดลที่เทรนเอง — E3 ไม่ใช้
└── hf_cache/                # (ทางเลือก) เก็บน้ำหนัก VLM ที่ดาวน์โหลด ไม่ต้องโหลดใหม่ทุก session
```

`.gitignore` ต้องมีอย่างน้อย: `data/`, `runs/`, `results/`, `figures/`, `weights/`, `*.pt`, `*.keras`, `*.safetensors`, `.env`
(ฝั่ง repo เป็นแค่ symlink ไป Drive ห้าม commit ข้อมูล)

---

## การติดตั้ง (เฟส 0)

### 1. เตรียม Drive ครั้งแรก (ทำครั้งเดียว)

1. สร้างโฟลเดอร์ `vlm_matching/` ใน Drive ของกลุ่ม ตามโครงสร้างข้างบน
2. คัดลอกเฉพาะข้อมูลดิบจาก `BoxJourney_2026-08-30/multi_label_training/` (`data/`, `package_structure.json`, `product_features.json`) ลง `vlm_matching/data/raw/` (ทำในเฟส 1.1 โดยไม่ต้องทำไฟล์ `.zip`)
3. ใส่ API key ใน **Colab Secrets** ชื่อ `VLM_API_KEY` และเปิด "Notebook access"

### 2. เซลล์เริ่มต้น (วางไว้บนสุดของทุก notebook)

```python
# ===== ตั้งค่า =====
DRIVE_ROOT = "/content/drive/MyDrive/2026/PROJECTS/UNIVERSITY/YEAR 3 Term 2/vlm_matching"  # แก้ให้ตรงกับ Drive ของคุณ
REPO_URL   = "https://github.com/<user>/boxjourney-vlm-matching.git"
BRANCH     = "main"

# ===== mount Drive + clone repo =====
from google.colab import drive, userdata
drive.mount("/content/drive")

import os, subprocess
REPO = "/content/boxjourney-vlm-matching"
if not os.path.exists(REPO):
    subprocess.run(["git", "clone", "-b", BRANCH, REPO_URL, REPO], check=True)
else:
    subprocess.run(["git", "-C", REPO, "pull"], check=True)
os.chdir(REPO)

# ===== ติดตั้งไลบรารี, symlink ไป Drive =====
os.environ["DRIVE_ROOT"] = DRIVE_ROOT
!pip install -q -r requirements.txt
!bash scripts/colab_setup.sh

# ===== API key จาก Colab Secrets =====
try:
    os.environ["VLM_API_KEY"] = userdata.get("VLM_API_KEY")
except Exception:
    print("ไม่พบ VLM_API_KEY ใน Secrets (ไม่จำเป็นถ้าไม่ใช้ API)")
```

ถ้า repo เป็น private ให้เก็บ GitHub token ใน Secrets ชื่อ `GH_TOKEN` แล้วใช้
`https://<token>@github.com/<user>/boxjourney-vlm-matching.git` เป็น `REPO_URL`

### 3. `scripts/colab_setup.sh`

```bash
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
```

ใน notebook ให้ตั้ง `os.environ["HF_HOME"] = f"{DRIVE_ROOT}/hf_cache"` ด้วย เพราะ `~/.bashrc` ไม่มีผลกับ Python kernel

### 4. ตรวจ GPU

```python
import torch
print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
```

ไม่มี GPU → เมนู **Runtime → Change runtime type → T4 / L4 / A100 GPU**

### 5. VLM open-weight บน Colab

vLLM server เบื้องหลัง เปิดจากค่าของโมเดลใน `config.yaml` (dtype, context, `trust_remote_code`, ตัวแปลงภาพ ฯลฯ):

```python
!pip install -q "vllm==0.34.0"
from src import vllm_server as V
INFO = V.ensure("gemma4-e4b")      # เปิด (หรือใช้ตัวที่เปิดอยู่) ตามค่าใน config.yaml
V.smoke("gemma4-e4b", data)        # ภาพ dev 1 ภาพ: ตอบ JSON ได้ไหม
```

หรือจากเชลล์: `bash scripts/start_vllm.sh gemma4-e4b` (ชื่อโมเดลใน config ไม่ใช่ model id)

ทดสอบส่งภาพ 1 ภาพ (ใช้ได้ทั้งสองทาง):

```python
!python -m src.vlm_client --model qwen3vl-4b --image data/raw/bakery/bakery_1.jpg \
  --prompt "Describe this dessert in one sentence."
```

จับเวลาต่อ 1 call กับ grid 24 ช่องบน GPU แต่ละแบบ แล้วจดไว้เพื่อประเมินเวลาและ compute units ที่ต้องใช้

### 6. VLM ผ่าน API

```python
!python -m src.vlm_client --model api-main --image data/raw/bakery/bakery_1.jpg \
  --prompt "Describe this dessert in one sentence." --json-schema prompts/schema_test.json
```

การเรียก API ไม่ต้องใช้ GPU ให้รันบน CPU runtime ก่อนเริ่มทดลองจริง:
- จดราคาต่อ token จากหน้า official ณ วันที่เริ่ม
- ตั้งงบสูงสุดและ usage alert ในหน้าบัญชี
- เช็กว่าใช้ batch API ได้ไหม (ราคาถูกกว่า และไม่ต้องเปิด Colab ค้างไว้ระหว่างรอ)

### 7. ตัวเรียก VLM กลาง (`src/vlm_client.py`)

ทุกการเรียก VLM ต้องผ่านฟังก์ชันนี้เท่านั้น:

```python
from src.vlm_client import ask
result = ask(model="qwen3vl-8b", images=[...], prompt="...", schema={...})
```

สิ่งที่ฟังก์ชันนี้ทำให้อัตโนมัติ:
- `temperature = 0` และตั้ง seed ถ้าโมเดลรองรับ
- ตรวจ JSON ถ้าผิดรูปแบบเรียกซ้ำ 1 ครั้ง และนับจำนวนครั้งที่ผิด
- retry เมื่อเจอ API error หรือ rate limit
- เขียน log ทุก call ลง `runs/<run_id>.jsonl` บน Drive (model ID, เวอร์ชัน prompt, รหัสภาพ, ลำดับ candidate, คำตอบดิบ, token, เวลา, ชนิด GPU)
- **flush หลังเขียนทุกบรรทัด** เพื่อไม่ให้ log หายเมื่อ session หลุด
- cache บน Drive: ถ้าเคยถามคำถามเดิมกับโมเดลเดิมแล้ว ใช้คำตอบเดิม ไม่เสียเงินหรือเวลา GPU ซ้ำ

---

## config.yaml

```yaml
seed: 42

paths:                       # path ใน repo (data/raw, data/processed, runs, ... เป็น symlink ไป Drive)
  raw: data/raw
  processed: data/processed
  runs: runs
  results: results
  weights: weights

experiment_models: [qwen3vl-4b, gemma4-e4b, internvl2.5-4b, ovis2-4b]   # qwen3vl-2b, phi3.5-vision ตัดออก ธ.ค. 2569

models:
  qwen3vl-2b:     { backend: vllm, model_id: "Qwen/Qwen3-VL-2B-Instruct" }
  qwen3vl-4b:     { backend: vllm, model_id: "Qwen/Qwen3-VL-4B-Instruct" }
  gemma4-e4b:     { backend: vllm, model_id: "google/gemma-4-E4B-it", vllm_dtype: bfloat16, mm_limits: {audio: 0},
                    chat_template_kwargs: {enable_thinking: false} }               # L4 (bf16)
  internvl2.5-4b: { backend: vllm, model_id: "OpenGVLab/InternVL2_5-4B", trust_remote_code: true, max_model_len: 32768,
                    hf_overrides: {max_dynamic_patch: 6}, mm_limits: {video: 0} }
  ovis2-4b:       { backend: vllm, model_id: "AIDC-AI/Ovis2-4B", trust_remote_code: true, max_model_len: 32768 }
  phi3.5-vision:  { backend: vllm, model_id: "microsoft/Phi-3.5-vision-instruct", trust_remote_code: true,
                    mm_processor_kwargs: {num_crops: 4} }
  siglip:         { checkpoint: "google/siglip-so400m-patch14-384" }

pipeline:
  tau: 0.5          # เกณฑ์ประเภทใน stage 1 (ตั้งจาก dev)
  K: 24             # จำนวน candidate ใน stage 2
  top_n: 10         # จำนวนอันดับที่ให้ VLM ตอบใน stage 3
  permutations: 3   # จำนวนรอบที่สลับลำดับ grid
  repeats: 3        # รันซ้ำต่อเงื่อนไขเพื่อวัดความแปรปรวน

prompt_version: v1
```

config ของแต่ละการทดลองใน `configs/` เขียนเฉพาะค่าที่ต่างจากนี้ เช่น

```yaml
# configs/E2/retrieval_k3.yaml
name: E2_retrieval_k3
model: qwen3vl-8b
stage1: true
few_shot: { k: 3, selection: retrieval }
segmentation: { dessert: false, box: false }
size: none
```

---

## การรันแต่ละเฟส

แต่ละเฟสมี notebook ของตัวเองใน `notebooks/` เปิดจาก GitHub ใน Colab ได้โดยตรง
(**File → Open notebook → GitHub**) ทุก notebook เริ่มด้วย[เซลล์เริ่มต้น](#2-เซลล์เริ่มต้น-วางไว้บนสุดของทุก-notebook)
แต่ละเฟสต้องได้ไฟล์ส่งท้ายครบก่อนเริ่มเฟสถัดไป

### เฟส 1 — เตรียมข้อมูล (สัปดาห์ 1–2)

**Notebook:** `01_data.ipynb` · **Runtime:** CPU · โค้ดอยู่ใน `src/data/`
**ได้:** `catalog_groups.csv`, `ground_truth_L1/L2/L3.csv`, `dessert_tags.csv`, `splits.json`, `dessert_sizes.csv`, `data_card.md`

`data/raw` บน Drive ต้องมีเฉพาะข้อมูลดิบ 5 รายการ: `images/` (`bakery/`, `packaging/<ประเภท>/<ขนาด>/<SKU>/`),
`user_state.json`, `labeled_df.csv`, `package_structure.json`, `packaging_data.json`

**ส่วนอัตโนมัติ** (รันได้ทันที):

```python
!python -m pytest tests/test_data.py -q        # unit test
!python -m src.data.inventory                  # 1.1 นับไฟล์, ขนาดภาพ, ภาพเสีย/ซ้ำ -> data_inventory.md
!python -m src.data.build_catalog              # 1.3 SKU 4 ประเภท + กลุ่ม (ประเภท, ขนาด) + ภาพตัวแทน
!python -m src.data.build_ground_truth         # 1.4 L1/L2/L3 จาก user_state.json + ตรวจกับ labeled_df.csv
```

**ส่วนที่ต้องใช้คน** (เครื่องมือ ipywidgets ใน notebook บันทึกลง `data/processed/annotations/` ทุกครั้งที่กด):

```python
from src.data.annotate import annotate_tags, annotate_reps, annotate_sizes
annotate_tags(annotator="a")                   # 1.2 คนที่ 1 (คนที่ 2 ใช้ "b" ใน session ของตัวเอง)
!python -m src.data.merge_dessert_tags         #     Cohen's kappa + รายการที่ไม่ตรงกัน
annotate_tags(annotator="c", only="data/processed/annotations/tags_to_adjudicate.csv")   # คนที่ 3 ตัดสิน
annotate_reps(annotator="ab")                  # 1.3 เลือกภาพตัวแทนกลุ่ม แล้วรัน build_catalog ซ้ำ
!python -m src.data.make_sizes --write-reference   # 1.6 ร่างตารางขนาดมาตรฐาน (ทีมตรวจ/แก้)
annotate_sizes(annotator="a")                  #     คนที่ 1 และ 2 ประมาณ W, L, H แยกกัน
!python -m src.data.make_sizes                 #     ค่าเฉลี่ย + ความต่าง + ชุด noise ±20%
```

**หลังคนทำครบ:**

```python
!python -m src.data.make_splits                # 1.5 dev 30 ภาพ (ผู้เลเบล ≥ 2) + 5-fold stratified ตามชนิดขนม
!python -m src.data.data_card                  # data card + รูป 6 รูปใน figures/
```

ค่าตั้งของเฟสนี้อยู่ใน `config.yaml` หัวข้อ `data:` (ประเภทกล่อง, ชนิดขนม, เกณฑ์ r ≥ 0.5, ขนาด dev, จำนวน fold, noise)
SKU ที่ขนาดเป็นค่า placeholder (เช่น 1×1×1) จะถูกแยกเป็นกลุ่มละ SKU ไม่รวมกันเป็นกลุ่มเดียว

**ไม่ใช้** ไฟล์ที่งานต้นแบบประมวลผลแล้ว: `labeled_df_majority.csv`, `labeled_majority_aug.csv`, `augmented_images/`,
`product_features.json`, `bakery_images.json`, `package_structure_without_image.json`, `packaging_id.json`, ไฟล์ `.npy`, โมเดล `.keras`

### เฟส 2 — โค้ดประเมินผลและ baseline (สัปดาห์ 3–4)

**Notebook:** `02_baselines.ipynb` · **Runtime:** T4 (GPU ใช้เฉพาะตอนสกัด SigLIP embedding)
**ได้:** `src/metrics.py`, `src/stats.py` (ผ่าน test), `results/B0_*`, `results/B1_*`, `results/summary_baselines.md`

| ไฟล์ | หน้าที่ |
|---|---|
| `src/metrics.py` | L1: Jaccard, exact match, example-F1 (รายภาพ), macro/micro-F1 · L2/L3: Hit@k, P@k, R@k, nDCG@k (gain = r), MRR |
| `src/stats.py` | bootstrap 95% CI, paired bootstrap, Wilcoxon, McNemar (exact), Holm |
| `src/evaluation.py` | โหลด ground truth/splits/catalog และประเมินผลทุกวิธีด้วยโปรโตคอลเดียวกัน → ตารางรายภาพ |
| `src/summarize.py` | ตารางค่าเฉลี่ย + CI และเปรียบเทียบแบบ paired → CSV + markdown |
| `src/baselines/popular.py` | B0 กลุ่มยอดนิยมจาก train fold และ B-random (sanity check ระดับเดาสุ่ม) |
| `src/baselines/siglip.py` | B1 SigLIP zero-shot: สกัด embedding (เก็บไว้ใช้ต่อใน stage 2 / few-shot) และประเมินผล |

```python
!python -m pytest tests -q                                   # metrics/stats/baseline ต้องผ่านก่อน
!python -m src.baselines.popular                             # B0
!python -m src.baselines.popular --random                    # B-random (ระดับเดาสุ่ม)
!python -m src.baselines.siglip --extract                    # สกัด embedding ครั้งเดียว (GPU) -> data/processed/embeddings/
!python -m src.baselines.siglip                              # B1 (+ B1_groupmean) เลือกข้อความ/τ บน dev
!python -m src.summarize B0 B1 B1_groupmean B_random --compare B1:B0 B0:B_random --name baselines
!python -m src.summarize B0 B1 B1_groupmean B_random --compare B1:B0 --name baselines --exclude-single
```

โปรโตคอล: รายงานบนภาพ test ทั้ง 5 fold รวมกัน (171 ภาพ) ไม่รวม dev · candidate L2/L3 = กลุ่ม/SKU ที่มีภาพ ·
positive = r ≥ 0.5 · ภาพที่ไม่มี positive ไม่นับใน Hit/P/R/MRR (nDCG ยังนับ) · ผลรายภาพเก็บใน `results/<method>_per_image.csv`
และอันดับเต็มใน `results/rankings/<method>.json` เพื่อคำนวณ metric ใหม่ได้โดยไม่ต้องรันซ้ำ

### เฟส 3 — ไปป์ไลน์ VLM และ prompt (สัปดาห์ 5)

**Notebook:** `03_pipeline_dev.ipynb` · **Runtime:** T4 (ใช้ Qwen3-VL-4B ตอนพัฒนา) หรือ L4 ถ้าใช้ 8B
**ทำบน dev set 30 ภาพเท่านั้น** · **ได้:** prompt v1 (`prompts/FROZEN.json` + git tag), τ/K ใน `config.yaml`, candidate recall@K, `configs/E1/`

| ไฟล์ | หน้าที่ |
|---|---|
| `src/stage1_type.py` | VLM ให้คะแนน 0–1 ของ 4 ประเภท (+ แผ่นภาพตัวอย่างกล่อง ถ้า prompt อ้าง Image 2) → L1 ด้วย τ |
| `src/stage2_candidates.py` | SigLIP (rep/mean/max) + คะแนนประเภท (none/hard/soft/quota) คัด K กลุ่ม · รายงาน Hit@K, R@K, oracle nDCG@5 |
| `src/stage3_rerank.py` | grid มีหมายเลข (Set-of-Mark) · สลับลำดับทุกรอบ · Borda count |
| `src/pipeline.py` | รวม 3 stage → L1/L2/L3 ครบทุกกลุ่ม/SKU (รูปแบบเดียวกับ `src/evaluation.py`) · กันใช้ภาพผิดชุด |
| `run_experiment.py` | รัน config บน dev หรือ fold · `--resume` (ข้ามเฉพาะผลที่ค่าตั้งตรงกัน) · `--cache-only` · ไม่ยอมรัน fold ถ้า prompt ยังไม่ freeze |
| `src/dev_tools.py` | วิเคราะห์ dev: baseline บน dev, กวาด τ, position bias, ความคงที่, เวลา/JSON, freeze |
| `prompts/stage1_v0a/b.txt`, `stage3_v0a/b.txt`, `box_types.json` | prompt v0 (ภาษาอังกฤษ) และคำอธิบายประเภทกล่อง |

```python
# stage 1: ลอง prompt หลายแบบ (ไม่รัน stage 3)
!python run_experiment.py --config configs/dev/stage1_v0a.yaml --split dev

# stage 2: วัด candidate recall@K บน dev (ถ้า Hit@K < 0.8 ลอง K = 16, 24, 32, 48)
!python -m src.stage2_candidates --split dev --K 16 24 32 48 --report-recall --types run:dev_stage1_v0a --mode quota

# ดูภาพ grid ด้วยตาก่อนใช้จริง
!python -m src.stage3_rerank --preview bakery_47.jpg --out figures/grid_preview.png

# stage 3: ไปป์ไลน์เต็ม (แทนค่าที่เลือกด้วย --set) · รันซ้ำ 3 รอบวัดความคงที่
!python run_experiment.py --config configs/dev/full_v0a.yaml --split dev --set tau=0.4 --set stage2.K=24 --repeats 3
```

notebook ทำทุกขั้นข้างบนและเลือกค่าตามกฎที่เขียนไว้ในแต่ละส่วน (บันทึกใน `results/dev/phase3_selection.json`)
ผลต่อภาพอยู่ที่ `runs/preds/<ชื่อ>/dev_r<รอบ>.jsonl`, ผลประเมินที่ `results/dev/` (แยกจากผล test), log ทุก call ที่ `runs/<ชื่อ>.jsonl`

freeze (เซลล์ 3.6): คัดลอก prompt ที่เลือกเป็น `stage1_v1.txt`/`stage3_v1.txt` + `prompts/FROZEN.json` (sha256),
ใส่ τ, K, top_n, permutations และค่า stage ลง `config.yaml`, สร้าง `configs/E1/z1|z2|z3_<model>.yaml` แล้ว commit กลับ GitHub:

```python
!git add prompts/ config.yaml configs/ prompt_log.md
!git commit -m "Freeze prompt v1"
!git tag prompt-v1-frozen
!git push origin main --tags        # ต้องใช้ REPO_URL ที่มี token
```

**รอบ 2 (`03_pipeline_v2.ipynb`)** — ทำหลัง `03_pipeline_dev` และใช้ cache ของรอบแรกต่อ:
- stage 2 โหมด `score`: คะแนน = z(ความคล้าย) + α·คะแนนประเภท + β·z(ความนิยม) · ความนิยมนับจากภาพที่ไม่ได้ประเมินเท่านั้น
  (dev -> 5 fold, fold k -> dev + fold อื่น; `Pipeline.set_exclude` ซึ่ง `run_experiment.py` เรียกให้)
- stage 3: prompt `stage3_v0c` (rank + notes) และ `stage3_s0` (ให้คะแนน 0–10 ทุกช่อง, `stage3.mode: score`)
- L2 = คะแนน stage 2 + λ·vote ของ VLM (`stage3.fusion_lambda`; `null` = แบบรอบแรก) เลือก λ จากผลที่เก็บไว้
- ทุกการเลือกค่ารายงานคู่กับค่าประมาณแบบ leave-one-out บน dev · freeze จาก notebook นี้แทนรอบแรก

หลังจากนี้ห้ามแก้ prompt จนจบการทดลองหลัก ถ้าจำเป็นต้องแก้ ให้จดเหตุผลและรายงานเป็นข้อจำกัด
(`run_experiment.py --fold` ตรวจ sha256 ของ prompt กับ `FROZEN.json` ทุกครั้ง)

### เฟส 4 — E1 Zero-shot หลายโมเดล (สัปดาห์ 6)

**Notebook:** `04_E1_zeroshot.ipynb`
**Runtime:** T4 สำหรับ 2B/4B, L4/A100 สำหรับ 8B, CPU สำหรับโมเดล API
**ได้:** ตาราง E1, โมเดลหลัก 2 ตัว (open-weight 1 + API 1) ใน `results/E1_selection.json`

ตั้ง `MODEL` แล้วรัน notebook ทีละโมเดล: เปิด vLLM ครั้งเดียว → fold 0 ของ Z1 → Z2 → Z3 (เช็กเวลาจริง) → fold ที่เหลือ
(Z2 ใช้คำตอบ stage 1 จาก cache ของ Z1) · ถ้า session หลุด รัน Cell 1, 2, เซลล์เปิด backend แล้วเซลล์ที่ค้างซ้ำ (ข้ามภาพที่เสร็จแล้ว)

```python
# เทียบเท่าแบบ CLI
for cfg in sorted(glob.glob(f"configs/E1/*_{MODEL}.yaml")):
    for fold in range(5):
        !python run_experiment.py --config {cfg} --fold {fold} --resume
```

- repeats = 1 ต่อเงื่อนไข (บน dev รันซ้ำ 3 รอบได้ SD = 0.000) · ตรวจซ้ำบน test fold 0 ได้ในเซลล์ "ความคงที่"
- ภาพที่ล้ม (ok = False) ยังนับในผลรวมโดยใช้ลำดับสำรอง และจดจำนวนไว้ใน `results/<ชื่อ>_config.json` (`n_failed`)
- เวลาจริงต่อ (โมเดล, เงื่อนไข, fold) อยู่ใน `results/E1_timing.csv`

สรุปผล (CPU ได้, `src/e1_tools.py`): ตารางค่าเฉลี่ย + 95% CI, เปรียบเทียบที่กำหนดไว้ล่วงหน้าต่อโมเดล
Z2−B0, Z2−B1, Z2−Z1 (stage 3 ช่วยไหม), Z1−Z3 (stage 1 ช่วยไหม) ด้วย Wilcoxon/McNemar/bootstrap + Holm ครอบทั้ง E1
→ `results/E1_summary.csv`, `E1_compare.csv`, `E1_report.md`, `figures/E1_main.png`

```python
# หรือสรุปด้วย CLI เดิม (ผลต่าง = ซ้าย - ขวา)
!python -m src.summarize B0 B1 E1_Z1_qwen3vl-4b E1_Z2_qwen3vl-4b E1_Z3_qwen3vl-4b \
    --compare E1_Z2_qwen3vl-4b:B0 E1_Z2_qwen3vl-4b:B1 E1_Z2_qwen3vl-4b:E1_Z1_qwen3vl-4b --name E1
```

### เฟส 5 — E2 Few-shot (สัปดาห์ 7–8)

**Notebook:** `05_E2_fewshot.ipynb` · **Runtime:** L4 (qwen3vl-2b, qwen3vl-4b) · CPU (api-main)
**ได้:** ตาราง E2, ค่าตั้ง few-shot ที่ดีที่สุด (`results/E2_selection.json`)

จาก E1: ตัด stage 3 ออก (ไม่ช่วยและช้าลง 4–9 เท่า) ไปป์ไลน์หลักจึงเป็น Z1 และ few-shot ใส่ที่ stage 1 · ตัวเทียบ = `E1_Z1_<โมเดล>`

```python
# dev: เลือก prompt few-shot (stage1_fs_v0a / v0b) แล้ว freeze เป็น stage1_fs_v1 + เขียน configs/E2
# test: k = 1, 3, 5 × retrieval / random × 3 โมเดล + B_knn (ป้ายของภาพข้างเคียง ไม่เรียก VLM)
for cfg in sorted(glob.glob(f"configs/E2/*_{MODEL}.yaml")):
    for fold in range(5):
        !python run_experiment.py --config {cfg} --fold {fold} --resume
```

ตัวอย่าง few-shot มาจากภาพที่ไม่ได้กำลังประเมินเท่านั้น (fold k → dev + fold อื่น) และไม่ใช้ภาพเกือบซ้ำ (SigLIP ≥ 0.95)
`src/fewshot.py` ตรวจทุก call · k = 5 ใช้ 7 ภาพต่อ call (`--limit-mm-per-prompt {"image": 8}`)

### เฟส 6 — E3 Segmentation (สัปดาห์ 9–10)

**Notebook:** `06_E3_segmentation.ipynb` · **Runtime:** L4 (ตัดภาพด้วย SAM 3) · **L4** (VLM แบบเดียวกับ E2) · CPU (สรุปผล)
**ได้:** ตาราง E3 แบบ 2 × 2, main effect / interaction, การแยกที่มา, `results/E3_selection.json`

ตั้งแต่ E3 **ไม่ใช้ Gemini (`api-main`) แล้ว** — ใช้ VLM open-weight เท่านั้น (`api-main` อยู่ใน config แบบ `retired: true` ไว้ตรวจ E1 จาก cache)
ฐาน = E2 `retrieval_k3` (Z1 + few-shot) · R = ผล E2 เดิม (config เหมือนกัน hash เท่ากัน) · รันเพิ่ม D (ขนมตัด), B (กล่องตัด), DB

| ไฟล์ | หน้าที่ |
|---|---|
| `src/segmentation/` | `run.py` ตัดภาพทั้งชุด (resume ได้) · `backends.py` SAM 3 · `embed.py` SigLIP ของภาพตัด · `review.py` ตรวจด้วยตา · `store.py` manifest |
| `src/e3_tools.py` | เขียน `configs/E3`, สถานะ, factorial (main effect + interaction + Holm), แยกที่มา 4 × 4, เลือกค่าตั้ง E4 |
| `src/vllm_server.py` | เปิด vLLM จากค่าใน `config.yaml` — เพิ่ม VLM open-weight ตัวใหม่ได้โดยไม่แก้โค้ด |
| `config.yaml → segmentation` | SAM 3: prompt ของขนม/กล่อง, threshold, เกณฑ์ fallback |

```python
# PART = "seg"  : ตัดภาพขนม + กล่องทั้งหมดด้วย SAM 3 -> ตรวจ -> freeze -> SigLIP ของภาพตัด (ต้องมี HF_TOKEN + สิทธิ์ facebook/sam3)
!python -m src.segmentation.run --kind dessert
!python -m src.segmentation.run --kind box
# PART = "vlm"  : configs/E3/<ฐาน>_<R|D|B|DB>_<โมเดล>.yaml
for cfg in sorted(glob.glob(f"configs/E3/*_{MODEL}.yaml")):
    for fold in range(5):
        !python run_experiment.py --config {cfg} --fold {fold} --resume
```

ตัดพื้นหลังด้วย **SAM 3** (โมเดลสำเร็จรูป ไม่ต้องเทรน) ทั้งภาพขนม (prompt "dessert", "food") และภาพกล่อง ("box", "paper bag")
ไม่ใช้ YOLOv8 + FoodSeg103 ตามเล่มต้นแบบ เพราะต้องเทรนหลายชั่วโมง และ FoodSeg103 ไม่ครอบคลุมขนมหลายชนิดในชุดข้อมูลนี้

ภาพที่ตัดเก็บที่ `data/processed/segmentation/<dessert|box>/<วิธี>/` (manifest + ภาพ + mask) · sha ของ manifest อยู่ใน config hash ของทุก run
ภาพที่ไม่พบวัตถุ / พื้นที่ < 2% ใช้ภาพดิบ · การเลือกตัวอย่าง few-shot ยังใช้ embedding ภาพดิบ (ตัวอย่างชุดเดิม เปลี่ยนแค่ภาพ)

### เฟส 7 — E4 ข้อมูลขนาดขนม (สัปดาห์ 11–12)

**Notebook:** `07_E4_size.ipynb` · **Runtime:** CPU (S2 ใช้คำตอบ stage 1 จาก cache ของ E3 ไม่เรียก VLM เพิ่ม)
**ได้:** ตาราง E4 (S0/S2 × 4 cell ของ E3 × 4 โมเดล), S2 − S0 + Holm, fit@5, `configs/final/<โมเดล>.yaml`

ใช้วิธีใส่ขนาดวิธีเดียว รันกับทั้ง 4 cell ของ E3 (R, D, B, DB) · S0 = ผล E3 (ไม่รันใหม่)

| เงื่อนไข | วิธีใช้ขนาด | เรียก VLM ใหม่ |
|---|---|---|
| S0 | ไม่ใช้ขนาด (= E3) | ไม่ |
| S2 | ผู้ใช้กรอกขนาดขนม → กลุ่มที่ใส่ขนมไม่ลง (กฎ footprint) ถูกดันไปท้ายใน stage 2 | ไม่ (cache) |

ค่าตั้งสุดท้าย (เฟส 8) กำหนดล่วงหน้า: cell ที่ E3 เลือก + S2

| ไฟล์ | หน้าที่ |
|---|---|
| `src/size.py` | ขนาดขนม/กล่อง, กฎการพอดี (footprint; กฎ 3 ด้านใช้อธิบายข้อมูลเท่านั้น), fit@k, filter recall |
| `src/e4_tools.py` | เขียน `configs/E4`, สถานะ, S2 − S0 เฉลี่ยข้าม cell + Holm ครอบทุกโมเดล, ค่าตั้งสุดท้าย |

กฎการพอดีไม่ใช้ความสูง เพราะค่าที่สามใน catalog ไม่ใช่ความสูงที่ใส่ขนมได้จริง (76% ของกลุ่ม < 4 ซม. ขณะที่ขนมสูงมัธยฐาน 5.5 ซม.)
การกรองไม่ลบกลุ่มทิ้ง: กลุ่มที่ใส่ไม่ลงถูกเรียงไว้ท้าย

```python
for cfg in sorted(glob.glob(f"configs/E4/S2_*_{MODEL}.yaml")):
    for fold in range(5):
        !python run_experiment.py --config {cfg} --fold {fold} --resume --cache-only
```

### เฟส 8 — ประเมิน blind โดยผู้เชี่ยวชาญ (สัปดาห์ 12)

**Notebook:** `08_blind_eval.ipynb` · **Runtime:** CPU
**ได้:** แบบฟอร์มประเมิน (Google Form), คะแนนผู้เชี่ยวชาญ, Krippendorff's α, `results/blind_<TAG>_*`

| ไฟล์ | หน้าที่ |
|---|---|
| `src/blind/make_form.py` | เลือกระบบ, สุ่มภาพ test แบบแบ่งชั้นตามชนิดขนม, รวมกล่อง top-k ของทุกระบบเป็น pool ต่อภาพ (กล่องซ้ำแสดงครั้งเดียว), สลับลำดับ + หน้าซ้ำ, ภาพหน้าแบบฟอร์ม, Apps Script สร้าง Google Form, เฉลย + `design.json` (freeze) |
| `src/blind/agreement.py` | Krippendorff's α (nominal / ordinal / interval) + bootstrap CI |
| `src/blind/analyze.py` | อ่าน CSV จาก Google Form (หรือแบบยาว rater, page, box, rating), ถอดรหัส, QC, α, H@3 / OK@3 / Good@1 / H-nDCG@3, Friedman + Wilcoxon/Holm, Spearman กับ ground truth และ metric อัตโนมัติ, รายงาน |

ระบบค่าเริ่มต้น: `B1` (SigLIP), `B_knn` (= `E2_knn_k3`), `E1_best` (E1 ของโมเดลหลัก), `final` (`configs/final/<โมเดลหลัก>.yaml`)
ผู้ประเมินให้คะแนนกล่องทีละใบ (2 เหมาะ / 1 พอใช้ / 0 ไม่เหมาะ) โดยไม่เห็นชื่อระบบหรืออันดับ

```python
# PART = "form": สร้างชุดประเมิน -> data/processed/blind/<TAG>/blindform_<TAG>/ (ใช้ทำฟอร์ม) และ key/ (เฉลย ห้ามแชร์)
!python -m src.blind.make_form --n 40 --systems B1 B_knn E1_best final --tag v1
# build_form.gs -> script.google.com -> Run buildForm -> ได้ลิงก์ฟอร์ม

# PART = "analysis": export คำตอบ (.csv) ไว้ใน data/processed/blind/<TAG>/responses/
!python -m src.blind.analyze --tag v1
```

### เฟส 9 — วิเคราะห์และเขียน (สัปดาห์ 13–14)

**Notebook:** `09_analysis.ipynb` · **Runtime:** CPU
**ได้:** บทที่ 4–5, รูปและตารางทั้งหมด

```python
# สุ่มภาพที่ทายผิด 50 ภาพเพื่อจัดหมวดสาเหตุ
!python -m src.summarize --error-sample 50 --config configs/final.yaml

# สร้างรูปและตารางทั้งหมดจาก results/ ด้วยสคริปต์เดียว → figures/ บน Drive
!python make_figures.py
```

ในการสรุปต้นทุน ให้รายงานชนิด GPU ของ Colab ที่ใช้จริง (T4 / L4 / A100) แทน VRAM ของเครื่อง
เพราะเวลาต่อภาพขึ้นกับชนิด GPU และ `vlm_client` บันทึกชนิด GPU ไว้ใน log ทุก call แล้ว

**ตรวจว่ารันซ้ำได้ก่อนส่ง:** เปิด Colab session ใหม่ (Runtime → Disconnect and delete runtime)
รันเซลล์เริ่มต้น แล้วรัน 1 การทดลองจาก cache ต้องได้ตัวเลขเดิม

```python
!python run_experiment.py --config configs/final.yaml --fold 0 --cache-only
```

---

## กติกาที่ใช้ตลอดงาน

- **ห้ามดูผลบน test fold ก่อน freeze prompt** ทุกการปรับแต่งทำบน dev set เท่านั้น
- **ทุก call ของ VLM บันทึกลง JSONL บน Drive** เพื่อคำนวณ metric ใหม่ได้โดยไม่ต้องเรียกซ้ำ
- **ใช้ข้อมูลดิบเท่านั้น** ไม่ใช้ไฟล์ที่งานต้นแบบประมวลผลแล้ว
- **ไม่เทียบตัวเลขกับเล่มงานต้นแบบ** อ้างเล่มเฉพาะเป็นแนวทางด้านขั้นตอน
- **ของที่ต้องเก็บถาวรต้องอยู่บน Drive หรือ GitHub** อะไรที่อยู่ใน `/content` อย่างเดียวจะหายเมื่อ session ปิด
- **แก้โค้ดแล้ว push ทันที** ไม่แก้ไฟล์ใน `/content` ทิ้งไว้ข้าม session
- **ใช้ CPU runtime เมื่องานไม่ต้องใช้ GPU** และกด Disconnect เมื่อรันเสร็จ เพื่อประหยัด compute units
- นัดคุยอาจารย์ท้ายเฟส 1, 3, 4 และ 7

## ตรวจก่อนเชื่อผล

ก่อนนำผลการทดลองใดไปใส่ในเล่ม ต้องผ่านทุกข้อ:

- [ ] ใช้ prompt เวอร์ชันที่ freeze แล้ว (เช็ก git tag ใน log)
- [ ] ไม่มีภาพ test อยู่ในตัวอย่าง few-shot
- [ ] ประเมินครบ 171 ภาพ (หรือบอกจำนวนที่ล้มเหลว) — เช็กหลังใช้ `--resume` ว่าไม่มีภาพตกหล่นหรือซ้ำ
- [ ] อัตรา JSON ผิดรูปแบบไม่เกิน 2%
- [ ] มี 95% CI และค่า p หลัง Holm ทุกการเปรียบเทียบ
- [ ] บันทึก model ID, วันที่รัน และชนิด GPU (โมเดล API เปลี่ยนเวอร์ชันได้)

---

## อ้างอิง

อันดามัน นพนภาพร. (2567). *การแนะนำบรรจุภัณฑ์อาหารที่เหมาะสมตามรูปภาพของของหวานโดยใช้โมเดลการจำแนกประเภทหลายเลเบลและการค้นหาภาพสำหรับแพลตฟอร์มอีคอมเมิร์ซ*. วิทยานิพนธ์วิทยาศาสตรมหาบัณฑิต, มหาวิทยาลัยศิลปากร