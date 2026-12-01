# boxjourney-vlm-matching

แนะนำกล่องบรรจุภัณฑ์จากภาพขนมด้วย Vision-Language Model (VLM) แบบ zero-shot และ few-shot
เทียบกับ baseline ที่ไม่ใช้ VLM บนชุดทดสอบเดียวกัน โดยใช้ข้อมูลดิบของ BoxJourney

> แผนงานฉบับเต็มอยู่ในเอกสาร **"การจับคู่บรรจุภัณฑ์กับภาพขนมด้วย Vision-Language Model (VLM)"**
> และรายการงานรายเฟสอยู่ใน **"To-do list การทดลอง VLM Matching"**

---

## สารบัญ

- [ภาพรวมไปป์ไลน์](#ภาพรวมไปป์ไลน์)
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
| E4 ขนาด | RQ4 | S0–S4, S2-noise |

---

## โครงสร้างโฟลเดอร์

```
boxjourney-vlm-matching/
├── config.yaml              # path, seed, model ID, τ, K — แก้ที่นี่ที่เดียว
├── configs/                 # config ของแต่ละการทดลอง (override ค่าใน config.yaml)
│   ├── dev/                 #   ใช้ตอนออกแบบ prompt (เฟส 3)
│   ├── E1/ E2/ E3/ E4/
├── data/
│   ├── raw/                 # สำเนาข้อมูลดิบ — ห้ามแก้ (ไม่ commit)
│   └── processed/           # catalog, ground truth, splits, sizes, embeddings
├── prompts/                 # prompt ทุกเวอร์ชัน (freeze ด้วย git tag)
├── src/
│   ├── vlm_client.py        # ask(model, images, prompt, schema) + log + cache
│   ├── data/                # สคริปต์เฟส 1
│   ├── baselines/           # B0, B1
│   ├── segmentation/        # YOLOv8 (ขนม), SAM 3 (กล่อง)
│   ├── stage1_type.py
│   ├── stage2_candidates.py
│   ├── stage3_rerank.py
│   ├── pipeline.py
│   ├── metrics.py
│   ├── stats.py
│   ├── summarize.py
│   └── blind/               # ฟอร์มประเมิน blind (เฟส 8)
├── tests/                   # unit test ของ metrics และ stats
├── runs/                    # log ดิบของทุก call (JSONL) — ไม่ commit, สำรองไป Drive
├── results/                 # ตาราง CSV / markdown ที่สรุปจาก runs/
├── figures/
├── run_experiment.py
├── make_figures.py
├── requirements.txt
├── .env.example
└── .gitignore
```

`.gitignore` ต้องมีอย่างน้อย: `.env`, `data/raw/`, `data/processed/*.npy`, `runs/`, `*.pt`, `*.keras`, `*.safetensors`
(GitHub ไม่รับไฟล์ใหญ่เกิน 100 MB และ API key ห้ามขึ้น repo)

---

## การติดตั้ง (เฟส 0)

### 1. สิ่งที่ต้องมี

- Python 3.10 ขึ้นไป
- NVIDIA GPU + CUDA (ในแล็บใช้ RTX 4070 Ti 12 GB)
- API key ของผู้ให้บริการ VLM ที่เลือก

### 2. Clone และสร้าง environment

```bash
git clone <repo-url> boxjourney-vlm-matching
cd boxjourney-vlm-matching

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

ไลบรารีหลักใน `requirements.txt`: `torch`, `transformers`, `open_clip_torch`, `ultralytics`, `pandas`,
`scikit-learn`, `scipy`, `matplotlib`, `pillow`, `pyyaml`, `python-dotenv`, `pytest`
(ตรึงเวอร์ชันทุกตัวด้วย `pip freeze > requirements.txt` หลังติดตั้งเสร็จ)

### 3. ตรวจ GPU

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
nvidia-smi                         # ดู VRAM ที่ว่างจริง
```

### 4. VLM open-weight (รันในแล็บ)

```bash
pip install vllm                   # หรือใช้ transformers ตรงๆ ถ้า vLLM ติดตั้งไม่ได้
```

รุ่น 8B แบบ bf16 ใช้ VRAM เกิน 12 GB ให้ใช้รุ่น quantized (FP8 / AWQ 4-bit) หรือรุ่น 4B, 2B
ตั้ง model ID ที่ใช้จริงไว้ใน `config.yaml` แล้วเปิด server:

```bash
vllm serve <model-id-ใน-config> \
  --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 8}' \
  --port 8000
```

ทดสอบส่งภาพ 1 ภาพ:

```bash
python -m src.vlm_client --model qwen3vl-8b --image data/raw/bakery/bakery_1.jpg \
  --prompt "Describe this dessert in one sentence."
```

### 5. VLM ผ่าน API

```bash
cp .env.example .env               # ใส่ API key ใน .env (ห้าม commit)
python -m src.vlm_client --model api-main --image data/raw/bakery/bakery_1.jpg \
  --prompt "Describe this dessert in one sentence." --json-schema prompts/schema_test.json
```

ก่อนเริ่มทดลองจริง:
- จดราคาต่อ token จากหน้า official ณ วันที่เริ่ม
- ตั้งงบสูงสุดและ usage alert ในหน้าบัญชี
- เช็กว่าใช้ batch API ได้ไหม (ราคาถูกกว่า)

### 6. ตัวเรียก VLM กลาง (`src/vlm_client.py`)

ทุกการเรียก VLM ต้องผ่านฟังก์ชันนี้เท่านั้น:

```python
from src.vlm_client import ask
result = ask(model="qwen3vl-8b", images=[...], prompt="...", schema={...})
```

สิ่งที่ฟังก์ชันนี้ทำให้อัตโนมัติ:
- `temperature = 0` และตั้ง seed ถ้าโมเดลรองรับ
- ตรวจ JSON ถ้าผิดรูปแบบเรียกซ้ำ 1 ครั้ง และนับจำนวนครั้งที่ผิด
- retry เมื่อเจอ API error หรือ rate limit
- เขียน log ทุก call ลง `runs/<run_id>.jsonl` (model ID, เวอร์ชัน prompt, รหัสภาพ, ลำดับ candidate, คำตอบดิบ, token, เวลา)
- cache: ถ้าเคยถามคำถามเดิมกับโมเดลเดิมแล้ว ใช้คำตอบเดิม ไม่เสียเงินซ้ำ

---

## config.yaml

```yaml
seed: 42

paths:
  raw: data/raw
  processed: data/processed
  runs: runs
  results: results

models:
  qwen3vl-8b:   { backend: vllm, model_id: "<ใส่ model ID ที่ใช้จริง>", base_url: "http://localhost:8000/v1" }
  qwen3vl-4b:   { backend: vllm, model_id: "<...>", base_url: "http://localhost:8000/v1" }
  api-main:     { backend: api,  model_id: "<ใส่ model ID ที่มีเวอร์ชัน>" }
  siglip:       { checkpoint: "<ใส่ชื่อ checkpoint>" }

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

แต่ละเฟสต้องได้ไฟล์ส่งท้ายครบก่อนเริ่มเฟสถัดไป

### เฟส 1 — เตรียมข้อมูล (สัปดาห์ 1–2)

**ได้:** `catalog_groups.csv`, `ground_truth_L1/L2/L3.csv`, `splits.json`, `dessert_tags.csv`, `dessert_sizes.csv`

```bash
# 1.1 คัดลอกเฉพาะข้อมูลดิบจากโฟลเดอร์งานต้นแบบ แล้วทำ data_inventory.md
python -m src.data.copy_raw --source "<path>/BoxJourney_2026-08-30" --dest data/raw
python -m src.data.inventory                 # นับไฟล์, ตรวจภาพเสีย/ซ้ำ

# 1.2 tag ชนิดขนม (สมาชิก 2 คนกรอกแยกกัน แล้วรวม)
python -m src.data.merge_dessert_tags \
  --a data/processed/tags_a.csv --b data/processed/tags_b.csv   # คำนวณ Cohen's κ, ออกรายการที่ต้องให้คนที่สามตัดสิน

# 1.3 catalog กล่อง (4 ประเภท, จัดกลุ่ม ประเภท+ขนาด)
python -m src.data.build_catalog

# 1.4 ground truth 3 ระดับจาก label รายคน (user_state.json)
python -m src.data.build_ground_truth

# 1.5 แบ่ง dev 30 ภาพ + 5-fold ของ 171 ภาพ
python -m src.data.make_splits

# 1.6 ขนาดขนม (เฉลี่ยของ 2 คน + ชุดมี noise ±20%)
python -m src.data.make_sizes \
  --a data/processed/sizes_a.csv --b data/processed/sizes_b.csv
```

**ไม่คัดลอก** ไฟล์ที่งานต้นแบบประมวลผลแล้ว: `labeled_df_majority.csv`, `labeled_majority_aug.csv`,
`augmented_images/`, ไฟล์ `.npy`, โมเดล `.keras`

### เฟส 2 — โค้ดประเมินผลและ baseline (สัปดาห์ 3–4)

**ได้:** `src/metrics.py` (ผ่าน test), `results/B0.csv`, `results/B1.csv`

```bash
# เขียน metrics และ stats ก่อนรันอะไรทั้งนั้น แล้วต้องผ่าน test
pytest tests/ -v

# B0 — กลุ่มยอดนิยม (นับจาก train fold)
python -m src.baselines.popular --folds 0 1 2 3 4

# B1 — SigLIP zero-shot (สกัด embedding ครั้งเดียว เก็บเป็น .npy ใช้ต่อใน stage 2 และ few-shot)
python -m src.baselines.siglip --extract
python -m src.baselines.siglip --folds 0 1 2 3 4

# ตาราง baseline + 95% CI
python -m src.summarize results/B0.csv results/B1.csv
```

### เฟส 3 — ไปป์ไลน์ VLM และ prompt (สัปดาห์ 5)

**ทำบน dev set 30 ภาพเท่านั้น** **ได้:** prompt v1 (git tag), candidate recall@24

```bash
# stage 1: ลอง prompt หลายแบบ จดผลใน prompt_log.md
python run_experiment.py --config configs/dev/stage1_v0.yaml --split dev

# stage 2: วัด candidate recall@K (ถ้า < 0.8 ลอง K = 16, 24, 32, 48)
python -m src.stage2_candidates --split dev --K 24 --report-recall

# stage 3: ทดสอบ rerank, เทียบสลับ 3 รอบกับรอบเดียว, รันซ้ำ 3 รอบวัดความคงที่
python run_experiment.py --config configs/dev/full_v0.yaml --split dev

# ดูภาพ grid ด้วยตาก่อนใช้จริง
python -m src.stage3_rerank --preview bakery_47.jpg --out figures/grid_preview.png
```

**Freeze ท้ายสัปดาห์ 5:**

```bash
git add prompts/ config.yaml
git commit -m "Freeze prompt v1"
git tag prompt-v1-frozen
git push origin prompt-v1-frozen
```

หลังจากนี้ห้ามแก้ prompt จนจบการทดลองหลัก ถ้าจำเป็นต้องแก้ ให้จดเหตุผลและรายงานเป็นข้อจำกัด

### เฟส 4 — E1 Zero-shot หลายโมเดล (สัปดาห์ 6)

**ได้:** ตาราง E1, โมเดลหลัก 2 ตัว (open-weight 1 + API 1)

```bash
# รันทีละ fold (แนะนำรัน fold 0 ก่อน แล้วเช็กค่าใช้จ่ายจริงเทียบกับที่ประมาณ)
python run_experiment.py --config configs/E1/Z2_qwen3vl-8b.yaml --fold 0

# รันครบทุก config × ทุก fold
for cfg in configs/E1/*.yaml; do
  for f in 0 1 2 3 4; do
    python run_experiment.py --config "$cfg" --fold "$f"
  done
done

# สรุปผล + เทียบกับ B0/B1 (paired bootstrap, Wilcoxon, McNemar, Holm)
python -m src.summarize --experiment E1 --compare B0 B1
```

### เฟส 5 — E2 Few-shot (สัปดาห์ 7–8)

**ได้:** ตาราง E2, ค่าตั้ง few-shot ที่ดีที่สุด

```bash
# k = 1, 3, 5 × random / retrieval × 2 โมเดล × 5 fold
for cfg in configs/E2/*.yaml; do
  for f in 0 1 2 3 4; do
    python run_experiment.py --config "$cfg" --fold "$f"
  done
done

python -m src.summarize --experiment E2 --compare E1_Z2
```

ตัวอย่าง few-shot ต้องมาจาก train fold ของรอบนั้นเท่านั้น `pipeline.py` ต้องตรวจเรื่องนี้ทุกครั้ง

### เฟส 6 — E3 Segmentation (สัปดาห์ 9–10)

**ได้:** ตาราง E3 แบบ 2 × 2

เตรียม segmentation ได้คู่ขนานตั้งแต่สัปดาห์ 3 เพราะต้องใช้เวลาเทรน:

```bash
# เทรน YOLOv8x-seg ด้วย FoodSeg103 ตามขั้นตอนในเล่มงานต้นแบบ
python -m src.segmentation.train_yolo --data <path>/foodseg103.yaml

# ตัดพื้นหลังภาพขนม 201 ภาพ และภาพตัวแทนกล่อง (SAM 3, prompt "box")
python -m src.segmentation.segment_desserts
python -m src.segmentation.segment_boxes --prompt box

# สุ่มตรวจด้วยตา 50 + 50 ภาพ แล้วสกัด SigLIP embedding ของภาพที่ตัดแล้ว
python -m src.segmentation.sample_for_review --n 50
python -m src.baselines.siglip --extract --segmented
```

รัน 2 × 2:

```bash
for cfg in configs/E3/*.yaml; do
  for f in 0 1 2 3 4; do
    python run_experiment.py --config "$cfg" --fold "$f"
  done
done

python -m src.summarize --experiment E3
```

### เฟส 7 — E4 ข้อมูลขนาดขนม (สัปดาห์ 11–12)

**ได้:** ตาราง E4, MAE ของขนาดที่ VLM ประมาณ

```bash
# S0, S1, S2, S3, S4, S2-noise × 2 โมเดล × 5 fold
for cfg in configs/E4/*.yaml; do
  for f in 0 1 2 3 4; do
    python run_experiment.py --config "$cfg" --fold "$f"
  done
done

python -m src.summarize --experiment E4 --size-mae --report-empty-candidates

# รันค่าตั้งสุดท้ายกับทุกโมเดลจาก E1 เพื่อได้ตารางรวม
python run_experiment.py --config configs/final.yaml --all-models --folds 0 1 2 3 4
```

### เฟส 8 — ประเมิน blind โดยผู้เชี่ยวชาญ (สัปดาห์ 12)

**ได้:** คะแนนผู้เชี่ยวชาญ, Krippendorff's α

```bash
# สุ่ม 40 ภาพจาก test fold, เอา top-3 ของ 3 ระบบมาสลับลำดับและซ่อนชื่อ
python -m src.blind.make_form --n 40 --systems B1 E1_best final

# หลังเก็บคะแนน: ถอดรหัสระบบ, α, Friedman + Wilcoxon/Holm, Spearman กับ metric อัตโนมัติ
python -m src.blind.analyze --responses data/processed/blind_responses.csv
```

### เฟส 9 — วิเคราะห์และเขียน (สัปดาห์ 13–14)

**ได้:** บทที่ 4–5, รูปและตารางทั้งหมด

```bash
# สุ่มภาพที่ทายผิด 50 ภาพเพื่อจัดหมวดสาเหตุ
python -m src.summarize --error-sample 50 --config configs/final.yaml

# สร้างรูปและตารางทั้งหมดจาก results/ ด้วยสคริปต์เดียว
python make_figures.py
```

**ตรวจว่ารันซ้ำได้ก่อนส่ง:** clone repo ใหม่ แล้วรัน 1 การทดลองจาก cache ต้องได้ตัวเลขเดิม

```bash
git clone <repo-url> /tmp/repro && cd /tmp/repro
cp -r <path>/runs ./runs                 # ใช้ cache เดิม ไม่ต้องเรียก API ซ้ำ
python run_experiment.py --config configs/final.yaml --fold 0 --cache-only
```

---

## กติกาที่ใช้ตลอดงาน

- **ห้ามดูผลบน test fold ก่อน freeze prompt** ทุกการปรับแต่งทำบน dev set เท่านั้น
- **ทุก call ของ VLM บันทึกลง JSONL** เพื่อคำนวณ metric ใหม่ได้โดยไม่ต้องเรียกซ้ำ
- **ใช้ข้อมูลดิบเท่านั้น** ไม่ใช้ไฟล์ที่งานต้นแบบประมวลผลแล้ว
- **ไม่เทียบตัวเลขกับเล่มงานต้นแบบ** อ้างเล่มเฉพาะเป็นแนวทางด้านขั้นตอน
- **สำรอง `runs/` ไป Google Drive ทุกวัน** ระหว่างรันการทดลอง
- นัดคุยอาจารย์ท้ายเฟส 1, 3, 4 และ 7

## ตรวจก่อนเชื่อผล

ก่อนนำผลการทดลองใดไปใส่ในเล่ม ต้องผ่านทุกข้อ:

- [ ] ใช้ prompt เวอร์ชันที่ freeze แล้ว (เช็ก git tag ใน log)
- [ ] ไม่มีภาพ test อยู่ในตัวอย่าง few-shot
- [ ] ประเมินครบ 171 ภาพ (หรือบอกจำนวนที่ล้มเหลว)
- [ ] อัตรา JSON ผิดรูปแบบไม่เกิน 2%
- [ ] มี 95% CI และค่า p หลัง Holm ทุกการเปรียบเทียบ
- [ ] บันทึก model ID และวันที่รัน (โมเดล API เปลี่ยนเวอร์ชันได้)

---

## อ้างอิง

อันดามัน นพนภาพร. (2567). *การแนะนำบรรจุภัณฑ์อาหารที่เหมาะสมตามรูปภาพของของหวานโดยใช้โมเดลการจำแนกประเภทหลายเลเบลและการค้นหาภาพสำหรับแพลตฟอร์มอีคอมเมิร์ซ*. วิทยานิพนธ์วิทยาศาสตรมหาบัณฑิต, มหาวิทยาลัยศิลปากร
