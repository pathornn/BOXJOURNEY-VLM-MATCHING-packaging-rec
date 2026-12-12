# Prompt log (เฟส 3)

## 2026-12-04 06:55 · v2 · qwen3vl-4b · Tesla T4

dev 30 ภาพ · ไม่ได้ดูผลบน test · ความนิยมนับจาก 5 fold (ไม่ใช่ dev)

### Stage 1

| prompt | best tau | macro-F1 | Jaccard | exact | ประเภท/ภาพ | ล้ม |
|---|---|---|---|---|---|---|
| stage1_v0a | 0.800 | 0.574 | 0.467 | 0.167 | 2.067 | 0 |
| stage1_v0b | 0.700 | 0.643 | 0.467 | 0.133 | 2.033 | 0 |
| stage1_v0c | 0.100 | 0.486 | 0.419 | 0.167 | 2.033 | 0 |

เลือก `stage1_v0b` τ = 0.7 · leave-one-out Jaccard 0.506

### Stage 2 (α × β, L2 nDCG@5)

| alpha | 0.0 | 0.5 | 1.0 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|---|---|---|
| 0.000 | 0.202 | 0.291 | 0.325 | 0.345 | 0.362 | 0.360 |
| 1.000 | 0.285 | 0.357 | 0.327 | 0.345 | 0.362 | 0.360 |
| 2.000 | 0.280 | 0.362 | 0.397 | 0.347 | 0.362 | 0.360 |
| 4.000 | 0.270 | 0.361 | 0.405 | 0.412 | 0.426 | 0.360 |
| 8.000 | 0.248 | 0.373 | 0.405 | 0.412 | 0.437 | 0.432 |

เลือก {'sim': 'rep', 'mode': 'score', 'alpha': 8.0, 'beta': 2.0, 'floor': 2, 'K': 16} · dev 0.437 · leave-one-out 0.437

### Stage 3 (nDCG@5 ตาม λ)

| lambda | A | B | C |
|---|---|---|---|
| 0.000 | 0.437 | 0.437 | 0.437 |
| 0.250 | 0.436 | 0.441 | 0.440 |
| 0.500 | 0.437 | 0.441 | 0.438 |
| 1.000 | 0.425 | 0.442 | 0.438 |
| 2.000 | 0.421 | 0.430 | 0.441 |
| 4.000 | 0.405 | 0.419 | 0.434 |
| 8.000 | 0.399 | 0.425 | 0.425 |
| 1000.000 | 0.408 | 0.411 | 0.401 |

เลือก {'prompt': 'stage3_v0c', 'mode': 'rank', 'fusion_lambda': 1.0} · leave-one-out 0.421 · ต่างจาก Z1 +0.005

### สรุป dev

| method | n | L1_macro_f1 | L2_ndcg@5 | L2_hit@1 | L2_hit@5 | L3_ndcg@10 |
|---|---|---|---|---|---|---|
| B0_dev | 30 | 0.167 | 0.375 | 0.345 | 0.414 | 0.374 |
| B1_dev | 30 | 0.552 | 0.202 | 0.345 | 0.414 | 0.213 |
| v1 full | 30 | 0.643 | 0.211 | 0.172 | 0.483 | 0.223 |
| v2 Z1 (stage 1+2) | 30 | 0.643 | 0.437 | 0.414 | 0.552 | 0.451 |
| v2 Z2 (full) | 30 | 0.643 | 0.442 | 0.448 | 0.552 | 0.451 |
| v2 Z3 (no stage 1) | 30 | 0.167 | 0.362 | 0.345 | 0.448 | 0.366 |

JSON ผิดรูปแบบ 0.0% · ความคงที่ {'jaccard@5': 0.9851851851851853, 'same_top1': 1.0, 'sd_L2_ndcg@5': 0.0}

## 2026-12-05 12:27 · E2 few-shot · freeze stage1_fs_v1 = stage1_fs_v0a

- ตัด stage 3 ออกจากไปป์ไลน์หลักตั้งแต่ E2: ผล E1 บน test (คำถามที่ตั้งไว้ล่วงหน้า Z2 − Z1) ไม่ช่วยทุกโมเดล (−0.006 ถึง −0.015 L2 nDCG@5) และช้าลง 4–9 เท่า · ตัวเทียบของ E2 = E1_Z1
- เก็บโมเดล qwen3vl-2b, qwen3vl-4b, api-main · ค่าอื่นล็อกเหมือน E1 (τ, α, β, K)
- dev (qwen3vl-2b): zero-shot 0.337, B_knn k3 0.553, stage1_fs_v0a retrieval 0.459, stage1_fs_v0a random 0.322, stage1_fs_v0b retrieval 0.364, stage1_fs_v0b random 0.343
- กติกาเลือก: JSON ผิด ≤ 2% · ค่าเฉลี่ย retrieval + random สูงสุด · ต่าง < 0.01 ใช้ v0a

## 2026-12-07 04:49 · E3 segmentation · freeze

- เลิกใช้ api-main (Gemini) ตั้งแต่ E3 — open-weight เท่านั้น · ฐาน = E2 retrieval_k3 (prompt stage1_fs_v1 เดิม)
- ขนม: sam3 · กล่อง: sam3 · manifest {'dessert': '0ba9dc77e8ed', 'box': '0df073d66b82'}
- fallback: ขนม 11/201, กล่อง 11/3280 · ตรวจด้วยตา: ไม่มี

## 2026-12-07 09:01 · E4 ขนาด · freeze stage1_fs_size_v1 = stage1_fs_size_v0, size_est_v1 = size_est_v0a

- ไปป์ไลน์ = E2 retrieval_k3 x 4 cell ของ E3 (R, D, B, DB) · open-weight เท่านั้น
- กฎการพอดีหลัก = footprint (ค่าที่สามใน catalog ไม่ใช่ความสูงที่ใช้ได้: 76% ของกลุ่ม < 4 ซม.) · กฎ 3 ด้านเป็น S2h (สำรวจ)
- S4 ประมาณขนาดใน call แยก (คะแนนประเภทเท่า S0) · dev (qwen3vl-2b): size_est_v0a/R rel err 0.600, size_est_v0a/D rel err 0.304, size_est_v0b/R rel err 0.581, size_est_v0b/D rel err 0.594

## 2026-12-08 · เพิ่มโมเดล + E4 ใช้เฉพาะ S2

- VLM ที่ทดลองทุกเฟส (config.yaml -> experiment_models): qwen3vl-2b, qwen3vl-4b, gemma4-e4b, internvl2.5-4b, ovis2-4b, phi3.5-vision
  โมเดลใหม่ใช้ prompt / ค่าตั้งที่ freeze แล้วทุกตัว (stage1_v1, stage3_v1, stage1_fs_v1, τ, α, β, K, λ) — ไม่ปรับ prompt ต่อโมเดล
- E4 เหลือเงื่อนไขเดียว: S2 (ผู้ใช้กรอกขนาด -> ดันกล่องที่ใส่ไม่ลงไปท้าย, กฎ footprint) เทียบ S0 (= ผล E3) ·
  ตัด S1, S3, S4, S2n, S2h ออก -> ลบ prompts stage1_fs_size_v0/v1, size_est_v0a/v0b/v1 และ src/size_est.py (อยู่ใน git history)
- ค่าตั้งสุดท้ายต่อโมเดล = cell ที่ E3 เลือก + S2 (กำหนดล่วงหน้า ไม่เลือกจากผล test)

## 2026-12-12 · ตัด qwen3vl-2b และ phi3.5-vision ออกจากการทดลอง

- experiment_models เหลือ 4 ตัว: qwen3vl-4b, gemma4-e4b, internvl2.5-4b, ovis2-4b
- ไม่แก้ prompt / ค่าตั้งที่ freeze แล้ว · การออกแบบบน dev ที่เคยใช้ qwen3vl-2b (5.1 few-shot, ขนาด S1–S4) เป็นประวัติ ไม่ย้อนแก้
- ผลที่รันแล้วของ 2 โมเดลยังอยู่บน Drive · configs/{E1..E4,final} ของ 2 โมเดลย้ายไป configs/excluded/
- Holm ที่ข้ามโมเดล (E3 factorial, E4 S2 − S0 ฯลฯ) คิดใหม่บน 4 โมเดล: 09 กรองแถวแล้วคิด Holm ใหม่ตามกติกาเดิม (ค่า p รายคู่ไม่เปลี่ยน เพราะแต่ละคู่ bootstrap ด้วย seed ของตัวเอง) · รายงาน E1–E4 อัปเดตเมื่อรันส่วนวิเคราะห์ของ 04–07 ใหม่
