"""เฟส 8 — ประเมินแบบ blind โดยผู้เชี่ยวชาญ

- make_form.py   เลือกระบบ, สุ่มภาพ, รวมกล่อง top-k ของทุกระบบต่อภาพ (pool) แล้วสลับลำดับและซ่อนชื่อระบบ,
                 สร้างภาพหน้าแบบฟอร์ม + Apps Script สร้าง Google Form + ไฟล์เฉลย (เก็บแยก ห้ามแชร์ผู้ประเมิน)
- agreement.py   Krippendorff's alpha (nominal / ordinal / interval) + bootstrap CI
- analyze.py     อ่านคำตอบ (CSV จาก Google Form หรือแบบยาว) → ถอดรหัสระบบ, QC, alpha, คะแนนระบบ,
                 Friedman + Wilcoxon/Holm, Spearman กับ metric อัตโนมัติ, รายงาน
"""
