"""E3 Segmentation (เฟส 6) — ตัดพื้นหลังภาพขนมและภาพกล่อง แล้วเก็บผลบน Drive ใช้ซ้ำทุกการทดลอง

    masks.py      ทำความสะอาด mask, วางบนพื้นขาว, กติกา fallback (ไม่ต้องใช้ GPU)
    store.py      SegStore: map ภาพดิบ -> ภาพที่ตัดแล้ว ตาม manifest (ภาพที่ fallback ใช้ภาพดิบ)
    backends.py   ตัวตัดภาพ: SAM 3 (โมเดลสำเร็จรูป ตัดตามข้อความ) — โหลดเฉพาะตอนใช้
    run.py        ตัดภาพทั้งชุด (resume ได้) -> data/processed/segmentation/<dessert|box>/<วิธี>/
    embed.py      SigLIP embedding ของภาพที่ตัดแล้ว (ไฟล์แยกจากของเดิม ไม่เขียนทับ)
    review.py     ภาพซ้อน mask, แผ่นรวมภาพ, เครื่องมือให้คนตรวจ (ipywidgets)
"""
from .masks import SEG_DEFAULTS, seg_kind_cfg  # noqa: F401
from .store import SegStore, seg_root  # noqa: F401
