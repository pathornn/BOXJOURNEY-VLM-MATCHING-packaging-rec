"""SigLIP embedding ของภาพที่ตัดพื้นหลังแล้ว (ควรใช้ GPU) — ไฟล์แยก ไม่เขียนทับ embedding เดิมของเฟส 2

    data/processed/embeddings/siglip_desserts__seg-<วิธี>.npz    image_id, emb   (ลำดับเดียวกับ siglip_desserts.npz)
    data/processed/embeddings/siglip_packaging__seg-<วิธี>.npz   path, sku, group_id, emb  (path = path ดิบ เหมือนไฟล์เดิม)

key ยังเป็นของภาพดิบ เพื่อให้ stage 2 / B1 หยิบใช้แทนกันได้ทันที · ภาพที่ fallback ใช้ภาพดิบ (embedding จะเท่าของเดิม)
checkpoint / dtype / preprocessing เหมือน src.baselines.siglip.extract ทุกอย่าง — ตรวจด้วย check_consistency
"""
from __future__ import annotations

import json

import numpy as np

from .store import SegStore


def variant_name(method: str) -> str:
    return f"seg-{method}"


def load_siglip(ckpt: str):
    import torch
    from transformers import AutoModel, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(ckpt, torch_dtype=dtype).to(device).eval()
    return model, AutoProcessor.from_pretrained(ckpt), device, dtype


def embed_paths(model, proc, device, dtype, paths: list[str], batch_size: int = 32, label: str = "") -> np.ndarray:
    import torch
    from PIL import Image

    from ..baselines.siglip import _as_tensor

    vecs = []
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            x = proc(images=ims, return_tensors="pt").to(device)
            f = _as_tensor(model.get_image_features(pixel_values=x["pixel_values"].to(dtype)))
            vecs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
            print(f"\r  {label} {min(i + batch_size, len(paths))}/{len(paths)}", end="", flush=True)
    print()
    return np.concatenate(vecs) if vecs else np.zeros((0, 0), dtype=np.float32)


def extract_variant(data, kind: str, store: SegStore, batch_size: int = 32, model_bundle=None, overwrite: bool = False) -> str:
    """สกัด embedding ของภาพชุด store (kind = dessert | box) -> คืน path ไฟล์ npz"""
    from ..baselines.siglip import emb_dir, load_embeddings

    out_dir = emb_dir(data)
    v = variant_name(store.method)
    fn = out_dir / (f"siglip_desserts__{v}.npz" if kind == "dessert" else f"siglip_packaging__{v}.npz")
    meta_p = out_dir / f"siglip_{kind}__{v}.json"
    if fn.exists() and meta_p.exists() and not overwrite:
        if json.loads(meta_p.read_text(encoding="utf-8")).get("manifest_sha") == store.sha():
            print(f"มีแล้ว: {fn.name} (manifest ตรงกัน)")
            return str(fn)
        print(f"{fn.name}: manifest เปลี่ยน -> สกัดใหม่")
    des, pkg, _, meta = load_embeddings(data)
    model, proc, device, dtype = model_bundle or load_siglip(meta["checkpoint"])
    if kind == "dessert":
        ids = [str(x) for x in des["image_id"]]
        paths = [store.path(i, data.paths["bakery_dir"] / i) for i in ids]
        np.savez_compressed(fn, image_id=np.array(ids), emb=embed_paths(model, proc, device, dtype, paths, batch_size, "ขนม"))
    else:
        raw = [str(x) for x in pkg["path"]]
        paths = [store.path(p, p) for p in raw]
        np.savez_compressed(fn, path=pkg["path"], sku=pkg["sku"], group_id=pkg["group_id"],
                            emb=embed_paths(model, proc, device, dtype, paths, batch_size, "กล่อง"))
    meta_p.write_text(json.dumps({"checkpoint": meta["checkpoint"], "manifest_sha": store.sha(), "kind": kind,
                                  "method": store.method, "n_seg": int(sum(store.ok(k) for k in (ids if kind == "dessert" else raw))),
                                  "device": device, "dtype": str(dtype)}, indent=2), encoding="utf-8")
    print(f"เขียน {fn}")
    return str(fn)


def check_consistency(data, n: int = 16, model_bundle=None) -> float:
    """สกัดภาพดิบ n ภาพด้วยโค้ดนี้แล้วเทียบกับ embedding เดิม — cosine ต่ำสุดควร >= 0.995 (ไม่งั้น checkpoint/โค้ดต่างจากเฟส 2)"""
    from ..baselines.siglip import load_embeddings

    des, _, _, meta = load_embeddings(data)
    ids = [str(x) for x in des["image_id"][:n]]
    model, proc, device, dtype = model_bundle or load_siglip(meta["checkpoint"])
    e = embed_paths(model, proc, device, dtype, [str(data.paths["bakery_dir"] / i) for i in ids], label="ตรวจ")
    return float(np.min(np.sum(e * des["emb"][:n], axis=1)))
