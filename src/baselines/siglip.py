"""B1 — SigLIP zero-shot

ขั้นที่ 1  --extract  สกัด embedding (ควรใช้ GPU) แล้วเก็บไว้ใช้ซ้ำใน stage 2 และการค้นคืนตัวอย่าง few-shot
          data/processed/embeddings/siglip_desserts.npz    ภาพขนมทุกภาพ
          data/processed/embeddings/siglip_packaging.npz   ภาพกล่องทุกภาพ (พร้อม sku, group_id)
          data/processed/embeddings/siglip_text.npz        ข้อความอธิบายประเภทกล่องทุกแบบ
          data/processed/embeddings/siglip_meta.json       checkpoint, logit_scale, logit_bias
ขั้นที่ 2  (ไม่ใส่ --extract)  ประเมินผล ใช้ CPU ได้
  L1: เทียบภาพขนมกับข้อความอธิบาย 4 ประเภท -> softmax -> ทำนายประเภทที่ prob >= tau (อย่างน้อยอันดับ 1)
      เลือกชุดข้อความ (PROMPT_SETS) และ tau บน dev set ด้วย macro-F1
  L2: cosine ระหว่างภาพขนมกับภาพตัวแทนกลุ่ม (rep_image ใน catalog_groups.csv)  -> B1
      และแบบเฉลี่ยทุกภาพในกลุ่ม -> B1_groupmean (เสริม)
  L3: cosine ระหว่างภาพขนมกับค่าเฉลี่ย embedding ของภาพ SKU นั้น

ใช้:  python -m src.baselines.siglip --extract    (GPU)
      python -m src.baselines.siglip              -> results/B1_*.csv, results/B1_groupmean_*.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import EvalData, evaluate, load_eval_data, save_run
from ..metrics import macro_f1

# ชุดข้อความอธิบายประเภทกล่อง (อังกฤษ เพราะ SigLIP ฝึกด้วยข้อความอังกฤษเป็นหลัก) — เลือกชุดที่ดีที่สุดบน dev
PROMPT_SETS: dict[str, dict[str, str]] = {
    "name": {
        "CakeBox": "a photo of a cake box.",
        "FlatPastryBox": "a photo of a flat pastry box.",
        "SnackBox": "a photo of a snack box.",
        "CookieBagBox": "a photo of a cookie bag.",
    },
    "fits": {
        "CakeBox": "a dessert that should be packed in a cake box.",
        "FlatPastryBox": "a dessert that should be packed in a flat pastry box.",
        "SnackBox": "a dessert that should be packed in a snack box.",
        "CookieBagBox": "a dessert that should be packed in a cookie bag.",
    },
    "describe": {
        "CakeBox": "bakery packaging: a tall box for a whole cake.",
        "FlatPastryBox": "bakery packaging: a flat shallow box for pastries laid side by side.",
        "SnackBox": "bakery packaging: a small snack box for a few small desserts.",
        "CookieBagBox": "bakery packaging: a bag or pouch for cookies and small baked snacks.",
    },
}
TAU_GRID = [round(x, 2) for x in np.arange(0.20, 0.71, 0.05)]


def emb_dir(data: EvalData) -> Path:
    return data.paths["processed"] / "embeddings"


# ---------------------------------------------------------------- extract (GPU)


def _as_tensor(f):
    """transformers บางเวอร์ชันคืน ModelOutput แทน tensor"""
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        if hasattr(f, attr) and getattr(f, attr) is not None:
            return getattr(f, attr)
    return f


def extract(data: EvalData, batch_size: int = 32) -> None:
    import torch
    from PIL import Image
    from transformers import AutoModel, AutoProcessor

    ckpt = data.cfg["models"]["siglip"]["checkpoint"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"โหลด {ckpt} บน {device} ({dtype})")
    model = AutoModel.from_pretrained(ckpt, torch_dtype=dtype).to(device).eval()
    proc = AutoProcessor.from_pretrained(ckpt)
    out = emb_dir(data)
    out.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def embed_images(paths: list[str]) -> np.ndarray:
        vecs = []
        for i in range(0, len(paths), batch_size):
            ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
            x = proc(images=ims, return_tensors="pt").to(device)
            f = _as_tensor(model.get_image_features(pixel_values=x["pixel_values"].to(dtype)))
            vecs.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
            print(f"\r  {min(i + batch_size, len(paths))}/{len(paths)}", end="")
        print()
        return np.concatenate(vecs)

    @torch.no_grad()
    def embed_texts(texts: list[str]) -> np.ndarray:
        x = proc(text=texts, padding="max_length", return_tensors="pt").to(device)
        f = _as_tensor(model.get_text_features(input_ids=x["input_ids"]))
        return torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy()

    bdir = data.paths["bakery_dir"]
    ids = sorted(data.meta.image_id)
    print(f"ภาพขนม {len(ids)} ภาพ")
    np.savez_compressed(out / "siglip_desserts.npz", image_id=np.array(ids), emb=embed_images([str(bdir / i) for i in ids]))

    inv = pd.read_csv(data.paths["inventory"] / "packaging_images.csv", dtype={"sku": str})
    inv = inv[inv.ok].reset_index(drop=True)
    sku2group = dict(zip(data.skus.sku, data.skus.group_id))
    print(f"ภาพกล่อง {len(inv)} ภาพ")
    np.savez_compressed(out / "siglip_packaging.npz", path=inv.path.to_numpy(), sku=inv.sku.to_numpy(),
                        group_id=inv.sku.map(sku2group).fillna("").to_numpy(), emb=embed_images(list(inv.path)))

    keys, texts = [], []
    for name, d in PROMPT_SETS.items():
        for t in data.box_types:
            keys.append(f"{name}|{t}")
            texts.append(d[t])
    np.savez_compressed(out / "siglip_text.npz", key=np.array(keys), emb=embed_texts(texts))
    meta = {"checkpoint": ckpt, "device": device, "dtype": str(dtype),
            "logit_scale": float(model.logit_scale.exp().item()), "logit_bias": float(getattr(model, "logit_bias", torch.tensor(0.)).item())}
    (out / "siglip_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"เขียน embedding ไว้ที่ {out}")


# ---------------------------------------------------------------- evaluate (CPU)


def emb_files(dessert_variant: str | None = None, box_variant: str | None = None) -> tuple[str, str]:
    """ชื่อไฟล์ embedding ภาพขนม/ภาพกล่อง · variant (E3) เช่น "seg-sam3" -> siglip_desserts__seg-sam3.npz"""
    return (f"siglip_desserts__{dessert_variant}.npz" if dessert_variant else "siglip_desserts.npz",
            f"siglip_packaging__{box_variant}.npz" if box_variant else "siglip_packaging.npz")


def load_embeddings(data: EvalData, dessert_variant: str | None = None, box_variant: str | None = None):
    d = emb_dir(data)
    fd, fp = emb_files(dessert_variant, box_variant)
    need = ["siglip_desserts.npz", "siglip_packaging.npz", "siglip_text.npz", "siglip_meta.json"]
    if any(not (d / f).exists() for f in need):
        raise SystemExit(f"ไม่พบ embedding ใน {d} — รัน python -m src.baselines.siglip --extract ก่อน (ใช้ GPU)")
    for f in (fd, fp):
        if not (d / f).exists():
            raise SystemExit(f"ไม่พบ {d / f} — สกัด embedding ของภาพที่ตัดพื้นหลังแล้ว (06_E3_segmentation ส่วน 6.3) ก่อน")
    des = np.load(d / fd, allow_pickle=True)
    pkg = np.load(d / fp, allow_pickle=True)
    txt = np.load(d / "siglip_text.npz", allow_pickle=True)
    meta = json.loads((d / "siglip_meta.json").read_text(encoding="utf-8"))
    return des, pkg, txt, meta


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12, None)


def type_probs(img_emb: np.ndarray, txt, prompt_set: str, box_types: list[str], logit_scale: float) -> np.ndarray:
    keys = list(txt["key"])
    T = np.stack([txt["emb"][keys.index(f"{prompt_set}|{t}")] for t in box_types])
    logits = logit_scale * img_emb @ T.T
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def l1_from_probs(probs: np.ndarray, box_types: list[str], tau: float) -> tuple[list[list[str]], list[list[str]]]:
    ranks, preds = [], []
    for p in probs:
        order = list(np.argsort(-p))
        rank = [box_types[i] for i in order]
        pred = [box_types[i] for i in order if p[i] >= tau] or rank[:1]
        ranks.append(rank)
        preds.append(pred)
    return ranks, preds


def tune_l1_on_dev(data: EvalData, E: dict[str, np.ndarray], txt, scale: float) -> dict:
    dev = data.dev_images
    X = np.stack([E[i] for i in dev])
    trues = [{t for t, r in data.gt1.get(i, {}).items() if r >= data.thr} for i in dev]
    results = []
    for ps in PROMPT_SETS:
        probs = type_probs(X, txt, ps, data.box_types, scale)
        for tau in TAU_GRID:
            _, preds = l1_from_probs(probs, data.box_types, tau)
            results.append({"prompt_set": ps, "tau": tau, "dev_macro_f1": macro_f1([set(p) for p in preds], trues, data.box_types)})
    df = pd.DataFrame(results).sort_values(["dev_macro_f1", "tau"], ascending=[False, False])
    best = df.iloc[0].to_dict()
    return {"best": best, "grid": df.to_dict(orient="records")}


def run(data: EvalData, dessert_variant: str | None = None, box_variant: str | None = None, suffix: str = "",
        groupmean: bool = True, verbose: bool = True) -> dict:
    """B1 (+ B1_groupmean) · E3: ใส่ variant เพื่อใช้ embedding ของภาพที่ตัดพื้นหลัง แล้วตั้งชื่อผลด้วย suffix (เช่น "_segD")
    โปรโตคอลเดิมทุกอย่าง (เลือกชุดข้อความ/tau บน dev ใหม่ด้วย embedding ชุดนั้น) · คืน {ชื่อวิธี: ตารางรายภาพ}"""
    des, pkg, txt, meta = load_embeddings(data, dessert_variant, box_variant)
    E = dict(zip(des["image_id"], des["emb"]))
    path2emb = dict(zip(pkg["path"], pkg["emb"]))
    pk = pd.DataFrame({"path": pkg["path"], "sku": pkg["sku"].astype(str), "group_id": pkg["group_id"]})

    gids = list(data.groups.group_id)
    rep = []
    for p in data.groups.rep_image:
        if p not in path2emb:
            raise SystemExit(f"ไม่พบ embedding ของภาพตัวแทน {p} — รัน --extract ใหม่หลัง build_catalog")
        rep.append(path2emb[p])
    G_rep = _norm(np.stack(rep))
    G_mean = _norm(np.stack([pkg["emb"][pk.index[pk.group_id == g]].mean(axis=0) for g in gids]))
    skus = list(data.skus.sku)
    S_mean = _norm(np.stack([pkg["emb"][pk.index[pk.sku == s]].mean(axis=0) for s in skus]))

    tuned = tune_l1_on_dev(data, E, txt, meta["logit_scale"])
    ps, tau = tuned["best"]["prompt_set"], float(tuned["best"]["tau"])
    if verbose:
        print(f"เลือกบน dev: prompt_set={ps}, tau={tau} (dev macro-F1 {tuned['best']['dev_macro_f1']:.3f})")

    imgs = data.test_images
    X = np.stack([E[i] for i in imgs])
    ranks1, preds1 = l1_from_probs(type_probs(X, txt, ps, data.box_types, meta["logit_scale"]), data.box_types, tau)
    order_s = np.argsort(-(X @ S_mean.T), axis=1)
    out = {}
    for method, G in (("B1", G_rep), ("B1_groupmean", G_mean))[:2 if groupmean else 1]:
        method = method + suffix
        order_g = np.argsort(-(X @ G.T), axis=1)
        preds = {img: {"L1_rank": ranks1[n], "L1_pred": preds1[n], "L2": [gids[j] for j in order_g[n]],
                       "L3": [skus[j] for j in order_s[n]]} for n, img in enumerate(imgs)}
        per = evaluate(method, preds, data)
        extra = {"checkpoint": meta["checkpoint"], "L1_prompt_set": ps, "L1_prompts": PROMPT_SETS[ps], "L1_tau": tau,
                 "L2_group_embedding": "mean of all images in group" if method.startswith("B1_groupmean") else "representative image",
                 "L3_sku_embedding": "mean of SKU images", "dev_tuning": tuned,
                 "dessert_embeddings": emb_files(dessert_variant, box_variant)[0],
                 "packaging_embeddings": emb_files(dessert_variant, box_variant)[1]}
        path = save_run(method, preds, per, data, extra)
        out[method] = per
        if verbose:
            print(f"{method}: L1 Jaccard {per.L1_jaccard.mean():.3f} · L2 nDCG@5 {per['L2_ndcg@5'].mean():.3f} · "
                  f"L2 Hit@1 {per['L2_hit@1'].mean():.3f} · L3 nDCG@10 {per['L3_ndcg@10'].mean():.3f} -> {path}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--extract", action="store_true", help="สกัด embedding (ใช้ GPU)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)
    data = load_eval_data(args.config)
    if args.extract:
        extract(data, args.batch_size)
    else:
        run(data)


if __name__ == "__main__":
    main()
