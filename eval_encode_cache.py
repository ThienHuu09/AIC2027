"""Stage 1: Collect all train/test KIS & TRAKE texts, translate VI->EN once (cached), and encode PE-Core + SigLIP2 sequentially.

Designed for 12-16 GB RAM CPU laptops:
- Batch-translates only Vietnamese texts (~90 strings from Excel) via Gemini and caches to eval_logs/translation_cache.json.
- Encodes PE-Core-B16-224 first, saves eval_logs/query_vecs_pe.npy, frees model from RAM.
- Encodes google/siglip2-base-patch16-224 second, saves eval_logs/query_vecs_sig.npy, frees model from RAM.
"""

from __future__ import annotations

import ast
import csv
import gc
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

EVAL_DIR = ROOT / "eval_logs"
EVAL_DIR.mkdir(parents=True, exist_ok=True)
TRANS_CACHE_PATH = EVAL_DIR / "translation_cache.json"
TEXT_INDEX_PATH = EVAL_DIR / "text_index.json"
PE_VECS_PATH = EVAL_DIR / "query_vecs_pe.npy"
SIG_VECS_PATH = EVAL_DIR / "query_vecs_sig.npy"
DATASET_PARSED_PATH = EVAL_DIR / "parsed_queries.json"

VI_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


def is_vietnamese(text: str) -> bool:
    return bool(text and VI_CHAR_RE.search(text))


def parse_int_list(val: str) -> list[int]:
    val = (val or "").strip()
    if not val:
        return []
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, (list, tuple)):
            return [int(x) for x in parsed]
        if isinstance(parsed, int):
            return [int(parsed)]
    except Exception:
        pass
    return [int(m) for m in re.findall(r"\d+", val)]


def split_clauses(text: str) -> list[str]:
    """Split multi-sentence KIS query into meaningful visual clauses."""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+|;\s+", text) if p and len(p.strip()) >= 8]
    return parts[:6] if len(parts) >= 2 else [text]


def load_kis_csv(path: Path, tag: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not path.is_file():
        return items
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            q = (row.get("query") or "").strip()
            vid = (row.get("video") or "").strip()
            if not q or not vid:
                continue
            sc = int(row.get("scene") or 0)
            ans = parse_int_list(row.get("answer_scenes") or "") or [sc]
            exact = parse_int_list(row.get("exact_scenes") or "") or [sc]
            segs = [(row.get(f"seg_{i}") or "").strip() for i in range(1, 5)]
            segs = [s for s in segs if s]
            clauses = segs if len(segs) >= 2 else split_clauses(q)
            items.append(
                {
                    "qid": f"{tag}_{row.get('source_id') or idx}",
                    "tag": tag,
                    "video": vid,
                    "scene": sc,
                    "answer_scenes": ans,
                    "exact_scenes": exact,
                    "query": q,
                    "clauses": clauses,
                    "is_vi": is_vietnamese(q),
                }
            )
    return items


def load_trake_csv(path: Path, tag: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not path.is_file():
        return items
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            vid = (row.get("video") or "").strip()
            if not vid:
                continue
            events: list[str] = []
            ans_list: list[list[int]] = []
            exact_list: list[list[int]] = []
            for e_i in range(1, 5):
                ev_txt = (row.get(f"event_{e_i}") or "").strip()
                sc_raw = (row.get(f"scene_{e_i}") or "").strip()
                if not ev_txt and not sc_raw:
                    continue
                if not ev_txt:
                    continue
                sc_val = int(sc_raw) if sc_raw.isdigit() else 0
                ans = parse_int_list(row.get(f"answer_scenes_{e_i}") or "") or ([sc_val] if sc_val else [])
                ex = parse_int_list(row.get(f"exact_scenes_{e_i}") or "") or ([sc_val] if sc_val else ans)
                events.append(ev_txt)
                ans_list.append(ans)
                exact_list.append(ex)
            if not events:
                continue
            whole_q = (row.get("query") or "").strip()
            ctx_q = (row.get("context_query") or "").strip()
            items.append(
                {
                    "qid": f"{tag}_{row.get('source_id') or idx}",
                    "tag": tag,
                    "video": vid,
                    "query": whole_q,
                    "context_query": ctx_q,
                    "events": events,
                    "answer_scenes": ans_list,
                    "exact_scenes": exact_list,
                    "is_vi": is_vietnamese(whole_q or " ".join(events)),
                }
            )
    return items


def translate_vi_texts_cached(vi_texts: list[str]) -> dict[str, str]:
    cache: dict[str, str] = {}
    if TRANS_CACHE_PATH.is_file():
        cache = json.loads(TRANS_CACHE_PATH.read_text(encoding="utf-8"))

    missing = [t for t in vi_texts if t and t not in cache]
    if not missing:
        print(f"[TRANSLATE] All {len(vi_texts)} Vietnamese strings hit disk cache.")
        return cache

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not api_key:
        print("[WARN] GEMINI_API_KEY missing; using raw Vietnamese strings.")
        for t in missing:
            cache[t] = t
        return cache

    from google import genai
    from google.genai import types as genai_types

    client = genai.Client(api_key=api_key)
    print(f"[TRANSLATE] Translating {len(missing)} Vietnamese strings via {model_name} in batches...")
    batch_sz = 15
    for s in range(0, len(missing), batch_sz):
        chunk = missing[s : s + batch_sz]
        numbered = "\n".join(f"{i+1}. {txt}" for i, txt in enumerate(chunk))
        prompt = (
            "Translate each numbered Vietnamese video-retrieval query below into concise, accurate English "
            "(under 60 words each), preserving every visual object, color, count, outfit, action, TV channel logo, "
            "and news ticker detail. Return ONLY a valid JSON array of strings of the exact same length.\n\n"
            f"{numbered}"
        )
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=genai_types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            arr = json.loads(resp.text)
            if not isinstance(arr, list) or len(arr) != len(chunk):
                raise ValueError(f"Expected list of {len(chunk)}, got {type(arr)}")
            for src, dst in zip(chunk, arr):
                cache[src] = str(dst).strip() or src
        except Exception as exc:
            print(f"[WARN] Batch translate fallback to single calls ({exc})")
            for src in chunk:
                try:
                    r1 = client.models.generate_content(
                        model=model_name,
                        contents=(
                            "Translate this Vietnamese visual search query to concise English (<60 words), "
                            f"preserving all visual details. Return ONLY the English text:\n{src}"
                        ),
                        config=genai_types.GenerateContentConfig(temperature=0.0),
                    )
                    cache[src] = (r1.text or "").strip().strip('"') or src
                except Exception as e2:
                    print(f"[WARN] Single translate failed: {e2}")
                    cache[src] = src

        TRANS_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[TRANSLATE] Cached {len(cache)} VI->EN translations to {TRANS_CACHE_PATH.name}")
    return cache


def encode_pe_all(texts: list[str]) -> np.ndarray:
    import core.vision_encoder.pe as pe
    import core.vision_encoder.transforms as pe_transforms

    t0 = time.time()
    cfg = os.environ.get("PE_MODEL_CONFIG", "PE-Core-B16-224")
    print(f"[PE-Core] Loading {cfg} on CPU (threads={os.cpu_count()})...")
    torch.set_num_threads(os.cpu_count() or 4)
    model = pe.CLIP.from_config(cfg, pretrained=True).to("cpu").eval()
    tokenizer = pe_transforms.get_text_tokenizer(model.context_length)

    out = np.zeros((len(texts), 1024), dtype=np.float16)
    bs = 64
    with torch.inference_mode():
        for s in range(0, len(texts), bs):
            batch = texts[s : s + bs]
            toks = tokenizer(batch).to("cpu")
            feats = model.encode_text(toks).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            out[s : s + bs] = feats.cpu().numpy().astype(np.float16)
            if (s // bs) % 10 == 0 or s + bs >= len(texts):
                print(f"  [PE-Core] Encoded {min(s + bs, len(texts))}/{len(texts)} ({time.time() - t0:.1f}s)")

    del model, tokenizer
    gc.collect()
    return out


def encode_siglip_all(texts: list[str]) -> np.ndarray:
    from transformers import AutoModel, AutoProcessor

    t0 = time.time()
    mname = os.environ.get("SIGLIP_MODEL_NAME", "google/siglip2-base-patch16-224")
    print(f"[SigLIP2] Loading {mname} on CPU (threads={os.cpu_count()})...")
    torch.set_num_threads(os.cpu_count() or 4)
    processor = AutoProcessor.from_pretrained(mname)
    model = AutoModel.from_pretrained(mname).to("cpu").eval()

    out = np.zeros((len(texts), 768), dtype=np.float16)
    bs = 64
    with torch.inference_mode():
        for s in range(0, len(texts), bs):
            batch = [t.lower() for t in texts[s : s + bs]]
            inputs = processor(text=batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            raw = model.get_text_features(**inputs)
            feats = raw if isinstance(raw, torch.Tensor) else (
                raw.pooler_output if getattr(raw, "pooler_output", None) is not None else raw.last_hidden_state[:, 0]
            )
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            out[s : s + bs] = feats.cpu().numpy().astype(np.float16)
            if (s // bs) % 10 == 0 or s + bs >= len(texts):
                print(f"  [SigLIP2] Encoded {min(s + bs, len(texts))}/{len(texts)} ({time.time() - t0:.1f}s)")

    del model, processor
    gc.collect()
    return out


def main() -> None:
    tc = ROOT / "testcase"
    datasets = {
        "train_kis_clean": load_kis_csv(tc / "data_train" / "kis_dev_clean.csv", "train_kis"),
        "train_kis_excel": load_kis_csv(tc / "data_train" / "kis_excel.csv", "train_kis_xl"),
        "train_trake_clean": load_trake_csv(tc / "data_train" / "trake_dev_clean.csv", "train_trake"),
        "train_trake_excel": load_trake_csv(tc / "data_train" / "trake_excel.csv", "train_trake_xl"),
        "test_kis_csv": load_kis_csv(tc / "data_test" / "kis.csv", "test_kis"),
        "test_kis_excel": load_kis_csv(tc / "data_test" / "kis_excel.csv", "test_kis_xl"),
        "test_trake_csv": load_trake_csv(tc / "data_test" / "trake.csv", "test_trake"),
        "test_trake_excel": load_trake_csv(tc / "data_test" / "trake_excel.csv", "test_trake_xl"),
    }
    for k, v in datasets.items():
        print(f"[DATA] {k:20s}: {len(v):4d} queries")

    # Collect all Vietnamese strings for one-time cached translation
    vi_pool: set[str] = set()
    for k, items in datasets.items():
        for it in items:
            if "clauses" in it:
                if is_vietnamese(it["query"]):
                    vi_pool.add(it["query"])
                for c in it["clauses"]:
                    if is_vietnamese(c):
                        vi_pool.add(c)
                # Cumulative progressive segments S1, S1+S2, S1+S2+S3, S1..S4
                for m in range(1, len(it["clauses"]) + 1):
                    cum = " ".join(it["clauses"][:m])
                    if is_vietnamese(cum):
                        vi_pool.add(cum)
            else:
                for txt in [it["query"], it["context_query"], *it["events"]]:
                    if is_vietnamese(txt):
                        vi_pool.add(txt)

    trans_map = translate_vi_texts_cached(sorted(vi_pool))

    def to_en(txt: str) -> str:
        txt = (txt or "").strip()
        if not txt:
            return ""
        return trans_map.get(txt, txt) if is_vietnamese(txt) else txt

    # Build deduplicated master English string table (plus raw Vietnamese for multilingual SigLIP2 comparison if needed)
    unique_texts: list[str] = []
    text_to_id: dict[str, int] = {}

    def reg(txt: str) -> int:
        txt = (txt or "").strip()
        if not txt:
            return -1
        if txt not in text_to_id:
            text_to_id[txt] = len(unique_texts)
            unique_texts.append(txt)
        return text_to_id[txt]

    for k, items in datasets.items():
        for it in items:
            if "clauses" in it:
                q_en = to_en(it["query"])
                it["q_en"] = q_en
                it["q_vec_id"] = reg(q_en)
                it["clause_en"] = [to_en(c) for c in it["clauses"]]
                it["clause_vec_ids"] = [reg(c_en) for c_en in it["clause_en"] if c_en]
                it["cum_vec_ids"] = [
                    reg(to_en(" ".join(it["clauses"][:m]))) for m in range(1, len(it["clauses"]) + 1)
                ]
            else:
                q_en = to_en(it["query"])
                ctx_en = to_en(it["context_query"]) or q_en
                ev_en = [to_en(e) for e in it["events"]]
                it["q_en"] = q_en
                it["ctx_en"] = ctx_en
                it["events_en"] = ev_en
                it["q_vec_id"] = reg(q_en)
                it["ctx_vec_id"] = reg(ctx_en)
                it["event_vec_ids"] = [reg(e) for e in ev_en]

    DATASET_PARSED_PATH.write_text(json.dumps(datasets, ensure_ascii=False, indent=2), encoding="utf-8")

    prev_texts: list[str] = []
    if TEXT_INDEX_PATH.is_file():
        prev_texts = json.loads(TEXT_INDEX_PATH.read_text(encoding="utf-8"))

    need_encode = (prev_texts != unique_texts) or (not PE_VECS_PATH.is_file()) or (not SIG_VECS_PATH.is_file())
    print(f"[TEXTS] Total unique strings to encode: {len(unique_texts)} (need_encode={need_encode})")

    if need_encode:
        TEXT_INDEX_PATH.write_text(json.dumps(unique_texts, ensure_ascii=False, indent=2), encoding="utf-8")
        pe_vecs = encode_pe_all(unique_texts)
        np.save(PE_VECS_PATH, pe_vecs)
        del pe_vecs
        gc.collect()

        sig_vecs = encode_siglip_all(unique_texts)
        np.save(SIG_VECS_PATH, sig_vecs)
        del sig_vecs
        gc.collect()
    print("[STAGE 1 DONE] Cached translations & PE-Core/SigLIP2 query embeddings.")


if __name__ == "__main__":
    main()
