"""N0N-L1NERS Backend — PE-Core + SigLIP2 Fusion, TRAKE DP/Beam, and Hybrid DB Store.

Replaces Qdrant with HybridSearchStore (MongoDB / Elasticsearch + FAISS & SQLite FTS5).
Preserves all paths, DRES v2 proxy endpoints, CSV submission rules, Rocchio feedback,
Gemini VI->EN translation, and media endpoints from the original servermoi.py.
"""

from __future__ import annotations

import argparse
import csv
import functools
import hashlib
import hmac
import io
import json
import os
import random as py_random
import re
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import requests
import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from PIL import Image
from pydantic import BaseModel

from search_db import (
    DEFAULT_FUSION_CONFIG,
    HybridSearchStore,
    extract_scene_number,
    fuse_scores,
    solve_trake_sequences,
)

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ==========================================
# ENVIRONMENT & PATH CONFIGURATION
# ==========================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL_NAME = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
GEMINI_TRANSLATE_TEMPERATURE = float(os.environ.get("GEMINI_TRANSLATE_TEMPERATURE", "0.2"))
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()
MAX_QUERY_TOKENS = 70

SEARCH_DB_DIR = Path(os.environ.get("SEARCH_DB_DIR", str(Path(__file__).resolve().parent / "search_db")))
DB_BACKEND_PREF = os.environ.get("DB_BACKEND", "auto")  # "auto" | "mongodb" | "elasticsearch" | "sqlite"
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017")
MONGO_DB_NAME = os.environ.get("MONGO_DB", "aic_search")
ES_HOST = os.environ.get("ES_HOST", "http://127.0.0.1:9200")

PE_MODEL_CONFIG = os.environ.get("PE_MODEL_CONFIG", "PE-Core-B16-224")
SIGLIP_MODEL_NAME = os.environ.get("SIGLIP_MODEL_NAME", "google/siglip2-base-patch16-224")
GEMMA_EMBEDDING_MODEL_NAME = os.environ.get("GEMMA_MODEL_NAME", "google/embeddinggemma-300m")

BASE_IMAGE_DIRS = [
    r"C:\AIC2026\dataset_webp",
    r"E:\dataset batch 2",
]
VIDEO_DIRS = [
    r"C:\AIC2026\video",
    r"F:\videos",
]
VIDEO_EXTENSIONS = [".mp4", ".mov", ".mkv", ".webm", ".avi"]
VIDEO_MIME_TYPES = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}

THUMB_CACHE_DIR = Path(__file__).resolve().parent / "_thumb_cache"
THUMB_CACHE_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
SUBMISSION_DIR = r"C:\Users\XPS 15 9570\Downloads\submission"

# ==========================================
# CPU THREADING & GEMINI INIT
# ==========================================
device = os.environ.get("INFERENCE_DEVICE", "cpu")
num_cores = os.cpu_count() or 4
torch.set_num_threads(num_cores)
os.environ["OMP_NUM_THREADS"] = str(num_cores)
os.environ["MKL_NUM_THREADS"] = str(num_cores)

gemini_client = None
if genai is not None and GEMINI_API_KEY:
    try:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY)
    except Exception as exc:
        print(f"[WARN] Could not initialize Gemini client: {exc}")

_arg_parser = argparse.ArgumentParser(add_help=False)
_arg_parser.add_argument("--db-dir", type=Path, default=SEARCH_DB_DIR)
_arg_parser.add_argument("--port", type=int, default=8000)
_cli_args, _ = _arg_parser.parse_known_args()
SEARCH_DB_DIR = _cli_args.db_dir


def resolve_image_abs_path(image_path: str) -> str:
    if os.path.isabs(image_path) and os.path.exists(image_path):
        return image_path
    rel = str(image_path).replace("/", os.sep).lstrip("\\/")
    for base in BASE_IMAGE_DIRS:
        candidate = os.path.join(base, rel)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(BASE_IMAGE_DIRS[0], rel)


def resolve_video_abs_path(filename: str) -> str:
    base = str(filename).strip()
    for ext in VIDEO_EXTENSIONS:
        if base.lower().endswith(ext):
            base = base[: -len(ext)]
            break
    for base_dir in VIDEO_DIRS:
        for ext in VIDEO_EXTENSIONS:
            candidate = os.path.join(base_dir, base + ext)
            if os.path.exists(candidate):
                return candidate
    return os.path.join(VIDEO_DIRS[0], base + VIDEO_EXTENSIONS[0])


# ==========================================
# DATABASE & ENCODER HUB (12 GB RAM SAFE)
# ==========================================
STORE = HybridSearchStore(
    SEARCH_DB_DIR,
    backend_pref=DB_BACKEND_PREF,
    mongo_uri=MONGO_URI,
    mongo_db_name=MONGO_DB_NAME,
    es_host=ES_HOST,
)
STORE.load()


class EncoderHub:
    """Loads only the text/image encoders matching active vector slots to save RAM on 12 GB CPU."""

    def __init__(self) -> None:
        self.pe_model = None
        self.pe_tokenizer = None
        self.pe_preprocess = None

        self.sig_model = None
        self.sig_processor = None

        self.legacy_model = None
        self.legacy_tokenizer = None
        self.legacy_preprocess = None

        self.asr_model = None

    def ensure_pe(self) -> bool:
        if self.pe_model is not None:
            return True
        try:
            import core.vision_encoder.pe as pe
            import core.vision_encoder.transforms as pe_transforms

            print(f"[MODEL] Loading PE-Core ({PE_MODEL_CONFIG}) on {device}...")
            model = pe.CLIP.from_config(PE_MODEL_CONFIG, pretrained=True).to(device).eval()
            self.pe_tokenizer = pe_transforms.get_text_tokenizer(model.context_length)
            self.pe_preprocess = pe_transforms.get_image_transform(model.image_size)
            self.pe_model = model
            print("[MODEL] PE-Core ready.")
            return True
        except Exception as exc:
            print(f"[WARN] PE-Core unavailable: {exc}")
            return False

    def ensure_siglip(self) -> bool:
        if self.sig_model is not None:
            return True
        try:
            from transformers import AutoModel, AutoProcessor

            print(f"[MODEL] Loading SigLIP2 ({SIGLIP_MODEL_NAME}) on {device}...")
            self.sig_processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_NAME)
            self.sig_model = AutoModel.from_pretrained(SIGLIP_MODEL_NAME).to(device).eval()
            print("[MODEL] SigLIP2 ready.")
            return True
        except Exception as exc:
            print(f"[WARN] SigLIP2 unavailable: {exc}")
            return False

    def ensure_legacy_clip(self) -> bool:
        if self.legacy_model is not None:
            return True
        try:
            import open_clip

            print(f"[MODEL] Loading fallback OpenCLIP DFN5B on {device}...")
            model, _, preprocess = open_clip.create_model_and_transforms(
                "ViT-H-14-quickgelu", pretrained="dfn5b", device=device
            )
            self.legacy_tokenizer = open_clip.get_tokenizer("ViT-H-14-quickgelu")
            self.legacy_preprocess = preprocess
            self.legacy_model = model.eval()
            print("[MODEL] Fallback OpenCLIP DFN5B ready.")
            return True
        except Exception as exc:
            print(f"[WARN] Fallback OpenCLIP unavailable: {exc}")
            return False

    def ensure_asr(self) -> bool:
        if self.asr_model is not None:
            return True
        try:
            from sentence_transformers import SentenceTransformer

            print(f"[MODEL] Loading ASR EmbeddingGemma ({GEMMA_EMBEDDING_MODEL_NAME}) on {device}...")
            self.asr_model = SentenceTransformer(GEMMA_EMBEDDING_MODEL_NAME, device=device)
            print("[MODEL] ASR EmbeddingGemma ready.")
            return True
        except Exception as exc:
            print(f"[WARN] EmbeddingGemma unavailable: {exc}")
            return False

    def warmup_for_store(self, store: HybridSearchStore) -> None:
        if store.pe_matrix is not None:
            self.ensure_pe()
        if store.sig_matrix is not None:
            self.ensure_siglip()
        if store.pe_matrix is None and store.sig_matrix is None and store.legacy_matrix is not None:
            self.ensure_legacy_clip()
        if store.asr_matrix is not None and os.environ.get("LAZY_LOAD_ASR", "0") != "1":
            self.ensure_asr()

    @torch.inference_mode()
    def encode_texts(
        self, texts: list[str], store: HybridSearchStore
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        q_pe, q_sig, q_leg = None, None, None
        if store.pe_matrix is not None and self.ensure_pe():
            toks = self.pe_tokenizer(texts).to(device)
            feats = self.pe_model.encode_text(toks)
            q_pe = F.normalize(feats.float(), dim=-1).cpu().numpy()

        if store.sig_matrix is not None and self.ensure_siglip():
            toks = self.sig_processor(text=texts, padding="max_length", truncation=True, return_tensors="pt").to(device)
            feats = self.sig_model.get_text_features(**toks)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "text_embeds", None) or feats.pooler_output
            q_sig = F.normalize(feats.float(), dim=-1).cpu().numpy()

        if q_pe is None and q_sig is None and store.legacy_matrix is not None and self.ensure_legacy_clip():
            toks = self.legacy_tokenizer(texts).to(device)
            feats = self.legacy_model.encode_text(toks)
            q_leg = F.normalize(feats.float(), dim=-1).cpu().numpy()

        return q_pe, q_sig, q_leg

    @torch.inference_mode()
    def encode_image(
        self, pil_img: Image.Image, store: HybridSearchStore
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        q_pe, q_sig, q_leg = None, None, None
        rgb = pil_img.convert("RGB")
        if store.pe_matrix is not None and self.ensure_pe():
            x = self.pe_preprocess(rgb).unsqueeze(0).to(device)
            feats = self.pe_model.encode_image(x)
            q_pe = F.normalize(feats.float(), dim=-1).cpu().numpy().reshape(-1)

        if store.sig_matrix is not None and self.ensure_siglip():
            inp = self.sig_processor(images=rgb, return_tensors="pt").to(device)
            feats = self.sig_model.get_image_features(**inp)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "image_embeds", None) or feats.pooler_output
            q_sig = F.normalize(feats.float(), dim=-1).cpu().numpy().reshape(-1)

        if q_pe is None and q_sig is None and store.legacy_matrix is not None and self.ensure_legacy_clip():
            x = self.legacy_preprocess(rgb).unsqueeze(0).to(device)
            feats = self.legacy_model.encode_image(x)
            q_leg = F.normalize(feats.float(), dim=-1).cpu().numpy().reshape(-1)

        return q_pe, q_sig, q_leg

    def encode_asr_query(self, text: str) -> Optional[np.ndarray]:
        if not self.ensure_asr() or self.asr_model is None:
            return None
        if hasattr(self.asr_model, "encode_query"):
            vec = self.asr_model.encode_query(text)
        else:
            vec = self.asr_model.encode(text)
        vec = np.asarray(vec, dtype=np.float32).reshape(-1)
        return vec / max(float(np.linalg.norm(vec)), 1e-8)


ENCODERS = EncoderHub()
if os.environ.get("SKIP_MODEL_WARMUP", "0") != "1":
    ENCODERS.warmup_for_store(STORE)

QUERY_VECTOR_CACHE_MAXSIZE = max(1, int(os.environ.get("QUERY_VECTOR_CACHE_MAXSIZE", "4096")))
QUERY_VECTOR_CACHE: OrderedDict[Any, Any] = OrderedDict()


def get_cached_vec(key: Any) -> Any:
    val = QUERY_VECTOR_CACHE.get(key)
    if val is not None:
        QUERY_VECTOR_CACHE.move_to_end(key)
    return val


def set_cached_vec(key: Any, val: Any) -> None:
    QUERY_VECTOR_CACHE[key] = val
    QUERY_VECTOR_CACHE.move_to_end(key)
    while len(QUERY_VECTOR_CACHE) > QUERY_VECTOR_CACHE_MAXSIZE:
        QUERY_VECTOR_CACHE.popitem(last=False)


def encode_single_query_cached(prompt: str) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    key = ("text_v2", prompt.strip(), STORE.pe_matrix is not None, STORE.sig_matrix is not None)
    cached = get_cached_vec(key)
    if cached is not None:
        return cached
    q_pe, q_sig, q_leg = ENCODERS.encode_texts([prompt.strip()], STORE)
    res = (
        q_pe[0] if q_pe is not None else None,
        q_sig[0] if q_sig is not None else None,
        q_leg[0] if q_leg is not None else None,
    )
    set_cached_vec(key, res)
    return res


# ==========================================
# FASTAPI APP & CORS
# ==========================================
app = FastAPI(
    title="N0N-L1NERS — PE-Core + SigLIP2 Fusion & Hybrid DB Search API",
)

DEFAULT_CORS_ORIGINS = (
    "http://127.0.0.1:8000,http://localhost:8000,"
    "http://127.0.0.1:5500,http://localhost:5500,"
    "http://127.0.0.1:5173,http://localhost:5173,null"
)
CORS_ORIGINS = [o.strip() for o in os.environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS).split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# FRONTEND & SYSTEM STATUS ENDPOINTS
# ==========================================
@app.get("/", response_class=HTMLResponse)
@app.get("/index.html", response_class=HTMLResponse)
@app.get("/indexnew.html", response_class=HTMLResponse)
def serve_frontend_html():
    html_path = FRONTEND_DIR / "indexnew.html"
    if not html_path.is_file():
        raise HTTPException(status_code=404, detail="frontend/indexnew.html not found")
    return FileResponse(html_path, media_type="text/html")


@app.get("/style.css")
def serve_frontend_css():
    css_path = FRONTEND_DIR / "style.css"
    if not css_path.is_file():
        raise HTTPException(status_code=404, detail="frontend/style.css not found")
    return FileResponse(css_path, media_type="text/css")


@app.get("/api/status")
def api_status():
    summary = STORE.status_summary()
    active_models = []
    if summary["pe_core_loaded"]:
        active_models.append("PE-Core-B16")
    if summary["siglip2_loaded"]:
        active_models.append("SigLIP2-B16")
    if not active_models and summary["legacy_clip_loaded"]:
        active_models.append("DFN5B-CLIP")
    return {
        "status": "ok",
        "models": active_models,
        "default_fusion": DEFAULT_FUSION_CONFIG,
        "gemini_enabled": gemini_client is not None,
        **summary,
    }


@app.post("/api/admin/reload-index")
def reload_index(x_admin_token: Optional[str] = Header(default=None)):
    if ADMIN_TOKEN and (not x_admin_token or not hmac.compare_digest(x_admin_token, ADMIN_TOKEN)):
        raise HTTPException(status_code=403, detail="Invalid admin token.")
    STORE._connect_external_backends()
    summary = STORE.load()
    if os.environ.get("SKIP_MODEL_WARMUP", "0") != "1":
        ENCODERS.warmup_for_store(STORE)
    QUERY_VECTOR_CACHE.clear()
    return {"status": "success", **summary}


# ==========================================
# GEMINI VI -> EN TRANSLATION
# ==========================================
@functools.lru_cache(maxsize=2048)
def gemini_translate_and_compress(vietnamese_text: str, max_tokens: int) -> str:
    if gemini_client is None:
        raise RuntimeError("GEMINI_API_KEY chưa cấu hình.")
    prompt = (
        "Translate the following Vietnamese text into English, preserving its "
        "full visual meaning as closely as possible. The result will be tokenized by "
        f"PE-Core and SigLIP2 text encoders (~64-77 tokens max), so keep it under "
        f"{max_tokens} tokens while retaining every visual object, color, action, and text clue. "
        "Return ONLY the final English text — no quotes or commentary.\n\n"
        f"Vietnamese text: {vietnamese_text}"
    )
    response = gemini_client.models.generate_content(
        model=GEMINI_MODEL_NAME,
        contents=prompt,
        config=genai_types.GenerateContentConfig(temperature=GEMINI_TRANSLATE_TEMPERATURE)
        if genai_types is not None
        else None,
    )
    translated = (getattr(response, "text", "") or "").strip().strip('"')
    if not translated:
        raise RuntimeError("Empty Gemini translation response.")
    return translated


class TranslateRequest(BaseModel):
    text: str


@app.post("/api/translate")
def translate_query_vi_to_en(payload: TranslateRequest):
    text = (payload.text or "").strip()
    if not text:
        return {"original": "", "translated": "", "token_count": 0}
    try:
        translated = gemini_translate_and_compress(text, MAX_QUERY_TOKENS)
    except Exception as exc:
        print(f"[WARN] Gemini translate fallback to original text: {exc}")
        translated = text
    words = translated.split()
    if len(words) > MAX_QUERY_TOKENS:
        translated = " ".join(words[:MAX_QUERY_TOKENS])
    return {"original": text, "translated": translated, "token_count": len(translated.split())}


@app.get("/api/admin/translate-cache-stats")
def translate_cache_stats():
    info = gemini_translate_and_compress.cache_info()
    return {"hits": info.hits, "misses": info.misses, "current_size": info.currsize, "max_size": info.maxsize}


# ==========================================
# 1. SEMANTIC / KIS SEARCH (PE-Core + SigLIP2 Fusion)
# ==========================================
def _rank_fused_scores(
    fused: np.ndarray,
    subset_idxs: Optional[np.ndarray],
    top_k: int,
    *,
    dedup_thresh: float = 0.0,
    max_per_video: int = 0,
) -> list[dict[str, Any]]:
    if fused.size == 0:
        return []

    use_dedup = 0.5 <= dedup_thresh < 0.9999
    use_vid_cap = max_per_video > 0
    if not use_dedup and not use_vid_cap:
        k = min(max(1, top_k), fused.shape[0])
        part = np.argpartition(-fused, k - 1)[:k]
        ordered = part[np.argsort(-fused[part])]
        return [
            {
                "image_path": STORE.all_image_paths[int(subset_idxs[li]) if subset_idxs is not None else int(li)],
                "score": round(float(fused[li]), 4),
                "video_name": STORE.get_video_name(int(subset_idxs[li]) if subset_idxs is not None else int(li)),
                "frame_id": int(STORE.frame_ids_arr[int(subset_idxs[li]) if subset_idxs is not None else int(li)]),
                "pts_time": float(STORE.pts_times_arr[int(subset_idxs[li]) if subset_idxs is not None else int(li)]),
            }
            for li in ordered
        ]

    # Visual NMS + per-video cap over an expanded shortlist (handles 78-episode x 7-frame = 546+ TVC duplicates!)
    pool_k = min(max(top_k * 40, 2048), fused.shape[0])
    part = np.argpartition(-fused, pool_k - 1)[:pool_k]
    ordered_local = part[np.argsort(-fused[part])]
    global_pool = (
        subset_idxs[ordered_local].astype(np.int32, copy=False)
        if subset_idxs is not None
        else ordered_local.astype(np.int32, copy=False)
    )

    mat = (
        STORE.pe_matrix
        if STORE.pe_matrix is not None
        else (STORE.sig_matrix if STORE.sig_matrix is not None else STORE.legacy_matrix)
    )

    acc_results: list[dict[str, Any]] = []
    acc_vecs: list[np.ndarray] = []
    dup_counts: list[int] = []
    dup_videos: list[list[str]] = []
    vid_seen: dict[str, int] = {}
    chunk_sz = 256
    min_dup_scan = min(pool_k, max(top_k * 8, 400))

    for chunk_start in range(0, pool_k, chunk_sz):
        if len(acc_results) >= top_k and chunk_start >= min_dup_scan:
            break
        chunk_end = min(chunk_start + chunk_sz, pool_k)
        chunk_vecs: Optional[np.ndarray] = None
        if use_dedup and mat is not None:
            chunk_vecs = np.asarray(mat[global_pool[chunk_start:chunk_end]], dtype=np.float32)
            norms = np.maximum(np.linalg.norm(chunk_vecs, axis=1, keepdims=True), 1e-8)
            chunk_vecs = chunk_vecs / norms

        for rel_i, pos_i in enumerate(range(chunk_start, chunk_end)):
            local_i = int(ordered_local[pos_i])
            global_i = int(global_pool[pos_i])
            v_name = STORE.get_video_name(global_i)

            if chunk_vecs is not None and acc_vecs:
                cur_v = chunk_vecs[rel_i]
                sims = np.asarray(acc_vecs, dtype=np.float32) @ cur_v
                best_j = int(np.argmax(sims))
                if float(sims[best_j]) >= dedup_thresh:
                    dup_counts[best_j] += 1
                    if (
                        v_name != acc_results[best_j]["video_name"]
                        and v_name not in dup_videos[best_j]
                        and len(dup_videos[best_j]) < 6
                    ):
                        dup_videos[best_j].append(v_name)
                    continue

            if use_vid_cap and vid_seen.get(v_name, 0) >= max_per_video:
                continue

            if len(acc_results) >= top_k:
                if pos_i >= min_dup_scan:
                    break
                continue

            vid_seen[v_name] = vid_seen.get(v_name, 0) + 1
            acc_results.append(
                {
                    "image_path": STORE.all_image_paths[global_i],
                    "score": round(float(fused[local_i]), 4),
                    "video_name": v_name,
                    "frame_id": int(STORE.frame_ids_arr[global_i]),
                    "pts_time": float(STORE.pts_times_arr[global_i]),
                }
            )
            if chunk_vecs is not None:
                acc_vecs.append(chunk_vecs[rel_i])
            dup_counts.append(1)
            dup_videos.append([])

    for i, item in enumerate(acc_results):
        if dup_counts[i] > 1:
            item["dup_count"] = dup_counts[i]
            item["dup_videos"] = dup_videos[i]
    return acc_results


@app.get("/api/search")
def search_semantic(
    prompt: str = Query(..., description="Query Text"),
    top_k: int = 50,
    video_filter: str = Query("", description="Video prefix filter e.g. L21,L22"),
    fusion_method: str = Query(DEFAULT_FUSION_CONFIG["fusion_method"]),
    w_pe: float = Query(DEFAULT_FUSION_CONFIG["w_pe"]),
    beta: float = Query(DEFAULT_FUSION_CONFIG["beta"]),
    kappa: float = Query(DEFAULT_FUSION_CONFIG["kappa"]),
    dedup: float = Query(0.0, description="Cosine visual NMS threshold (e.g. 0.965 collapses repeated TVCs)"),
    max_per_video: int = Query(0, description="Optional max frames per video (0 = unlimited)"),
):
    if not prompt.strip() or STORE.num_keyframes == 0:
        return {"results": []}
    try:
        t0 = time.time()
        q_pe, q_sig, q_leg = encode_single_query_cached(prompt)
        subset_idxs = STORE.parse_video_filter(video_filter)
        if subset_idxs is not None and subset_idxs.size == 0:
            return {"results": []}

        fused, eff_idxs = STORE.search_fused_fast(
            q_pe, q_sig, q_leg, subset_idxs=subset_idxs, w_pe=w_pe, method=fusion_method, beta=beta, kappa=kappa
        )
        output = _rank_fused_scores(
            fused, eff_idxs, top_k, dedup_thresh=dedup, max_per_video=max_per_video
        )
        print(
            f"[SEARCH] {time.time() - t0:.3f}s | method={fusion_method} w_pe={w_pe:.2f} "
            f"| filter={video_filter or 'none'} | hits={len(output)}"
        )
        return {"results": output}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


# ==========================================
# 2. TRAKE TEMPORAL SEQUENCE SEARCH (E4 DP 70/30 + Beam + MinMax/WholeQuery/Span)
# ==========================================
class TrakeRequest(BaseModel):
    trek1: str = ""
    trek2: str = ""
    trek3: str = ""
    trek4: str = ""
    context: str = ""
    context_weight: float = 0.30
    top_k: int = 20
    video_filter: str = ""
    event_min_score: float = 0.0
    fusion_method: str = DEFAULT_FUSION_CONFIG["fusion_method"]
    w_pe: float = DEFAULT_FUSION_CONFIG["w_pe"]
    beta: float = DEFAULT_FUSION_CONFIG["beta"]
    kappa: float = DEFAULT_FUSION_CONFIG["kappa"]
    lambda_span: float = DEFAULT_FUSION_CONFIG["lambda_span"]
    lambda_gap: float = DEFAULT_FUSION_CONFIG["lambda_gap"]
    gap_threshold: float = DEFAULT_FUSION_CONFIG["gap_threshold"]
    max_span: float = DEFAULT_FUSION_CONFIG["max_span"]
    agg: str = DEFAULT_FUSION_CONFIG["agg"]                # "mean" | "min"
    search_mode: str = DEFAULT_FUSION_CONFIG["trake_search"]  # "dp" | "beam"
    top_n_videos: int = DEFAULT_FUSION_CONFIG["top_n_videos"]
    beam_size: int = DEFAULT_FUSION_CONFIG["beam_size"]


@app.post("/api/search/trake")
def search_trake(req: TrakeRequest):
    try:
        t0 = time.time()
        active_events = [q.strip() for q in (req.trek1, req.trek2, req.trek3, req.trek4) if q and q.strip()]
        if not active_events or STORE.num_keyframes == 0:
            return {"results": [], "sequences": []}

        num_events = len(active_events)
        q_pe, q_sig, q_leg = ENCODERS.encode_texts(active_events, STORE)

        # WholeQuery / Context vector blending in each model's own vector space (avoids token overflow!)
        ctx_text = (req.context or "").strip()
        if ctx_text and req.context_weight > 0:
            c_pe, c_sig, c_leg = encode_single_query_cached(ctx_text)
            cw = float(max(0.0, min(1.0, req.context_weight)))
            if q_pe is not None and c_pe is not None:
                q_pe = (1.0 - cw) * q_pe + cw * c_pe.reshape(1, -1)
                q_pe /= np.maximum(np.linalg.norm(q_pe, axis=1, keepdims=True), 1e-8)
            if q_sig is not None and c_sig is not None:
                q_sig = (1.0 - cw) * q_sig + cw * c_sig.reshape(1, -1)
                q_sig /= np.maximum(np.linalg.norm(q_sig, axis=1, keepdims=True), 1e-8)
            if q_leg is not None and c_leg is not None:
                q_leg = (1.0 - cw) * q_leg + cw * c_leg.reshape(1, -1)
                q_leg /= np.maximum(np.linalg.norm(q_leg, axis=1, keepdims=True), 1e-8)

        if req.video_filter.strip():
            prefixes = [px.strip().upper() for px in req.video_filter.split(",") if px.strip()]
            cand_videos = [v for v in STORE.video_to_indices if any(v.upper().startswith(px) for px in prefixes)]
        else:
            cand_videos = list(STORE.video_to_indices.keys())

        if not cand_videos:
            return {"results": [], "sequences": []}

        # Stage 1: Fast FAISS batch video shortlisting when searching across full corpus (~15ms vs ~5s!)
        if (
            not req.video_filter.strip()
            and STORE.num_keyframes > 8192
            and (STORE.pe_faiss is not None or STORE.sig_faiss is not None or STORE.legacy_faiss is not None)
        ):
            L_vid = min(4096, STORE.num_keyframes)
            hit_idxs_list: list[np.ndarray] = []
            single_faiss_pairs: Optional[tuple[np.ndarray, np.ndarray]] = None
            m_norm = (req.fusion_method or "minmax").lower()
            use_pe = m_norm != "sig_only" and STORE.pe_faiss is not None and q_pe is not None
            use_sig = m_norm != "pe_only" and STORE.sig_faiss is not None and q_sig is not None

            if use_pe:
                sc_pe, ids_pe = STORE.pe_faiss.search(np.ascontiguousarray(q_pe, dtype=np.float32), L_vid)
                hit_idxs_list.append(ids_pe[ids_pe >= 0].astype(np.int32))
                if not use_sig:
                    single_faiss_pairs = (sc_pe, ids_pe)
            if use_sig:
                sc_sig, ids_sig = STORE.sig_faiss.search(np.ascontiguousarray(q_sig, dtype=np.float32), L_vid)
                hit_idxs_list.append(ids_sig[ids_sig >= 0].astype(np.int32))
                if not use_pe:
                    single_faiss_pairs = (sc_sig, ids_sig)
            if not hit_idxs_list and STORE.legacy_faiss is not None and q_leg is not None:
                sc_leg, ids_leg = STORE.legacy_faiss.search(np.ascontiguousarray(q_leg, dtype=np.float32), L_vid)
                hit_idxs_list.append(ids_leg[ids_leg >= 0].astype(np.int32))
                single_faiss_pairs = (sc_leg, ids_leg)

            if single_faiss_pairs is not None:
                # Single-index fast path: rank candidate videos directly from FAISS top-L scores in RAM
                sc_mat, id_mat = single_faiss_pairs
                n_vids_total = len(STORE.video_name_unique)
                vid_ev_max = np.full((num_events, n_vids_total), -1e9, dtype=np.float32)
                for e_i in range(num_events):
                    valid_m = id_mat[e_i] >= 0
                    v_idx_e = STORE.video_name_idx_arr[id_mat[e_i, valid_m]]
                    sc_e = fuse_scores(
                        sc_mat[e_i, valid_m], None, w_pe=req.w_pe, method=req.fusion_method, beta=req.beta, kappa=req.kappa
                    )
                    np.maximum.at(vid_ev_max[e_i], v_idx_e, sc_e)
                touched_vids = np.where(np.any(vid_ev_max > -1e8, axis=0))[0]
                for e_i in range(num_events):
                    floor_e = float(np.min(vid_ev_max[e_i, vid_ev_max[e_i] > -1e8])) if np.any(vid_ev_max[e_i] > -1e8) else 0.0
                    vid_ev_max[e_i, vid_ev_max[e_i] <= -1e8] = floor_e
                use_min_q = req.agg.lower() == "min"
                v_agg = np.min(vid_ev_max[:, touched_vids], axis=0) if use_min_q else np.mean(vid_ev_max[:, touched_vids], axis=0)
                pre_cap = max(int(req.top_n_videos) * 2, 40)
                top_ord = np.argsort(-v_agg)[:pre_cap]
                cand_videos = [STORE.video_name_unique[int(touched_vids[i])] for i in top_ord]
            elif hit_idxs_list:
                union_hits = np.unique(np.concatenate(hit_idxs_list))
                v_ids = np.unique(STORE.video_name_idx_arr[union_hits])
                sp_b, ss_b = STORE.compute_model_similarities_batch(q_pe, q_sig, q_leg, subset_idxs=union_hits)
                ev_hit_scores = np.zeros((num_events, union_hits.size), dtype=np.float32)
                for e_i in range(num_events):
                    ev_hit_scores[e_i] = fuse_scores(
                        sp_b[e_i] if sp_b is not None else None,
                        ss_b[e_i] if ss_b is not None else None,
                        w_pe=req.w_pe,
                        method=req.fusion_method,
                        beta=req.beta,
                        kappa=req.kappa,
                    )
                hit_v_arr = STORE.video_name_idx_arr[union_hits]
                use_min_q = req.agg.lower() == "min"
                prelim_v: list[tuple[float, str]] = []
                for vid_int in v_ids:
                    mask_v = hit_v_arr == vid_int
                    ev_m = [float(np.max(ev_hit_scores[e_i, mask_v])) for e_i in range(num_events)]
                    prelim_v.append((min(ev_m) if use_min_q else float(np.mean(ev_m)), STORE.video_name_unique[int(vid_int)]))
                pre_cap = max(int(req.top_n_videos) * 2, 40)
                cand_videos = [vn for _, vn in sorted(prelim_v, key=lambda x: (-x[0], x[1]))[:pre_cap]]

        concat_offset: dict[str, int] = {}
        flat_list: list[np.ndarray] = []
        offset = 0
        for v_name in cand_videos:
            idxs = STORE.video_to_indices[v_name]
            concat_offset[v_name] = offset
            offset += int(idxs.size)
            flat_list.append(idxs)
        flat_idxs = np.concatenate(flat_list) if len(flat_list) < len(STORE.video_to_indices) else None

        # Compute fused event similarity matrix [num_events, N_sub] in a single batch read
        n_sub = int(flat_idxs.size) if flat_idxs is not None else STORE.num_keyframes
        s_pe_batch, s_sig_batch = STORE.compute_model_similarities_batch(q_pe, q_sig, q_leg, subset_idxs=flat_idxs)
        fused_events = np.zeros((num_events, n_sub), dtype=np.float32)
        for e_i in range(num_events):
            fused_events[e_i] = fuse_scores(
                s_pe_batch[e_i] if s_pe_batch is not None else None,
                s_sig_batch[e_i] if s_sig_batch is not None else None,
                w_pe=req.w_pe,
                method=req.fusion_method,
                beta=req.beta,
                kappa=req.kappa,
            )

        # Rank videos by event evidence (mean or min of per-event max in video)
        use_min_agg = req.agg.lower() == "min"
        video_quality: list[tuple[float, str]] = []
        for v_name in cand_videos:
            idxs = STORE.video_to_indices[v_name]
            if flat_idxs is not None:
                off = concat_offset[v_name]
                ev_max = [float(np.max(fused_events[e_i, off : off + idxs.size])) for e_i in range(num_events)]
            else:
                ev_max = [float(np.max(fused_events[e_i, idxs])) for e_i in range(num_events)]
            v_score = min(ev_max) if use_min_agg else float(np.mean(ev_max))
            video_quality.append((v_score, v_name))

        shortlist_n = max(5, min(int(req.top_n_videos), len(video_quality)))
        top_videos = [v for _, v in sorted(video_quality, key=lambda x: (-x[0], x[1]))[:shortlist_n]]

        beam_cap = max(16, int(req.beam_size))
        video_candidates: dict[str, dict[int, list[tuple[float, float, int, str]]]] = {}
        for v_name in top_videos:
            idxs = STORE.video_to_indices[v_name]
            v_fids = STORE.frame_ids_arr[idxs]
            v_pts = STORE.pts_times_arr[idxs]
            video_candidates[v_name] = {}
            for e_i in range(num_events):
                if flat_idxs is not None:
                    off = concat_offset[v_name]
                    v_scores = fused_events[e_i, off : off + idxs.size]
                else:
                    v_scores = fused_events[e_i, idxs]
                k_c = min(beam_cap, int(v_scores.size))
                top_local = np.argpartition(-v_scores, k_c - 1)[:k_c]
                video_candidates[v_name][e_i] = [
                    (float(v_pts[i]), float(v_scores[i]), int(v_fids[i]), STORE.all_image_paths[int(idxs[i])])
                    for i in top_local
                ]

        top_seqs = solve_trake_sequences(
            video_candidates,
            num_events,
            top_k=max(1, min(int(req.top_k), 50)),
            max_span=float(req.max_span),
            lambda_span=float(req.lambda_span),
            lambda_gap=float(req.lambda_gap),
            gap_threshold=float(req.gap_threshold),
            agg=req.agg,
            search_mode=req.search_mode,
            beam_size=beam_cap,
            max_seq_per_video=DEFAULT_FUSION_CONFIG["max_seq_per_video"],
        )

        output = []
        for seq_rank, seq in enumerate(top_seqs):
            for item in seq["sequence"]:
                output.append(
                    {
                        "video_name": item["video_name"],
                        "frame_id": item["frame_id"],
                        "pts_time": item["pts_time"],
                        "image_path": item["image_path"],
                        "score": round(float(item["score"]), 4),
                        "sequence_rank": seq_rank,
                        "event_index": item["event_index"],
                        "sequence_score": round(float(seq["total_score"]), 4),
                    }
                )

        print(
            f"[TRAKE] {time.time() - t0:.3f}s | mode={req.search_mode}/{req.agg} "
            f"fusion={req.fusion_method}({req.w_pe:.2f}) lam={req.lambda_span} "
            f"| events={num_events} seqs={len(top_seqs)}"
        )
        return {"results": output, "sequences": top_seqs}
    except Exception as exc:
        return {"results": [], "sequences": [], "error": str(exc)}


# ==========================================
# 3. DUAL-SPACE ROCCHIO RELEVANCE FEEDBACK
# ==========================================
class RocchioRequest(BaseModel):
    prompt: str = ""
    query_vector: Optional[list[float]] = None
    positive_paths: list[str] = []
    negative_paths: list[str] = []
    alpha: float = 1.0
    beta: float = 0.75
    gamma: float = 0.15
    top_k: int = 50
    embedding_type: str = "semantic"
    video_filter: str = ""
    fusion_method: str = DEFAULT_FUSION_CONFIG["fusion_method"]
    w_pe: float = DEFAULT_FUSION_CONFIG["w_pe"]
    dedup: float = 0.0
    max_per_video: int = 0


def _rocchio_update(
    mat: Optional[np.ndarray],
    q_vec: Optional[np.ndarray],
    pos_idxs: list[int],
    neg_idxs: list[int],
    alpha: float,
    beta: float,
    gamma: float,
) -> Optional[np.ndarray]:
    if mat is None or mat.shape[0] == 0:
        return None
    dim = mat.shape[1]
    base = np.asarray(q_vec, dtype=np.float32).copy() if q_vec is not None else np.zeros(dim, dtype=np.float32)
    v_new = alpha * base
    if pos_idxs:
        pos_mean = np.asarray(mat[pos_idxs], dtype=np.float32).mean(axis=0)
        v_new = v_new + beta * pos_mean
    if neg_idxs:
        neg_mean = np.asarray(mat[neg_idxs], dtype=np.float32).mean(axis=0)
        v_new = v_new - gamma * neg_mean
    norm = float(np.linalg.norm(v_new))
    return (v_new / norm) if norm > 1e-8 else v_new


@app.post("/api/search/rocchio")
def search_rocchio(req: RocchioRequest):
    try:
        t0 = time.time()
        if req.embedding_type == "asr":
            if STORE.asr_matrix is None or STORE.asr_matrix.shape[0] == 0:
                return {"results": [], "error": "ASR matrix empty."}
            q_asr = ENCODERS.encode_asr_query(req.prompt) if req.prompt.strip() else None
            pos_i = [
                STORE.asr_image_path_to_idx[p.replace("\\", "/")]
                for p in req.positive_paths
                if p.replace("\\", "/") in STORE.asr_image_path_to_idx
            ]
            neg_i = [
                STORE.asr_image_path_to_idx[p.replace("\\", "/")]
                for p in req.negative_paths
                if p.replace("\\", "/") in STORE.asr_image_path_to_idx
            ]
            v_asr = _rocchio_update(STORE.asr_matrix, q_asr, pos_i, neg_i, req.alpha, req.beta, req.gamma)
            sim = STORE._dot_one(STORE.asr_matrix, STORE.asr_faiss, v_asr, None)
            if sim is None or sim.size == 0:
                return {"results": []}
            k = min(req.top_k, sim.size)
            top_i = np.argpartition(-sim, k - 1)[:k]
            top_i = top_i[np.argsort(-sim[top_i])]
            out = [
                {
                    "image_path": STORE.asr_image_paths[int(i)],
                    "score": round(float(sim[i]), 4),
                    "video_name": STORE.asr_video_names[int(i)],
                    "frame_id": int(STORE.asr_frame_ids[int(i)]),
                    "pts_time": float(STORE.asr_pts_times[int(i)]),
                    "text": STORE.asr_texts[int(i)],
                }
                for i in top_i
            ]
            return {
                "results": out,
                "stats": {
                    "positive_found": len(pos_i),
                    "negative_found": len(neg_i),
                    "total_ms": round((time.time() - t0) * 1000, 1),
                },
            }

        q_pe, q_sig, q_leg = encode_single_query_cached(req.prompt) if req.prompt.strip() else (None, None, None)
        pos_idxs = [
            STORE.image_path_to_idx[p.replace("\\", "/")]
            for p in req.positive_paths
            if p.replace("\\", "/") in STORE.image_path_to_idx
        ]
        neg_idxs = [
            STORE.image_path_to_idx[p.replace("\\", "/")]
            for p in req.negative_paths
            if p.replace("\\", "/") in STORE.image_path_to_idx
        ]

        v_pe = _rocchio_update(STORE.pe_matrix, q_pe, pos_idxs, neg_idxs, req.alpha, req.beta, req.gamma)
        v_sig = _rocchio_update(STORE.sig_matrix, q_sig, pos_idxs, neg_idxs, req.alpha, req.beta, req.gamma)
        v_leg = _rocchio_update(STORE.legacy_matrix, q_leg, pos_idxs, neg_idxs, req.alpha, req.beta, req.gamma)

        subset_idxs = STORE.parse_video_filter(req.video_filter)
        if subset_idxs is not None and subset_idxs.size == 0:
            return {"results": []}
        fused, eff_idxs = STORE.search_fused_fast(
            v_pe, v_sig, v_leg, subset_idxs=subset_idxs, w_pe=req.w_pe, method=req.fusion_method
        )
        out = _rank_fused_scores(
            fused, eff_idxs, req.top_k, dedup_thresh=req.dedup, max_per_video=req.max_per_video
        )

        return {
            "results": out,
            "stats": {
                "positive_found": len(pos_idxs),
                "negative_found": len(neg_idxs),
                "total_ms": round((time.time() - t0) * 1000, 1),
            },
        }
    except Exception as exc:
        return {"results": [], "error": str(exc)}


# ==========================================
# 4. ASR, SEMANTIC+ASR, AND SEMANTIC+OCR (BM25 + DENSE RRF)
# ==========================================
def _search_asr_combined(prompt: str, top_k: int, video_filter: str) -> list[dict[str, Any]]:
    """Combine dense EmbeddingGemma cosine + MongoDB/Elasticsearch/SQLite-FTS5 BM25 via RRF."""
    bm25_hits = STORE.search_fulltext("asr", prompt, top_k=max(top_k * 3, 150), video_filter=video_filter)
    dense_hits: list[dict[str, Any]] = []

    if STORE.asr_matrix is not None and STORE.asr_matrix.shape[0] > 0:
        q_asr = ENCODERS.encode_asr_query(prompt)
        if q_asr is not None:
            prefixes = [p.strip().upper() for p in video_filter.split(",") if p.strip()]
            if prefixes:
                valid = np.asarray(
                    [
                        i
                        for i, vn in enumerate(STORE.asr_video_names)
                        if vn and any(vn.upper().startswith(px) for px in prefixes)
                    ],
                    dtype=np.int32,
                )
            else:
                valid = None
            if valid is None and STORE.asr_faiss is not None:
                k_f = min(max(top_k * 3, 150), STORE.asr_faiss.ntotal)
                sims, ids = STORE.asr_faiss.search(np.asarray(q_asr, dtype=np.float32).reshape(1, -1), k_f)
                for sv, gi in zip(sims[0], ids[0]):
                    if gi < 0:
                        continue
                    gi_int = int(gi)
                    dense_hits.append(
                        {
                            "image_path": STORE.asr_image_paths[gi_int],
                            "video_name": STORE.asr_video_names[gi_int],
                            "frame_id": int(STORE.asr_frame_ids[gi_int]),
                            "pts_time": float(STORE.asr_pts_times[gi_int]),
                            "text": STORE.asr_texts[gi_int],
                            "score": round(float(sv), 4),
                        }
                    )
            else:
                sim = STORE._dot_one(STORE.asr_matrix, STORE.asr_faiss, q_asr, valid)
                if sim is not None and sim.size > 0:
                    k = min(max(top_k * 3, 150), sim.size)
                    part = np.argpartition(-sim, k - 1)[:k]
                    ordered = part[np.argsort(-sim[part])]
                    for loc_i in ordered:
                        gi = int(valid[loc_i]) if valid is not None else int(loc_i)
                        dense_hits.append(
                            {
                                "image_path": STORE.asr_image_paths[gi],
                                "video_name": STORE.asr_video_names[gi],
                                "frame_id": int(STORE.asr_frame_ids[gi]),
                                "pts_time": float(STORE.asr_pts_times[gi]),
                                "text": STORE.asr_texts[gi],
                                "score": round(float(sim[loc_i]), 4),
                            }
                        )

    if dense_hits and not bm25_hits:
        return dense_hits[:top_k]
    if bm25_hits and not dense_hits:
        return bm25_hits[:top_k]
    if not dense_hits and not bm25_hits:
        return []

    by_key: dict[str, dict[str, Any]] = {}
    rrf: dict[str, float] = {}
    for rank, h in enumerate(dense_hits, start=1):
        k = f"{h['image_path']}|{h['frame_id']}"
        by_key[k] = h
        rrf[k] = rrf.get(k, 0.0) + 1.0 / (60.0 + rank)
    for rank, h in enumerate(bm25_hits, start=1):
        k = f"{h['image_path']}|{h['frame_id']}"
        by_key.setdefault(k, h)
        rrf[k] = rrf.get(k, 0.0) + 1.0 / (60.0 + rank)

    ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{**by_key[k], "score": round(sc * 60.0, 4)} for k, sc in ranked]


@app.get("/api/search-asr")
def search_asr(
    prompt: str = Query(...),
    top_k: int = 50,
    video_filter: str = Query(""),
):
    if not prompt.strip():
        return {"results": []}
    try:
        return {"results": _search_asr_combined(prompt, top_k, video_filter)}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


@app.get("/api/search/semantic+asr")
def search_semantic_asr(
    prompt: str = Query(...),
    top_k: int = 50,
    video_filter: str = Query(""),
    fusion_method: str = Query(DEFAULT_FUSION_CONFIG["fusion_method"]),
    w_pe: float = Query(DEFAULT_FUSION_CONFIG["w_pe"]),
    dedup: float = Query(0.0),
    max_per_video: int = Query(0),
):
    if not prompt.strip():
        return {"results": []}
    try:
        sem_hits = search_semantic(
            prompt=prompt, top_k=200, video_filter=video_filter, fusion_method=fusion_method, w_pe=w_pe,
            dedup=dedup, max_per_video=max_per_video,
        ).get("results", [])
        asr_hits = _search_asr_combined(prompt, 200, video_filter)
        meta_map: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        for r, h in enumerate(sem_hits, start=1):
            p = h["image_path"]
            meta_map[p] = h
            scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + r)
        for r, h in enumerate(asr_hits, start=1):
            p = h["image_path"]
            if p:
                meta_map.setdefault(p, h)
                scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + r)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return {"results": [{**meta_map[p], "score": round(sc * 100.0, 4)} for p, sc in ranked]}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


@app.get("/api/search/semantic+ocr")
def search_semantic_ocr(
    prompt: str = Query(...),
    top_k: int = 50,
    video_filter: str = Query(""),
    fusion_method: str = Query(DEFAULT_FUSION_CONFIG["fusion_method"]),
    w_pe: float = Query(DEFAULT_FUSION_CONFIG["w_pe"]),
    dedup: float = Query(0.0),
    max_per_video: int = Query(0),
):
    if not prompt.strip():
        return {"results": []}
    try:
        sem_hits = search_semantic(
            prompt=prompt, top_k=200, video_filter=video_filter, fusion_method=fusion_method, w_pe=w_pe,
            dedup=dedup, max_per_video=max_per_video,
        ).get("results", [])
        ocr_hits = STORE.search_fulltext("ocr", prompt, top_k=200, video_filter=video_filter)
        meta_map: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        for r, h in enumerate(sem_hits, start=1):
            p = h["image_path"]
            meta_map[p] = h
            scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + r)
        for r, h in enumerate(ocr_hits, start=1):
            p = h["image_path"]
            if p:
                meta_map.setdefault(p, h)
                scores[p] = scores.get(p, 0.0) + 1.0 / (60.0 + r)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return {"results": [{**meta_map[p], "score": round(sc * 100.0, 4)} for p, sc in ranked]}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


# ==========================================
# 5. IMAGE LOOKUP, FIND SIMILAR, SEQUENTIAL TIMELINE, RANDOM
# ==========================================
@app.post("/api/lookup/image")
async def lookup_image(
    file: UploadFile = File(...),
    top_k: int = 50,
    fusion_method: str = DEFAULT_FUSION_CONFIG["fusion_method"],
    w_pe: float = DEFAULT_FUSION_CONFIG["w_pe"],
    dedup: float = Query(0.0),
    max_per_video: int = Query(0),
):
    try:
        image_bytes = await file.read()
        sha = hashlib.sha256(image_bytes).hexdigest()
        if sha in STORE.hash_index:
            meta = STORE.hash_index[sha]
            return {"match_type": "exact", "results": [{**meta, "score": 1.0}]}

        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        q_pe, q_sig, q_leg = ENCODERS.encode_image(pil_img, STORE)
        fused, eff_idxs = STORE.search_fused_fast(q_pe, q_sig, q_leg, subset_idxs=None, w_pe=w_pe, method=fusion_method)
        return {
            "match_type": "approximate",
            "results": _rank_fused_scores(fused, eff_idxs, top_k, dedup_thresh=dedup, max_per_video=max_per_video),
        }
    except Exception as exc:
        return {"results": [], "error": str(exc)}


@app.get("/api/search/similar")
def search_similar(
    image_path: str = Query(...),
    top_k: int = 50,
    video_filter: str = Query(""),
    fusion_method: str = Query(DEFAULT_FUSION_CONFIG["fusion_method"]),
    w_pe: float = Query(DEFAULT_FUSION_CONFIG["w_pe"]),
    dedup: float = Query(0.0),
    max_per_video: int = Query(0),
):
    try:
        norm_path = image_path.replace("\\", "/")
        src_idx = STORE.image_path_to_idx.get(norm_path)
        if src_idx is None:
            return {"results": [], "error": f"Keyframe '{image_path}' not found in index."}

        q_pe = np.asarray(STORE.pe_matrix[src_idx], dtype=np.float32) if STORE.pe_matrix is not None else None
        q_sig = np.asarray(STORE.sig_matrix[src_idx], dtype=np.float32) if STORE.sig_matrix is not None else None
        q_leg = (
            np.asarray(STORE.legacy_matrix[src_idx], dtype=np.float32)
            if (q_pe is None and q_sig is None and STORE.legacy_matrix is not None)
            else None
        )

        subset_idxs = STORE.parse_video_filter(video_filter)
        if subset_idxs is not None and subset_idxs.size == 0:
            return {"results": []}
        fused, eff_idxs = STORE.search_fused_fast(
            q_pe, q_sig, q_leg, subset_idxs=subset_idxs, w_pe=w_pe, method=fusion_method
        )
        candidates = _rank_fused_scores(
            fused, eff_idxs, top_k + 1, dedup_thresh=dedup, max_per_video=max_per_video
        )
        filtered = [c for c in candidates if c["image_path"] != norm_path][:top_k]
        return {"results": filtered}
    except Exception as exc:
        return {"results": [], "error": str(exc)}


@app.get("/api/search/sequential-frames")
def search_sequential_frames(
    video_name: str = Query(...),
    center_frame_id: str = Query(...),
):
    try:
        clean = center_frame_id.replace("#", "").replace("img_", "").split(".")[0].strip()
        center_num = int(clean)
        idxs = STORE.video_to_indices.get(video_name)
        if idxs is None or idxs.size == 0:
            return JSONResponse(status_code=404, content={"status": "error", "message": f"Video {video_name} not found"})

        low, high = center_num - 10, center_num + 10
        v_scenes = STORE.scenes_arr[idxs]
        mask = (v_scenes >= low) & (v_scenes <= high)
        hit_idxs = idxs[mask]
        if hit_idxs.size == 0:
            # Fallback if caller passed video frame_id rather than scene number n
            v_fids = STORE.frame_ids_arr[idxs]
            nearest_pos = int(np.argmin(np.abs(v_fids - center_num)))
            c_scene = int(v_scenes[nearest_pos])
            mask = (v_scenes >= c_scene - 10) & (v_scenes <= c_scene + 10)
            hit_idxs = idxs[mask]
            center_num = c_scene

        order = np.argsort(STORE.scenes_arr[hit_idxs])
        hit_idxs = hit_idxs[order]
        results = [
            {
                "video_name": video_name,
                "frame_id": int(STORE.frame_ids_arr[int(i)]),
                "image_path": STORE.all_image_paths[int(i)],
                "pts_time": float(STORE.pts_times_arr[int(i)]),
                "score": 100.0 if int(STORE.scenes_arr[int(i)]) == center_num else 90.0,
            }
            for i in hit_idxs
        ]
        return {"status": "success", "results": results}
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@app.get("/api/random")
def get_random_keyframes(limit: int = 24):
    n = STORE.num_keyframes
    if n == 0:
        return {"results": []}
    picks = py_random.sample(range(n), min(max(1, limit), n))
    return {
        "results": [
            {
                "image_path": STORE.all_image_paths[i],
                "score": "RAND",
                "video_name": STORE.get_video_name(i),
                "frame_id": int(STORE.frame_ids_arr[i]),
                "pts_time": float(STORE.pts_times_arr[i]),
            }
            for i in picks
        ]
    }


# ==========================================
# 6. MEDIA SERVING (WITH FAST THUMBNAIL CACHE)
# ==========================================
@app.get("/api/image")
def get_local_image(path: str, w: Optional[int] = Query(default=None)):
    win_path = resolve_image_abs_path(path)
    if not os.path.exists(win_path):
        raise HTTPException(status_code=404, detail=f"Image not found: {win_path}")

    if w is not None and 64 <= w <= 800:
        cache_key = hashlib.md5(f"{win_path}|w={w}".encode("utf-8")).hexdigest()
        thumb_path = THUMB_CACHE_DIR / f"{cache_key}.jpg"
        if not thumb_path.is_file():
            try:
                with Image.open(win_path) as im:
                    rgb = im.convert("RGB")
                    if rgb.width > w:
                        h = max(1, int(round(rgb.height * (w / float(rgb.width)))))
                        rgb = rgb.resize((w, h), Image.Resampling.BILINEAR)
                    rgb.save(thumb_path, format="JPEG", quality=82)
            except Exception:
                return FileResponse(win_path)
        return FileResponse(thumb_path, media_type="image/jpeg")

    return FileResponse(win_path)


@app.get("/api/video")
def get_local_video(video_name: str):
    video_path = resolve_video_abs_path(video_name)
    if os.path.exists(video_path):
        ext = os.path.splitext(video_path)[1].lower()
        return FileResponse(video_path, media_type=VIDEO_MIME_TYPES.get(ext, "video/mp4"))
    raise HTTPException(status_code=404, detail=f"Video not found: {video_path}")


# ==========================================
# 7. CSV SUBMISSION & DRES v2 PROXY
# ==========================================
MAX_ROWS_PER_CSV = 100
MAX_QA_ANSWER_LENGTH = 100
_VIDEO_EXT_RE = re.compile(r"\.(mp4|avi|mkv|mov|webm|mpg|mpeg)$", re.IGNORECASE)


def _clean_frame_id_for_csv(frame_id: str) -> str:
    raw = frame_id.replace("#", "").strip()
    if not raw:
        raise ValueError("Frame ID đang rỗng.")
    return str(int(raw))


@app.post("/api/submit-csv")
def submit_to_csv(
    mode: str = Query("semantic"),
    video_name: str = Query(...),
    frame_id: str = Query(...),
    filename: str = Query(...),
    vqa_answer: str = Query(""),
):
    try:
        os.makedirs(SUBMISSION_DIR, exist_ok=True)
        if not filename.endswith(".csv"):
            filename += ".csv"
        file_path = os.path.join(SUBMISSION_DIR, filename)
        existing_rows = 0
        if os.path.exists(file_path):
            with open(file_path, "r", encoding="utf-8", newline="") as f:
                existing_rows = sum(1 for _ in csv.reader(f))
        if existing_rows >= MAX_ROWS_PER_CSV:
            return {"status": "error", "message": f"File '{filename}' đã đạt tối đa {MAX_ROWS_PER_CSV} dòng."}

        clean_video = _VIDEO_EXT_RE.sub("", video_name.strip())
        if mode == "trake":
            frames = sorted([_clean_frame_id_for_csv(x) for x in frame_id.split(",") if x.strip()], key=int)
            if len(frames) < 2:
                return {"status": "error", "message": "TraKE cần ít nhất 2 Frame ID."}
            row_data = [clean_video] + frames
        elif mode == "vqa":
            ans = vqa_answer.strip()
            if len(ans) > MAX_QA_ANSWER_LENGTH:
                return {"status": "error", "message": f"Answer vượt {MAX_QA_ANSWER_LENGTH} ký tự."}
            row_data = [clean_video, _clean_frame_id_for_csv(frame_id), ans]
        else:
            row_data = [clean_video, _clean_frame_id_for_csv(frame_id)]

        with open(file_path, mode="a", encoding="utf-8", newline="") as f:
            csv.writer(f, quoting=csv.QUOTE_MINIMAL).writerow(row_data)
        return {"status": "success", "message": f"Đã lưu vào {file_path} ({existing_rows + 1}/{MAX_ROWS_PER_CSV} dòng)"}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}


class DresLoginRequest(BaseModel):
    base_url: str
    username: str
    password: str


class DresSubmitRequest(BaseModel):
    base_url: str
    session: str
    evaluation_id: str
    answer_sets: list


@app.post("/api/dres/login")
def dres_login(payload: DresLoginRequest):
    try:
        resp = requests.post(
            f"{payload.base_url.rstrip('/')}/login",
            json={"username": payload.username, "password": payload.password},
            timeout=15,
        )
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"description": resp.text}
        return JSONResponse(content=data, status_code=resp.status_code)
    except Exception as exc:
        return JSONResponse(content={"description": f"Không kết nối được tới DRES: {exc}"}, status_code=502)


@app.get("/api/dres/evaluations")
def dres_evaluations(base_url: str = Query(...), session: str = Query(...)):
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/client/evaluation/list", params={"session": session}, timeout=15)
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"description": resp.text}
        return JSONResponse(content=data, status_code=resp.status_code)
    except Exception as exc:
        return JSONResponse(content={"description": f"Không kết nối được tới DRES: {exc}"}, status_code=502)


@app.post("/api/dres/submit")
def dres_submit(payload: DresSubmitRequest):
    try:
        resp = requests.post(
            f"{payload.base_url.rstrip('/')}/submit/{payload.evaluation_id}",
            params={"session": payload.session},
            json={"answerSets": payload.answer_sets},
            timeout=15,
        )
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"description": resp.text}
        return JSONResponse(content=data, status_code=resp.status_code)
    except Exception as exc:
        return JSONResponse(content={"description": f"Không kết nối được tới DRES: {exc}"}, status_code=502)


@app.get("/api/dres/state")
def dres_evaluation_state(base_url: str = Query(...), session: str = Query(...)):
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/evaluation/state/list", params={"session": session}, timeout=15)
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"description": resp.text}
        return JSONResponse(content=data, status_code=resp.status_code)
    except Exception as exc:
        return JSONResponse(content={"description": f"Không kết nối được tới DRES: {exc}"}, status_code=502)


@app.get("/api/dres/current-task")
def dres_current_task(base_url: str = Query(...), session: str = Query(...), evaluation_id: str = Query(...)):
    try:
        resp = requests.get(
            f"{base_url.rstrip('/')}/client/evaluation/currentTask/{evaluation_id}",
            params={"session": session},
            timeout=15,
        )
        data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {"description": resp.text}
        return JSONResponse(content=data, status_code=resp.status_code)
    except Exception as exc:
        return JSONResponse(content={"description": f"Không kết nối được tới DRES: {exc}"}, status_code=502)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=_cli_args.port)
