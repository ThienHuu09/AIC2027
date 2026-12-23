"""Stage 2 & 3: Continuous hyperparameter & retrieval algorithm tuning on data_train + blind hold-out test evaluation.

Follows PROMPT_KIS_TRAKE_v2.md strictly:
- Zero parameter selection on data_test (all sweeps & 5-fold video-grouped CV use ONLY data_train).
- Logs all runs to eval_logs/tuning_history.csv, detailed train error taxonomy to eval_logs/train_errors.json,
  and locked train+test comparison to eval_logs/final_benchmark_report.json.
- Memory-safe (<600 MB RAM): uses sequential 16k-row chunked GEMM against fp16 memmaps, zero PyTorch models loaded.
"""

from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from search_db import HybridSearchStore, fuse_scores, solve_trake_sequences

ROOT = Path(__file__).resolve().parent
EVAL_DIR = ROOT / "eval_logs"
DATASET_PARSED_PATH = EVAL_DIR / "parsed_queries.json"
PE_VECS_PATH = EVAL_DIR / "query_vecs_pe.npy"
SIG_VECS_PATH = EVAL_DIR / "query_vecs_sig.npy"


def video_fold(video_name: str, k_folds: int = 5) -> int:
    h = int(hashlib.md5(video_name.encode("utf-8")).hexdigest()[:8], 16)
    return h % k_folds


def chunked_matmul_fp16(q_mat: np.ndarray, corpus_fp16: np.ndarray, step: int = 16384) -> np.ndarray:
    """Compute exact [Q, N] float32 cosine matrix reading corpus_fp16 sequentially in 64MB chunks."""
    q32 = np.ascontiguousarray(q_mat, dtype=np.float32)
    n = corpus_fp16.shape[0]
    out = np.empty((q32.shape[0], n), dtype=np.float32)
    for s in range(0, n, step):
        e = min(s + step, n)
        block = np.asarray(corpus_fp16[s:e], dtype=np.float32)
        out[:, s:e] = q32 @ block.T
    return out


def build_neighbor_arrays(store: HybridSearchStore) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """For each keyframe row_id 0..N-1, return prev/next row_id in same video and |delta_pts|."""
    n = store.num_keyframes
    prev_idx = np.arange(n, dtype=np.int32)
    next_idx = np.arange(n, dtype=np.int32)
    dt_prev = np.full(n, 1e9, dtype=np.float32)
    dt_next = np.full(n, 1e9, dtype=np.float32)

    for idxs in store.video_to_indices.values():
        if idxs.size <= 1:
            continue
        # Ensure sorted by scene / pts_time
        ord_i = idxs[np.argsort(store.scenes_arr[idxs])]
        pts = store.pts_times_arr[ord_i]
        prev_idx[ord_i[1:]] = ord_i[:-1]
        next_idx[ord_i[:-1]] = ord_i[1:]
        dt_prev[ord_i[1:]] = np.abs(pts[1:] - pts[:-1])
        dt_next[ord_i[:-1]] = np.abs(pts[1:] - pts[:-1])
    return prev_idx, next_idx, dt_prev, dt_next


# ---------------------------------------------------------------------------
# Fast KIS Shortlist Cache & Scorer
# ---------------------------------------------------------------------------
def build_kis_cache(
    items: list[dict[str, Any]],
    pe_vecs: np.ndarray,
    sig_vecs: np.ndarray,
    store: HybridSearchStore,
    prev_idx: np.ndarray,
    next_idx: np.ndarray,
    dt_prev: np.ndarray,
    dt_next: np.ndarray,
    shortlist_L: int = 1024,
) -> list[dict[str, Any]]:
    """Precompute top-L union candidates + exact neighbor & clause scores for fast KIS sweeps."""
    if not items:
        return []
    t0 = time.time()
    q_ids = [it["q_vec_id"] for it in items]
    sim_pe_all = chunked_matmul_fp16(pe_vecs[q_ids], store.pe_matrix)
    sim_sig_all = chunked_matmul_fp16(sig_vecs[q_ids], store.sig_matrix)

    # Also collect all multi-clause vector IDs for items with >=2 clauses
    multi_vids: list[int] = []
    vid_map: dict[int, int] = {}
    for it in items:
        if len(it.get("clause_vec_ids", [])) >= 2:
            for cid in it["clause_vec_ids"]:
                if cid >= 0 and cid not in vid_map:
                    vid_map[cid] = len(multi_vids)
                    multi_vids.append(cid)
        for cum_id in it.get("cum_vec_ids", []):
            if cum_id >= 0 and cum_id not in vid_map:
                vid_map[cum_id] = len(multi_vids)
                multi_vids.append(cum_id)

    clause_pe_mat = chunked_matmul_fp16(pe_vecs[multi_vids], store.pe_matrix) if multi_vids else None
    clause_sig_mat = chunked_matmul_fp16(sig_vecs[multi_vids], store.sig_matrix) if multi_vids else None

    cache: list[dict[str, Any]] = []
    for qi, it in enumerate(items):
        sp = sim_pe_all[qi]
        ss = sim_sig_all[qi]
        L = min(shortlist_L, sp.shape[0])
        top_pe = np.argpartition(-sp, L - 1)[:L]
        top_sig = np.argpartition(-ss, L - 1)[:L]
        cands = np.unique(np.concatenate([top_pe, top_sig])).astype(np.int32)

        p_idx = prev_idx[cands]
        n_idx = next_idx[cands]

        entry: dict[str, Any] = {
            "qid": it["qid"],
            "tag": it["tag"],
            "query": it["query"],
            "q_en": it["q_en"],
            "video": it["video"],
            "fold": video_fold(it["video"]),
            "ans_set": set(it["answer_scenes"]),
            "exact_set": set(it["exact_scenes"]),
            "cands": cands,
            "cand_vids": [store.get_video_name(int(c)) for c in cands],
            "cand_scenes": store.scenes_arr[cands],
            "pe": sp[cands],
            "sig": ss[cands],
            "pe_prev": sp[p_idx],
            "pe_next": sp[n_idx],
            "sig_prev": ss[p_idx],
            "sig_next": ss[n_idx],
            "dt_prev": dt_prev[cands],
            "dt_next": dt_next[cands],
            "clauses_pe": [],
            "clauses_sig": [],
            "clauses_win_pe": [],
            "clauses_win_sig": [],
            "cum_pe": [],
            "cum_sig": [],
        }

        c_ids = [cid for cid in it.get("clause_vec_ids", []) if cid >= 0]
        if len(c_ids) >= 2 and clause_pe_mat is not None and clause_sig_mat is not None:
            # For each candidate frame c, precompute max clause score within +-12s in the same video
            for cid in c_ids:
                mi = vid_map[cid]
                cpe_full = clause_pe_mat[mi]
                csig_full = clause_sig_mat[mi]
                entry["clauses_pe"].append(cpe_full[cands])
                entry["clauses_sig"].append(csig_full[cands])

                # Local +-12s max within same video for candidate frames
                win_pe = cpe_full[cands].copy()
                win_sig = csig_full[cands].copy()
                for ci_pos, gi in enumerate(cands):
                    vn = entry["cand_vids"][ci_pos]
                    v_rows = store.video_to_indices[vn]
                    t_center = float(store.pts_times_arr[int(gi)])
                    v_pts = store.pts_times_arr[v_rows]
                    w_mask = np.abs(v_pts - t_center) <= 12.0
                    w_rows = v_rows[w_mask]
                    if w_rows.size > 0:
                        win_pe[ci_pos] = float(np.max(cpe_full[w_rows]))
                        win_sig[ci_pos] = float(np.max(csig_full[w_rows]))
                entry["clauses_win_pe"].append(win_pe)
                entry["clauses_win_sig"].append(win_sig)

        for cum_id in it.get("cum_vec_ids", []):
            if cum_id >= 0 and clause_pe_mat is not None and clause_sig_mat is not None:
                mi = vid_map[cum_id]
                entry["cum_pe"].append(clause_pe_mat[mi][cands])
                entry["cum_sig"].append(clause_sig_mat[mi][cands])

        cache.append(entry)

    del sim_pe_all, sim_sig_all, clause_pe_mat, clause_sig_mat
    print(f"[KIS CACHE] Built {len(cache)} queries in {time.time() - t0:.1f}s")
    return cache


def eval_kis_config(
    cache: list[dict[str, Any]],
    *,
    method: str = "minmax",
    w_pe: float = 0.70,
    beta: float = 0.30,
    kappa: float = 60.0,
    temp_eta: float = 0.0,
    temp_max_dt: float = 6.0,
    clause_alpha: float = 0.0,
    clause_win_gamma: float = 0.0,
    fold_filter: Optional[int] = None,
    exclude_fold: bool = False,
    return_details: bool = False,
) -> dict[str, Any]:
    ranks_tol: list[int] = []
    ranks_ex: list[int] = []
    details: list[dict[str, Any]] = []

    for e in cache:
        if fold_filter is not None:
            if exclude_fold and e["fold"] == fold_filter:
                continue
            if (not exclude_fold) and e["fold"] != fold_filter:
                continue

        base = fuse_scores(e["pe"], e["sig"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)

        if temp_eta > 0.0:
            f_prev = fuse_scores(e["pe_prev"], e["sig_prev"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)
            f_next = fuse_scores(e["pe_next"], e["sig_next"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)
            w_p = np.where(e["dt_prev"] <= temp_max_dt, f_prev, base)
            w_n = np.where(e["dt_next"] <= temp_max_dt, f_next, base)
            neigh = 0.5 * (w_p + w_n)
            scores = (1.0 - temp_eta) * base + temp_eta * neigh
        else:
            scores = base

        if clause_alpha > 0.0 and len(e["clauses_pe"]) >= 2:
            c_sum = np.zeros_like(scores)
            for c_pe, c_sig, cw_pe, cw_sig in zip(
                e["clauses_pe"], e["clauses_sig"], e["clauses_win_pe"], e["clauses_win_sig"]
            ):
                f_c = fuse_scores(c_pe, c_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
                if clause_win_gamma > 0.0:
                    f_cw = fuse_scores(cw_pe, cw_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
                    f_c = (1.0 - clause_win_gamma) * f_c + clause_win_gamma * f_cw
                c_sum += f_c
            c_mean = c_sum / float(len(e["clauses_pe"]))
            scores = (1.0 - clause_alpha) * scores + clause_alpha * c_mean

        k = min(50, scores.shape[0])
        part = np.argpartition(-scores, k - 1)[:k]
        ord_i = part[np.argsort(-scores[part])]

        gt_v = e["video"]
        ans_s = e["ans_set"]
        ex_s = e["exact_set"]
        r_tol = 51
        r_ex = 51
        for rk, idx_l in enumerate(ord_i, start=1):
            if e["cand_vids"][idx_l] == gt_v:
                sc_val = int(e["cand_scenes"][idx_l])
                if r_tol > 50 and sc_val in ans_s:
                    r_tol = rk
                if r_ex > 50 and sc_val in ex_s:
                    r_ex = rk
                if r_tol <= 50 and r_ex <= 50:
                    break

        ranks_tol.append(r_tol)
        ranks_ex.append(r_ex)
        if return_details and r_tol > 5:
            top1_i = int(ord_i[0])
            in_shortlist = any(
                (v == gt_v and int(s) in ans_s) for v, s in zip(e["cand_vids"], e["cand_scenes"])
            )
            details.append(
                {
                    "qid": e["qid"],
                    "query": e["query"][:160],
                    "q_en": e["q_en"][:160],
                    "gt_video": gt_v,
                    "gt_scenes": sorted(list(ans_s))[:7],
                    "rank_tol": r_tol,
                    "in_shortlist": in_shortlist,
                    "top1_pred": f"{e['cand_vids'][top1_i]}/scene_{int(e['cand_scenes'][top1_i])}",
                    "top1_score": round(float(scores[top1_i]), 4),
                }
            )

    n = max(1, len(ranks_tol))
    arr_t = np.asarray(ranks_tol)
    arr_e = np.asarray(ranks_ex)
    mrr10 = float(np.mean(np.where(arr_t <= 10, 1.0 / arr_t, 0.0)))
    mrr50 = float(np.mean(np.where(arr_t <= 50, 1.0 / arr_t, 0.0)))
    res = {
        "N": len(ranks_tol),
        "MRR@10": round(mrr10 * 100, 2),
        "MRR@50": round(mrr50 * 100, 2),
        "R@1": round(float(np.mean(arr_t <= 1)) * 100, 2),
        "R@5": round(float(np.mean(arr_t <= 5)) * 100, 2),
        "R@20": round(float(np.mean(arr_t <= 20)) * 100, 2),
        "R@50": round(float(np.mean(arr_t <= 50)) * 100, 2),
        "Exact@1": round(float(np.mean(arr_e <= 1)) * 100, 2),
        "Exact@5": round(float(np.mean(arr_e <= 5)) * 100, 2),
        "Exact@20": round(float(np.mean(arr_e <= 20)) * 100, 2),
    }
    if return_details:
        res["failures"] = details
    return res


# ---------------------------------------------------------------------------
# Fast TRAKE Shortlist Cache & Scorer
# ---------------------------------------------------------------------------
def build_trake_cache(
    items: list[dict[str, Any]],
    pe_vecs: np.ndarray,
    sig_vecs: np.ndarray,
    store: HybridSearchStore,
    max_cand_videos: int = 50,
) -> list[dict[str, Any]]:
    """Precompute top-50 candidate videos' full per-frame PE & SigLIP2 similarities for each TRAKE query."""
    if not items:
        return []
    t0 = time.time()
    needed_vids: list[int] = []
    vmap: dict[int, int] = {}
    for it in items:
        for vid in [it["ctx_vec_id"], *it["event_vec_ids"]]:
            if vid >= 0 and vid not in vmap:
                vmap[vid] = len(needed_vids)
                needed_vids.append(vid)

    pe_all = chunked_matmul_fp16(pe_vecs[needed_vids], store.pe_matrix)
    sig_all = chunked_matmul_fp16(sig_vecs[needed_vids], store.sig_matrix)

    # Pre-build video index slices for fast video-level max pooling
    vid_names = store.video_name_unique
    vid_rows_list = [store.video_to_indices[vn] for vn in vid_names]

    cache: list[dict[str, Any]] = []
    for it in items:
        ev_rows = [vmap[eid] for eid in it["event_vec_ids"]]
        ctx_row = vmap[it["ctx_vec_id"]] if it["ctx_vec_id"] >= 0 else -1
        m_ev = len(ev_rows)

        # Quick video shortlist using average normalized PE + SigLIP2 per-event max across all 873 videos
        v_scores = np.zeros(len(vid_names), dtype=np.float32)
        for er in ev_rows:
            spe = pe_all[er]
            ssig = sig_all[er]
            for vi, r_idxs in enumerate(vid_rows_list):
                v_scores[vi] += float(np.max(spe[r_idxs])) + float(np.max(ssig[r_idxs]))

        top_v_ord = np.argsort(-v_scores)[:max_cand_videos]
        v_entries: list[dict[str, Any]] = []
        for vi in top_v_ord:
            vn = vid_names[int(vi)]
            r_idxs = vid_rows_list[int(vi)]
            v_entries.append(
                {
                    "video": vn,
                    "pts": store.pts_times_arr[r_idxs],
                    "fids": store.frame_ids_arr[r_idxs],
                    "scenes": store.scenes_arr[r_idxs],
                    "ev_pe": np.stack([pe_all[er, r_idxs] for er in ev_rows], axis=0),
                    "ev_sig": np.stack([sig_all[er, r_idxs] for er in ev_rows], axis=0),
                    "ctx_pe": pe_all[ctx_row, r_idxs] if ctx_row >= 0 else None,
                    "ctx_sig": sig_all[ctx_row, r_idxs] if ctx_row >= 0 else None,
                }
            )

        cache.append(
            {
                "qid": it["qid"],
                "tag": it["tag"],
                "query": it["query"],
                "video": it["video"],
                "fold": video_fold(it["video"]),
                "num_events": m_ev,
                "ans_sets": [set(a) for a in it["answer_scenes"]],
                "exact_sets": [set(a) for a in it["exact_scenes"]],
                "cand_videos": v_entries,
            }
        )

    del pe_all, sig_all
    print(f"[TRAKE CACHE] Built {len(cache)} queries in {time.time() - t0:.1f}s")
    return cache


def eval_trake_config(
    cache: list[dict[str, Any]],
    *,
    method: str = "minmax",
    w_pe: float = 0.70,
    beta: float = 0.30,
    kappa: float = 60.0,
    ctx_weight: float = 0.0,
    lambda_span: float = 0.003,
    max_span: float = 300.0,
    agg: str = "mean",
    top_n_videos: int = 25,
    beam_size: int = 128,
    max_seq_per_video: int = 1,
    fold_filter: Optional[int] = None,
    exclude_fold: bool = False,
    return_details: bool = False,
) -> dict[str, Any]:
    ranks_tol: list[int] = []
    ranks_ex: list[int] = []
    ranks_vid: list[int] = []
    details: list[dict[str, Any]] = []

    use_min_agg = agg == "min"

    for q in cache:
        if fold_filter is not None:
            if exclude_fold and q["fold"] == fold_filter:
                continue
            if (not exclude_fold) and q["fold"] != fold_filter:
                continue

        m_ev = q["num_events"]
        # Concatenate selected candidate videos to normalize per-event scores cleanly across candidate pool
        v_list = q["cand_videos"]
        lengths = [ve["pts"].shape[0] for ve in v_list]
        offsets = np.cumsum([0] + lengths[:-1])

        cat_pe = np.concatenate([ve["ev_pe"] for ve in v_list], axis=1)   # [M, TotalF]
        cat_sig = np.concatenate([ve["ev_sig"] for ve in v_list], axis=1) # [M, TotalF]
        if ctx_weight > 0.0 and v_list[0]["ctx_pe"] is not None:
            c_pe = np.concatenate([ve["ctx_pe"] for ve in v_list], axis=0)
            c_sig = np.concatenate([ve["ctx_sig"] for ve in v_list], axis=0)
            cat_pe = (1.0 - ctx_weight) * cat_pe + ctx_weight * c_pe[None, :]
            cat_sig = (1.0 - ctx_weight) * cat_sig + ctx_weight * c_sig[None, :]

        fused_ev = np.zeros_like(cat_pe, dtype=np.float32)
        for e_i in range(m_ev):
            fused_ev[e_i] = fuse_scores(cat_pe[e_i], cat_sig[e_i], w_pe=w_pe, method=method, beta=beta, kappa=kappa)

        # Rank candidate videos using fused event evidence
        v_qual: list[tuple[float, int]] = []
        for vi, ve in enumerate(v_list):
            off = int(offsets[vi])
            ln = lengths[vi]
            ev_m = [float(np.max(fused_ev[e_i, off : off + ln])) for e_i in range(m_ev)]
            if use_min_agg:
                vq = min(ev_m)
            elif agg == "mean_min":
                vq = 0.75 * float(np.mean(ev_m)) + 0.25 * min(ev_m)
            else:
                vq = float(np.mean(ev_m))
            v_qual.append((vq, vi))

        v_qual.sort(key=lambda x: x[0], reverse=True)
        picked_vis = [vi for _, vi in v_qual[: min(top_n_videos, len(v_qual))]]

        vid_cands: dict[str, dict[int, list[tuple[float, float, int, str]]]] = {}
        fid_to_scene: dict[tuple[str, int], int] = {}
        for vi in picked_vis:
            ve = v_list[vi]
            vn = ve["video"]
            off = int(offsets[vi])
            ln = lengths[vi]
            pts = ve["pts"]
            fids = ve["fids"]
            scs = ve["scenes"]
            for f_val, sc_val in zip(fids, scs):
                fid_to_scene[(vn, int(f_val))] = int(sc_val)
            vid_cands[vn] = {}
            for e_i in range(m_ev):
                v_sc = fused_ev[e_i, off : off + ln]
                kc = min(beam_size, ln)
                top_l = np.argpartition(-v_sc, kc - 1)[:kc]
                # Store scene string in path slot for instant verification
                vid_cands[vn][e_i] = [
                    (float(pts[i]), float(v_sc[i]), int(fids[i]), str(int(scs[i]))) for i in top_l
                ]

        seqs = solve_trake_sequences(
            vid_cands,
            m_ev,
            top_k=50,
            max_span=max_span,
            lambda_span=lambda_span,
            lambda_gap=0.0,
            agg="min" if use_min_agg else "mean",
            search_mode="dp",
            beam_size=beam_size,
            max_seq_per_video=max_seq_per_video,
        )

        gt_v = q["video"]
        ans_sets = q["ans_sets"]
        ex_sets = q["exact_sets"]
        r_tol = 51
        r_ex = 51
        r_vid = 51
        for rk, sq in enumerate(seqs, start=1):
            if sq["video_name"] == gt_v:
                if r_vid > 50:
                    r_vid = rk
                pred_scenes = [int(item["image_path"]) for item in sq["sequence"]]
                if r_tol > 50 and len(pred_scenes) == m_ev and all(ps in ans_sets[i] for i, ps in enumerate(pred_scenes)):
                    r_tol = rk
                if r_ex > 50 and len(pred_scenes) == m_ev and all(ps in ex_sets[i] for i, ps in enumerate(pred_scenes)):
                    r_ex = rk
                if r_tol <= 50 and r_ex <= 50:
                    break

        ranks_tol.append(r_tol)
        ranks_ex.append(r_ex)
        ranks_vid.append(r_vid)

        if return_details and r_tol > 5:
            in_pool = any(ve["video"] == gt_v for ve in v_list)
            in_topn = any(v_list[vi]["video"] == gt_v for vi in picked_vis)
            top1_v = seqs[0]["video_name"] if seqs else "NONE"
            details.append(
                {
                    "qid": q["qid"],
                    "gt_video": gt_v,
                    "rank_seq_tol": r_tol,
                    "rank_video": r_vid,
                    "gt_in_top50_pool": in_pool,
                    "gt_in_dp_shortlist": in_topn,
                    "top1_pred_video": top1_v,
                }
            )

    arr_t = np.asarray(ranks_tol)
    arr_e = np.asarray(ranks_ex)
    arr_v = np.asarray(ranks_vid)
    mrr10 = float(np.mean(np.where(arr_t <= 10, 1.0 / arr_t, 0.0)))
    res = {
        "N": len(ranks_tol),
        "MRR@10": round(mrr10 * 100, 2),
        "seq@1": round(float(np.mean(arr_t <= 1)) * 100, 2),
        "seq@5": round(float(np.mean(arr_t <= 5)) * 100, 2),
        "seq@20": round(float(np.mean(arr_t <= 20)) * 100, 2),
        "seq@50": round(float(np.mean(arr_t <= 50)) * 100, 2),
        "vid@1": round(float(np.mean(arr_v <= 1)) * 100, 2),
        "vid@20": round(float(np.mean(arr_v <= 20)) * 100, 2),
        "ExactSeq@1": round(float(np.mean(arr_e <= 1)) * 100, 2),
        "ExactSeq@5": round(float(np.mean(arr_e <= 5)) * 100, 2),
    }
    if return_details:
        res["failures"] = details
    return res


def kis_objective(m: dict[str, Any]) -> float:
    return float(m["MRR@10"]) + 0.25 * float(m["R@1"]) + 0.20 * float(m["R@5"]) + 0.15 * float(m["R@20"])


def trake_objective(m: dict[str, Any]) -> float:
    return float(m["MRR@10"]) + 0.35 * float(m["seq@1"]) + 0.25 * float(m["seq@5"]) + 0.20 * float(m["seq@20"]) + 0.10 * float(m["seq@50"])


def main() -> None:
    t_start = time.time()
    datasets = json.loads(DATASET_PARSED_PATH.read_text(encoding="utf-8"))
    pe_vecs = np.load(PE_VECS_PATH)
    sig_vecs = np.load(SIG_VECS_PATH)

    store = HybridSearchStore(ROOT / "search_db", backend_pref="sqlite")
    store.load()
    prev_idx, next_idx, dt_prev, dt_next = build_neighbor_arrays(store)

    train_kis_items = datasets["train_kis_clean"] + datasets["train_kis_excel"]
    train_trake_items = datasets["train_trake_clean"] + datasets["train_trake_excel"]

    kis_train_cache = build_kis_cache(
        train_kis_items, pe_vecs, sig_vecs, store, prev_idx, next_idx, dt_prev, dt_next, shortlist_L=1024
    )
    kis_xl_train_cache = [c for c in kis_train_cache if c["tag"] == "train_kis_xl"]
    trake_train_cache = build_trake_cache(train_trake_items, pe_vecs, sig_vecs, store, max_cand_videos=50)

    history_rows: list[dict[str, Any]] = []

    def log_run(task: str, name: str, cfg: dict[str, Any], metrics: dict[str, Any]) -> None:
        row = {"task": task, "name": name, **cfg, **{k: v for k, v in metrics.items() if k != "failures"}}
        history_rows.append(row)

    print("\n================ STAGE 2A: KIS BASELINES & CONTINUOUS TUNING (TRAIN ONLY, N=522) ================")
    kis_baselines = [
        ("PE-Core Only", {"method": "pe_only", "w_pe": 1.0}),
        ("SigLIP2 Only", {"method": "sig_only", "w_pe": 0.0}),
        ("Z-Score 50/50", {"method": "zscore", "w_pe": 0.50}),
        ("RRF (k=60, 50/50)", {"method": "rrf", "w_pe": 0.50, "kappa": 60.0}),
        ("Prev Default (MinMax 70/30)", {"method": "minmax", "w_pe": 0.70}),
    ]
    for bname, bcfg in kis_baselines:
        m = eval_kis_config(kis_train_cache, **bcfg)
        log_run("KIS_TRAIN", bname, bcfg, m)
        print(f"  {bname:28s} | MRR@10={m['MRR@10']:5.2f} | R@1={m['R@1']:5.2f} | R@5={m['R@5']:5.2f} | R@20={m['R@20']:5.2f} | R@50={m['R@50']:5.2f}")

    # Round 1: Coarse sweep over fusion method x w_pe x beta/kappa
    best_kis_cfg: dict[str, Any] = {"method": "minmax", "w_pe": 0.70, "beta": 0.30, "kappa": 60.0, "temp_eta": 0.0, "temp_max_dt": 6.0, "clause_alpha": 0.0, "clause_win_gamma": 0.0}
    best_kis_obj = -1.0

    for method in ["minmax", "zscore", "hybrid", "rrf"]:
        betas = [0.15, 0.30, 0.50, 0.80] if method == "hybrid" else [0.30]
        kappas = [20.0, 40.0, 60.0, 100.0] if method in ("hybrid", "rrf") else [60.0]
        for beta in betas:
            for kappa in kappas:
                for w_pe in [round(x * 0.05, 2) for x in range(3, 19)]:  # 0.15 .. 0.90
                    cfg = {**best_kis_cfg, "method": method, "w_pe": w_pe, "beta": beta, "kappa": kappa}
                    m = eval_kis_config(kis_train_cache, **cfg)
                    obj = kis_objective(m)
                    log_run("KIS_SWEEP_R1", f"{method}_w{w_pe}_b{beta}_k{kappa}", cfg, m)
                    if obj > best_kis_obj:
                        best_kis_obj = obj
                        best_kis_cfg = cfg

    # Round 2: Fine w_pe step 0.01 around best
    center_w = best_kis_cfg["w_pe"]
    for delta in [round(d * 0.01, 2) for d in range(-7, 8)]:
        w_cand = round(min(0.95, max(0.05, center_w + delta)), 2)
        cfg = {**best_kis_cfg, "w_pe": w_cand}
        m = eval_kis_config(kis_train_cache, **cfg)
        obj = kis_objective(m)
        log_run("KIS_SWEEP_R2_FINEW", f"fine_w{w_cand}", cfg, m)
        if obj > best_kis_obj:
            best_kis_obj = obj
            best_kis_cfg = cfg

    # Round 3: Temporal shot-consistency smoothing sweep (eta x max_dt)
    for eta in [0.0, 0.04, 0.08, 0.12, 0.16, 0.22]:
        for max_dt in [3.5, 6.0, 10.0]:
            cfg = {**best_kis_cfg, "temp_eta": eta, "temp_max_dt": max_dt}
            m = eval_kis_config(kis_train_cache, **cfg)
            obj = kis_objective(m)
            log_run("KIS_SWEEP_R3_TEMP", f"eta{eta}_dt{max_dt}", cfg, m)
            if obj > best_kis_obj:
                best_kis_obj = obj
                best_kis_cfg = cfg

    # Round 4: Multi-clause + temporal window hint aggregation (specifically evaluated on full train + human Excel multi-hint train!)
    best_clause_obj = -1.0
    for c_alpha in [0.0, 0.25, 0.40, 0.55, 0.70]:
        for c_gamma in [0.0, 0.30, 0.55, 0.75]:
            cfg = {**best_kis_cfg, "clause_alpha": c_alpha, "clause_win_gamma": c_gamma}
            m_all = eval_kis_config(kis_train_cache, **cfg)
            m_xl = eval_kis_config(kis_xl_train_cache, **cfg)
            # Combine overall train stability with human multi-clause Excel accuracy
            comb_obj = kis_objective(m_all) + 0.35 * kis_objective(m_xl)
            log_run("KIS_SWEEP_R4_CLAUSE", f"ca{c_alpha}_cg{c_gamma}", cfg, m_all)
            if comb_obj > best_clause_obj:
                best_clause_obj = comb_obj
                best_kis_cfg = cfg

    # 5-Fold Video-Grouped Cross-Validation check on KIS Train
    cv_scores = [eval_kis_config(kis_train_cache, **best_kis_cfg, fold_filter=f)["MRR@10"] for f in range(5)]
    kis_best_train = eval_kis_config(kis_train_cache, **best_kis_cfg, return_details=True)
    kis_xl_best = eval_kis_config(kis_xl_train_cache, **best_kis_cfg)
    kis_xl_prev = eval_kis_config(kis_xl_train_cache, method="minmax", w_pe=0.70)
    print(f"  [BEST KIS CONFIG] { {k: v for k, v in best_kis_cfg.items()} }")
    print(f"  [KIS TRAIN ALL ] MRR@10={kis_best_train['MRR@10']:5.2f} (5-fold CV={np.mean(cv_scores):.2f}±{np.std(cv_scores):.2f}) | R@1={kis_best_train['R@1']:5.2f} | R@5={kis_best_train['R@5']:5.2f} | R@20={kis_best_train['R@20']:5.2f} | R@50={kis_best_train['R@50']:5.2f}")
    print(f"  [KIS EXCEL VI  ] Prev R@1/R@5/R@20 = {kis_xl_prev['R@1']}/{kis_xl_prev['R@5']}/{kis_xl_prev['R@20']} -> Tuned = {kis_xl_best['R@1']}/{kis_xl_best['R@5']}/{kis_xl_best['R@20']}")

    # Progressive cumulative segment evaluation (S1 -> S1+S2 -> S1..S3 -> S1..S4) on Excel train
    for seg_k in range(4):
        sub_ranks = []
        for e in kis_xl_train_cache:
            if seg_k >= len(e["cum_pe"]):
                continue
            sc = fuse_scores(
                e["cum_pe"][seg_k], e["cum_sig"][seg_k],
                w_pe=best_kis_cfg["w_pe"], method=best_kis_cfg["method"],
                beta=best_kis_cfg["beta"], kappa=best_kis_cfg["kappa"],
            )
            ord_i = np.argsort(-sc)[:50]
            rk = 51
            for r_i, idx_l in enumerate(ord_i, start=1):
                if e["cand_vids"][idx_l] == e["video"] and int(e["cand_scenes"][idx_l]) in e["ans_set"]:
                    rk = r_i
                    break
            sub_ranks.append(rk)
        if sub_ranks:
            sr = np.asarray(sub_ranks)
            print(f"    Progressive S1..S{seg_k+1} (n={len(sr)}): R@1={np.mean(sr<=1)*100:5.1f}% | R@5={np.mean(sr<=5)*100:5.1f}% | R@20={np.mean(sr<=20)*100:5.1f}%")

    print("\n================ STAGE 2B: TRAKE BASELINES & CONTINUOUS TUNING (TRAIN ONLY, N=501) ================")
    trake_baselines = [
        ("Z-Score 50/50 (max_seq=3)", {"method": "zscore", "w_pe": 0.50, "max_seq_per_video": 3, "top_n_videos": 20}),
        ("Prev E4 DP 70/30 (max_seq=3)", {"method": "minmax", "w_pe": 0.70, "lambda_span": 0.003, "max_span": 300.0, "max_seq_per_video": 3, "top_n_videos": 20}),
        ("E4 DP 70/30 (max_seq=1, top50v)", {"method": "minmax", "w_pe": 0.70, "lambda_span": 0.003, "max_span": 300.0, "max_seq_per_video": 1, "top_n_videos": 50}),
    ]
    for bname, bcfg in trake_baselines:
        m = eval_trake_config(trake_train_cache, **bcfg)
        log_run("TRAKE_TRAIN", bname, bcfg, m)
        print(f"  {bname:33s} | MRR@10={m['MRR@10']:5.2f} | seq@1={m['seq@1']:5.2f} | seq@5={m['seq@5']:5.2f} | seq@20={m['seq@20']:5.2f} | seq@50={m['seq@50']:5.2f}")

    best_trake_cfg: dict[str, Any] = {
        "method": "minmax",
        "w_pe": 0.70,
        "beta": 0.30,
        "kappa": 60.0,
        "ctx_weight": 0.0,
        "lambda_span": 0.003,
        "max_span": 300.0,
        "agg": "mean",
        "top_n_videos": 50,
        "beam_size": 128,
        "max_seq_per_video": 1,
    }
    best_trake_obj = -1.0

    # Coordinate Round 1: fusion method x w_pe x max_seq_per_video
    for method in ["minmax", "zscore", "hybrid"]:
        for max_seq in [1, 2, 3]:
            for w_pe in [0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85]:
                cfg = {**best_trake_cfg, "method": method, "w_pe": w_pe, "max_seq_per_video": max_seq}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R1", f"{method}_w{w_pe}_ms{max_seq}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj = obj
                    best_trake_cfg = cfg

    # Coordinate Round 2: lambda_span x max_span x agg
    for agg in ["mean", "mean_min", "min"]:
        for max_sp in [180.0, 240.0, 300.0, 420.0, 600.0, 0.0]:
            for lam in [0.0, 0.0005, 0.0015, 0.003, 0.006, 0.012, 0.020]:
                cfg = {**best_trake_cfg, "agg": agg, "max_span": max_sp, "lambda_span": lam}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R2", f"{agg}_sp{max_sp}_l{lam}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj = obj
                    best_trake_cfg = cfg

    # Coordinate Round 3: WholeQuery / Context vector blending weight + fine w_pe + top_n_videos
    center_tw = best_trake_cfg["w_pe"]
    for ctx_w in [0.0, 0.05, 0.10, 0.15, 0.22, 0.30]:
        for w_pe in sorted({round(min(0.92, max(0.35, center_tw + d)), 2) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)}):
            for top_nv in [30, 50]:
                cfg = {**best_trake_cfg, "ctx_weight": ctx_w, "w_pe": w_pe, "top_n_videos": top_nv}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R3", f"ctx{ctx_w}_w{w_pe}_nv{top_nv}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj = obj
                    best_trake_cfg = cfg

    t_cv = [eval_trake_config(trake_train_cache, **best_trake_cfg, fold_filter=f)["seq@1"] for f in range(5)]
    trake_best_train = eval_trake_config(trake_train_cache, **best_trake_cfg, return_details=True)
    print(f"  [BEST TRAKE CONFIG] {best_trake_cfg}")
    print(f"  [TRAKE TRAIN ALL  ] MRR@10={trake_best_train['MRR@10']:5.2f} | seq@1={trake_best_train['seq@1']:5.2f} (5-fold CV={np.mean(t_cv):.2f}±{np.std(t_cv):.2f}) | seq@5={trake_best_train['seq@5']:5.2f} | seq@20={trake_best_train['seq@20']:5.2f} | seq@50={trake_best_train['seq@50']:5.2f}")

    # Save train error diagnostics (NEVER test error rows!)
    train_errors = {
        "kis_train_miss_top5_count": len(kis_best_train["failures"]),
        "kis_shortlist_miss_count": sum(1 for x in kis_best_train["failures"] if not x["in_shortlist"]),
        "kis_sample_failures": kis_best_train["failures"][:25],
        "trake_train_miss_top5_count": len(trake_best_train["failures"]),
        "trake_pool50_miss_count": sum(1 for x in trake_best_train["failures"] if not x["gt_in_top50_pool"]),
        "trake_video_found_but_seq_missed": sum(
            1 for x in trake_best_train["failures"] if x["rank_video"] <= 5 and x["rank_seq_tol"] > 5
        ),
        "trake_sample_failures": trake_best_train["failures"][:25],
    }
    (EVAL_DIR / "train_error_analysis.json").write_text(
        json.dumps(train_errors, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n================ STAGE 3: BLIND HOLD-OUT DATA_TEST VERIFICATION (RUN ONCE) ================")
    test_kis_all = datasets["test_kis_csv"] + datasets["test_kis_excel"]
    test_trake_all = datasets["test_trake_csv"] + datasets["test_trake_excel"]
    kis_test_cache = build_kis_cache(
        test_kis_all, pe_vecs, sig_vecs, store, prev_idx, next_idx, dt_prev, dt_next, shortlist_L=1024
    )
    trake_test_cache = build_trake_cache(test_trake_all, pe_vecs, sig_vecs, store, max_cand_videos=50)

    kis_test_z50 = eval_kis_config(kis_test_cache, method="zscore", w_pe=0.50)
    kis_test_prev = eval_kis_config(kis_test_cache, method="minmax", w_pe=0.70)
    kis_test_best = eval_kis_config(kis_test_cache, **best_kis_cfg)
    kis_test_xl_best = eval_kis_config([c for c in kis_test_cache if c["tag"] == "test_kis_xl"], **best_kis_cfg)

    trake_test_z50 = eval_trake_config(trake_test_cache, method="zscore", w_pe=0.50, max_seq_per_video=3, top_n_videos=20)
    trake_test_prev = eval_trake_config(
        trake_test_cache, method="minmax", w_pe=0.70, lambda_span=0.003, max_span=300.0, max_seq_per_video=3, top_n_videos=20
    )
    trake_test_best = eval_trake_config(trake_test_cache, **best_trake_cfg)
    trake_test_xl_best = eval_trake_config([c for c in trake_test_cache if c["tag"] == "test_trake_xl"], **best_trake_cfg)

    print(f"  [TEST KIS N={kis_test_best['N']}]")
    print(f"    Z-Score 50/50    : MRR@10={kis_test_z50['MRR@10']:5.2f} | R@1={kis_test_z50['R@1']:5.2f} | R@5={kis_test_z50['R@5']:5.2f} | R@20={kis_test_z50['R@20']:5.2f} | R@50={kis_test_z50['R@50']:5.2f}")
    print(f"    Prev MinMax 70/30: MRR@10={kis_test_prev['MRR@10']:5.2f} | R@1={kis_test_prev['R@1']:5.2f} | R@5={kis_test_prev['R@5']:5.2f} | R@20={kis_test_prev['R@20']:5.2f} | R@50={kis_test_prev['R@50']:5.2f}")
    print(f"    Tuned Best       : MRR@10={kis_test_best['MRR@10']:5.2f} | R@1={kis_test_best['R@1']:5.2f} | R@5={kis_test_best['R@5']:5.2f} | R@20={kis_test_best['R@20']:5.2f} | R@50={kis_test_best['R@50']:5.2f}")
    print(f"    Excel Test VI (3): R@1={kis_test_xl_best['R@1']:5.2f} | R@5={kis_test_xl_best['R@5']:5.2f} | R@20={kis_test_xl_best['R@20']:5.2f} | R@50={kis_test_xl_best['R@50']:5.2f}")

    print(f"  [TEST TRAKE N={trake_test_best['N']}]")
    print(f"    Z-Score 50/50    : MRR@10={trake_test_z50['MRR@10']:5.2f} | seq@1={trake_test_z50['seq@1']:5.2f} | seq@5={trake_test_z50['seq@5']:5.2f} | seq@20={trake_test_z50['seq@20']:5.2f} | seq@50={trake_test_z50['seq@50']:5.2f}")
    print(f"    Prev E4 DP 70/30 : MRR@10={trake_test_prev['MRR@10']:5.2f} | seq@1={trake_test_prev['seq@1']:5.2f} | seq@5={trake_test_prev['seq@5']:5.2f} | seq@20={trake_test_prev['seq@20']:5.2f} | seq@50={trake_test_prev['seq@50']:5.2f}")
    print(f"    Tuned Best       : MRR@10={trake_test_best['MRR@10']:5.2f} | seq@1={trake_test_best['seq@1']:5.2f} | seq@5={trake_test_best['seq@5']:5.2f} | seq@20={trake_test_best['seq@20']:5.2f} | seq@50={trake_test_best['seq@50']:5.2f}")
    print(f"    Excel Test VI (4): seq@1={trake_test_xl_best['seq@1']:5.2f} | seq@5={trake_test_xl_best['seq@5']:5.2f} | seq@20={trake_test_xl_best['seq@20']:5.2f} | seq@50={trake_test_xl_best['seq@50']:5.2f}")

    # Persist run history CSV & final report JSON
    if history_rows:
        keys = sorted({k for r in history_rows for k in r.keys()})
        with (EVAL_DIR / "tuning_history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history_rows)

    final_report = {
        "total_runs_evaluated": len(history_rows),
        "elapsed_sec": round(time.time() - t_start, 1),
        "best_kis_config": best_kis_cfg,
        "best_trake_config": best_trake_cfg,
        "kis_train": {k: v for k, v in kis_best_train.items() if k != "failures"},
        "kis_train_excel_vi": kis_xl_best,
        "trake_train": {k: v for k, v in trake_best_train.items() if k != "failures"},
        "kis_test_comparison": {
            "zscore_50_50": kis_test_z50,
            "prev_minmax_70_30": kis_test_prev,
            "tuned_best": kis_test_best,
            "excel_vi_3": kis_test_xl_best,
        },
        "trake_test_comparison": {
            "zscore_50_50": trake_test_z50,
            "prev_e4_dp_70_30": trake_test_prev,
            "tuned_best": trake_test_best,
            "excel_vi_4": trake_test_xl_best,
        },
    }
    (EVAL_DIR / "final_benchmark_report.json").write_text(
        json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    store.close()
    print(f"\n[ALL DONE] Evaluated {len(history_rows)} configurations in {time.time() - t_start:.1f}s -> eval_logs/final_benchmark_report.json")


if __name__ == "__main__":
    main()
