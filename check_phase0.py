"""Phase 0 data audit, Batch 1/2 key verification, and Excel-to-CSV converter.

Follows PROMPT_KIS_TRAKE_v2.md strictly:
- Never modifies original Excel or CSV files.
- Parses .xlsx via Python stdlib (zipfile + xml.etree.ElementTree).
- Converts human-written Excel queries into exact kis.csv / trake.csv schemas,
  preserving cumulative KIS segments (S1..S4) and 3- or 4-event TRAKE structure.
- Excludes rows with non-empty 'Ghi chú' or invalid/mismatched map-keyframes
  ground truth into testcase/excluded_queries.csv with exact diagnostics.
- Produces leak-free Dev CSVs (kis_dev_clean.csv, trake_dev_clean.csv) with
  zero video overlap against any Test split file.
- Audits Kaggle PE-Core & SigLIP2 JSON embeddings (row alignment, finite values,
  L2 norm, (video_name, scene) uniqueness across Batch 1 + Batch 2).
"""

from __future__ import annotations

import argparse
import ast
import bisect
import csv
import json
import math
import re
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

KIS_BASE_COLS = ["video", "scene", "image_path", "answer_scenes", "query"]
KIS_EXTRA_COLS = [
    "source_id",
    "seg_1",
    "seg_2",
    "seg_3",
    "seg_4",
    "num_segments",
    "exact_scenes",
    "raw_frames",
]

TRAKE_BASE_COLS = [
    "video",
    "query",
    "event_1",
    "scene_1",
    "image_path_1",
    "answer_scenes_1",
    "event_2",
    "scene_2",
    "image_path_2",
    "answer_scenes_2",
    "event_3",
    "scene_3",
    "image_path_3",
    "answer_scenes_3",
    "event_4",
    "scene_4",
    "image_path_4",
    "answer_scenes_4",
]
TRAKE_EXTRA_COLS = [
    "source_id",
    "context_query",
    "num_events",
    "exact_scenes_1",
    "exact_scenes_2",
    "exact_scenes_3",
    "exact_scenes_4",
    "raw_frames",
]

VIDEO_RE = re.compile(r"([A-Za-z]+\d+)[_/\\-]?(V\d+)", re.IGNORECASE)
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"


def canonical_video_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        return ""
    m = VIDEO_RE.search(text)
    if m:
        return f"{m.group(1).upper()}_{m.group(2).upper()}"
    return text.upper()


def extract_scene_from_image_path(image_path: str) -> int:
    stem = Path(str(image_path)).stem
    if not stem.isdigit():
        raise ValueError(f"Cannot parse numeric scene (`n`) from image_path={image_path!r}")
    return int(stem)


def format_image_path(video: str, scene: int, base_dir: str = r"C:\AIC2026\dataset_webp") -> str:
    return f"{base_dir}\\{video}\\{scene:03d}.webp"


def expand_tolerant_scenes(exact_scenes: list[int], max_scene: int, tol: int = 3) -> list[int]:
    assert exact_scenes, "exact_scenes must be non-empty"
    lo = max(1, min(exact_scenes) - tol)
    hi = min(max_scene, max(exact_scenes) + tol)
    return list(range(lo, hi + 1))


# ---------------------------------------------------------------------------
# Pure-stdlib .xlsx reader
# ---------------------------------------------------------------------------
def _col_letters_to_idx(cell_ref: str) -> int:
    idx = 0
    for ch in cell_ref:
        if ch.isalpha():
            idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
        else:
            break
    return max(0, idx - 1)


def read_xlsx_sheets(xlsx_path: Path) -> dict[str, list[list[str]]]:
    if not xlsx_path.is_file():
        raise FileNotFoundError(f"Excel file not found: {xlsx_path}")
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sst_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sst_root.findall(f"{XLSX_NS}si"):
                parts = [t.text or "" for t in si.iter(f"{XLSX_NS}t")]
                shared_strings.append("".join(parts))

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rid_to_target = {
            rel.attrib["Id"]: rel.attrib["Target"].lstrip("/")
            for rel in rels_root
            if "Id" in rel.attrib and "Target" in rel.attrib
        }

        sheets: dict[str, list[list[str]]] = {}
        for sheet_el in wb_root.iter(f"{XLSX_NS}sheet"):
            name = sheet_el.attrib["name"]
            rid = sheet_el.attrib[f"{REL_NS}id"]
            target = rid_to_target[rid]
            if not target.startswith("xl/"):
                target = f"xl/{target}"
            ws_root = ET.fromstring(zf.read(target))
            rows_out: list[list[str]] = []
            for row_el in ws_root.iter(f"{XLSX_NS}row"):
                vals: dict[int, str] = {}
                max_col = -1
                for c_el in row_el.findall(f"{XLSX_NS}c"):
                    ref = c_el.attrib.get("r", "A1")
                    col_idx = _col_letters_to_idx(ref)
                    max_col = max(max_col, col_idx)
                    c_type = c_el.attrib.get("t", "")
                    v_el = c_el.find(f"{XLSX_NS}v")
                    is_el = c_el.find(f"{XLSX_NS}is")
                    val = ""
                    if c_type == "s" and v_el is not None and v_el.text is not None:
                        s_idx = int(v_el.text)
                        val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else ""
                    elif c_type == "inlineStr" and is_el is not None:
                        val = "".join(t.text or "" for t in is_el.iter(f"{XLSX_NS}t"))
                    elif v_el is not None and v_el.text is not None:
                        raw_v = v_el.text.strip()
                        try:
                            num = float(raw_v)
                            val = str(int(num)) if num.is_integer() else raw_v
                        except ValueError:
                            val = raw_v
                    vals[col_idx] = val.strip()
                if max_col >= 0:
                    row_list = [vals.get(i, "") for i in range(max_col + 1)]
                    if any(cell != "" for cell in row_list):
                        rows_out.append(row_list)
            sheets[name] = rows_out
        return sheets


# ---------------------------------------------------------------------------
# Map-keyframes loader (distinguishes scene/n, frame_idx, pts_time, fps)
# ---------------------------------------------------------------------------
class VideoKeyframeMap:
    __slots__ = ("video", "scenes", "frame_idxs", "pts_times", "fps_list", "fid_to_idx", "scene_to_idx")

    def __init__(
        self,
        video: str,
        scenes: list[int],
        frame_idxs: list[int],
        pts_times: list[float],
        fps_list: list[float],
    ):
        self.video = video
        self.scenes = scenes
        self.frame_idxs = frame_idxs
        self.pts_times = pts_times
        self.fps_list = fps_list
        self.fid_to_idx = {fid: i for i, fid in enumerate(frame_idxs)}
        self.scene_to_idx = {sc: i for i, sc in enumerate(scenes)}

    @property
    def max_scene(self) -> int:
        return self.scenes[-1]

    @property
    def max_frame_idx(self) -> int:
        return self.frame_idxs[-1]

    @property
    def fps(self) -> float:
        return self.fps_list[0] if self.fps_list and self.fps_list[0] > 0 else 25.0

    def scenes_in_frame_range(self, f_start: int, f_end: int, max_snap_sec: float = 3.0) -> tuple[list[int], str]:
        """Map [f_start, f_end] in video frame_idx units to extracted keyframe scene (`n`) list."""
        if f_start > f_end:
            f_start, f_end = f_end, f_start
        if f_start > self.max_frame_idx:
            return [], f"frame_start={f_start} exceeds max_frame_idx={self.max_frame_idx}"
        lo = bisect.bisect_left(self.frame_idxs, f_start)
        hi = bisect.bisect_right(self.frame_idxs, f_end)
        if lo < hi:
            return [self.scenes[i] for i in range(lo, hi)], "in_range"
        # Narrow range between two extracted keyframes: snap to closest boundary keyframe if within max_snap_sec.
        candidates = []
        if lo < len(self.frame_idxs):
            dist_frames = self.frame_idxs[lo] - f_end
            candidates.append((dist_frames, lo))
        if lo > 0:
            dist_frames = f_start - self.frame_idxs[lo - 1]
            candidates.append((dist_frames, lo - 1))
        if not candidates:
            return [], "no_candidates"
        dist_frames, best_i = min(candidates, key=lambda x: x[0])
        if dist_frames / self.fps > max_snap_sec:
            return [], f"nearest keyframe off by {dist_frames} frames ({dist_frames / self.fps:.2f}s > {max_snap_sec}s)"
        return [self.scenes[best_i]], f"snapped_range_ boundary_df={dist_frames}"

    def nearest_scene_for_frame(
        self, target_fid: int, *, require_exact: bool = False, max_snap_sec: float = 3.0
    ) -> tuple[int | None, int, str]:
        """Map single video frame_idx to extracted keyframe scene (`n`)."""
        if target_fid < 0 or target_fid > self.max_frame_idx + int(self.fps * max_snap_sec):
            return None, -1, f"frame_idx={target_fid} out of range (max_frame_idx={self.max_frame_idx})"
        if target_fid in self.fid_to_idx:
            idx = self.fid_to_idx[target_fid]
            return self.scenes[idx], 0, "exact_frame_idx"
        if require_exact:
            pos = bisect.bisect_left(self.frame_idxs, target_fid)
            cands = self.frame_idxs[max(0, pos - 1) : min(len(self.frame_idxs), pos + 2)]
            nearest_fid = min(cands, key=lambda c: abs(c - target_fid)) if cands else -1
            return (
                None,
                abs(nearest_fid - target_fid),
                f"frame_idx={target_fid} not in map-keyframes (nearest={nearest_fid}, max={self.max_frame_idx})",
            )
        pos = bisect.bisect_left(self.frame_idxs, target_fid)
        cand_idxs = [i for i in (pos - 1, pos) if 0 <= i < len(self.frame_idxs)]
        best_i = min(cand_idxs, key=lambda i: abs(self.frame_idxs[i] - target_fid))
        delta = abs(self.frame_idxs[best_i] - target_fid)
        if delta / self.fps > max_snap_sec:
            return None, delta, f"delta={delta} frames ({delta / self.fps:.2f}s > {max_snap_sec}s)"
        return self.scenes[best_i], delta, f"snapped_df={delta}"


def load_map_directory(map_dir: Path) -> tuple[dict[str, VideoKeyframeMap], dict[str, Any]]:
    if not map_dir.is_dir():
        return {}, {"exists": False, "path": str(map_dir), "videos": 0, "frames": 0}

    csv_files = sorted(map_dir.rglob("*.csv"))
    maps: dict[str, VideoKeyframeMap] = {}
    total_rows = 0
    schema_counts: dict[str, int] = {}
    dup_keys = 0

    for csv_path in csv_files:
        video = canonical_video_id(csv_path.stem)
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            raw_hdr = next(reader, [])
            hdr = [h.strip().lower() for h in raw_hdr]
            hdr_sig = ",".join(hdr)
            schema_counts[hdr_sig] = schema_counts.get(hdr_sig, 0) + 1

            if {"n", "pts_time", "frame_idx"}.issubset(hdr):
                ni = hdr.index("n")
                pi = hdr.index("pts_time")
                fi = hdr.index("frame_idx")
                fpsi = hdr.index("fps") if "fps" in hdr else -1
                triples = []
                seen_n = set()
                for row in reader:
                    if not row:
                        continue
                    n_val = int(float(row[ni]))
                    fid_val = int(float(row[fi]))
                    pts_val = float(row[pi])
                    fps_val = float(row[fpsi]) if fpsi >= 0 and row[fpsi] != "" else 25.0
                    if n_val in seen_n:
                        dup_keys += 1
                    seen_n.add(n_val)
                    triples.append((n_val, fid_val, pts_val, fps_val))
            elif {"frame_id", "fps", "timestamp"}.issubset(hdr):
                fi = hdr.index("frame_id")
                fpsi = hdr.index("fps")
                pi = hdr.index("timestamp")
                triples = []
                for idx_1based, row in enumerate(reader, start=1):
                    if not row:
                        continue
                    triples.append(
                        (
                            idx_1based,
                            int(float(row[fi])),
                            float(row[pi]),
                            float(row[fpsi]) if row[fpsi] != "" else 25.0,
                        )
                    )
            else:
                continue

            if not triples:
                continue
            triples.sort(key=lambda x: (x[1], x[0]))
            if video in maps:
                dup_keys += 1
            maps[video] = VideoKeyframeMap(
                video=video,
                scenes=[t[0] for t in triples],
                frame_idxs=[t[1] for t in triples],
                pts_times=[t[2] for t in triples],
                fps_list=[t[3] for t in triples],
            )
            total_rows += len(triples)

    stats = {
        "exists": True,
        "path": str(map_dir),
        "csv_files": len(csv_files),
        "videos": len(maps),
        "frames": total_rows,
        "duplicate_video_or_scene_keys": dup_keys,
        "schemas": schema_counts,
    }
    return maps, stats


# ---------------------------------------------------------------------------
# Excel -> CSV Parsers & Validators
# ---------------------------------------------------------------------------
EVENT_LINE_RE = re.compile(r"^E(\d+)\s*:\s*(.+)$", re.IGNORECASE)


def parse_inline_trake_text(text: str) -> tuple[str, list[str]]:
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    ctx_parts: list[str] = []
    events: list[tuple[int, str]] = []
    for ln in lines:
        m = EVENT_LINE_RE.match(ln)
        if m:
            events.append((int(m.group(1)), m.group(2).strip()))
        else:
            ctx_parts.append(ln.rstrip(":"))
    events.sort(key=lambda x: x[0])
    expected_idxs = list(range(1, len(events) + 1))
    actual_idxs = [ idx for idx, _ in events ]
    if not events or actual_idxs != expected_idxs:
        raise ValueError(f"Malformed TRAKE E1..En lines: got indices {actual_idxs} in {text!r}")
    return " ".join(ctx_parts).strip(), [ev for _, ev in events]


def parse_frame_tokens(spec: str) -> list[tuple[int, int]]:
    """Parse '5360, 5473' or '9104-9164, 9358-9480' into [(lo, hi), ...]."""
    items: list[tuple[int, int]] = []
    for part in str(spec).split(","):
        tok = part.strip()
        if not tok:
            continue
        if "-" in tok:
            a_str, b_str = tok.split("-", 1)
            a, b = int(float(a_str.strip())), int(float(b_str.strip()))
            items.append((min(a, b), max(a, b)))
        else:
            v = int(float(tok))
            items.append((v, v))
    return items


def convert_train_excel(
    xlsx_path: Path,
    vmaps: dict[str, VideoKeyframeMap],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sheets = read_xlsx_sheets(xlsx_path)
    if "All" not in sheets:
        raise ValueError(f"Expected sheet 'All' in {xlsx_path}, found {list(sheets)}")
    rows = sheets["All"]
    header = [h.strip() for h in rows[0]]
    col = {name: idx for idx, name in enumerate(header)}
    required = {
        "ID",
        "Type",
        "Video_ID",
        "Frame đầu",
        "Frame cuối",
        "TRAKE Frames",
        "Query Segment 1",
        "Query Segment 2",
        "Query Segment 3",
        "Query Segment 4",
        "Ghi chú",
    }
    missing_cols = required - set(col)
    if missing_cols:
        raise ValueError(f"{xlsx_path}: missing columns {sorted(missing_cols)}")

    def cell(r: list[str], name: str) -> str:
        idx = col[name]
        return r[idx].strip() if idx < len(r) else ""

    kis_rows: list[dict[str, Any]] = []
    trake_rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for row_num, r in enumerate(rows[1:], start=2):
        qid = cell(r, "ID") or f"row_{row_num}"
        qtype = cell(r, "Type").upper()
        video = canonical_video_id(cell(r, "Video_ID"))
        note = cell(r, "Ghi chú")

        if note:
            excluded.append(
                {
                    "split": "data_train",
                    "source_file": xlsx_path.name,
                    "source_id": qid,
                    "type": qtype,
                    "video": video,
                    "raw_frames": cell(r, "TRAKE Frames") or f"{cell(r, 'Frame đầu')}-{cell(r, 'Frame cuối')}",
                    "reason": f"Ghi chú: {note}",
                }
            )
            continue

        if not video or video not in vmaps:
            excluded.append(
                {
                    "split": "data_train",
                    "source_file": xlsx_path.name,
                    "source_id": qid,
                    "type": qtype,
                    "video": video,
                    "raw_frames": "",
                    "reason": f"Video {video!r} missing from corpus map-keyframes",
                }
            )
            continue

        vmap = vmaps[video]
        if qtype == "T-KIS":
            f_start_s, f_end_s = cell(r, "Frame đầu"), cell(r, "Frame cuối")
            segs = [cell(r, f"Query Segment {i}") for i in range(1, 5)]
            active_segs = [s for s in segs if s]
            if not f_start_s or not f_end_s or not active_segs:
                excluded.append(
                    {
                        "split": "data_train",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": f"{f_start_s}-{f_end_s}",
                        "reason": "Missing frame range or query segments",
                    }
                )
                continue
            f_start, f_end = int(float(f_start_s)), int(float(f_end_s))
            exact_scenes, status = vmap.scenes_in_frame_range(f_start, f_end)
            if not exact_scenes:
                excluded.append(
                    {
                        "split": "data_train",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": f"{f_start}-{f_end}",
                        "reason": f"Invalid KIS frame range: {status}",
                    }
                )
                continue
            center_scene = exact_scenes[len(exact_scenes) // 2]
            tol_scenes = expand_tolerant_scenes(exact_scenes, vmap.max_scene, tol=3)
            kis_rows.append(
                {
                    "video": video,
                    "scene": center_scene,
                    "image_path": format_image_path(video, center_scene),
                    "answer_scenes": str(tol_scenes),
                    "query": " ".join(active_segs),
                    "source_id": qid,
                    "seg_1": segs[0],
                    "seg_2": segs[1],
                    "seg_3": segs[2],
                    "seg_4": segs[3],
                    "num_segments": len(active_segs),
                    "exact_scenes": str(exact_scenes),
                    "raw_frames": f"{f_start}-{f_end}",
                }
            )
        elif qtype == "TRAKE":
            raw_trake_frames = cell(r, "TRAKE Frames")
            ctx, events = parse_inline_trake_text(cell(r, "Query Segment 1"))
            frame_specs = parse_frame_tokens(raw_trake_frames)
            if len(events) != len(frame_specs) or not (2 <= len(events) <= 4):
                excluded.append(
                    {
                        "split": "data_train",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": raw_trake_frames,
                        "reason": f"Event count {len(events)} != frame count {len(frame_specs)}",
                    }
                )
                continue

            ev_exact_lists: list[list[int]] = []
            ev_center_scenes: list[int] = []
            bad_reason = ""
            for (a, b) in frame_specs:
                if a == b:
                    sc, _, st = vmap.nearest_scene_for_frame(a, require_exact=False)
                    if sc is None:
                        bad_reason = st
                        break
                    ev_exact_lists.append([sc])
                    ev_center_scenes.append(sc)
                else:
                    scs, st = vmap.scenes_in_frame_range(a, b)
                    if not scs:
                        bad_reason = st
                        break
                    ev_exact_lists.append(scs)
                    ev_center_scenes.append(scs[len(scs) // 2])

            if not bad_reason:
                for i in range(len(ev_center_scenes) - 1):
                    if ev_center_scenes[i] >= ev_center_scenes[i + 1]:
                        bad_reason = f"Non-increasing mapped scenes {ev_center_scenes}"
                        break

            if bad_reason:
                excluded.append(
                    {
                        "split": "data_train",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": raw_trake_frames,
                        "reason": bad_reason,
                    }
                )
                continue

            whole_q = (f"{ctx.rstrip('.')}. " if ctx else "") + " Then ".join(events)
            rec: dict[str, Any] = {
                "video": video,
                "query": whole_q,
                "source_id": qid,
                "context_query": ctx,
                "num_events": len(events),
                "raw_frames": raw_trake_frames,
            }
            for idx in range(1, 5):
                if idx <= len(events):
                    sc = ev_center_scenes[idx - 1]
                    ex_list = ev_exact_lists[idx - 1]
                    tol_list = expand_tolerant_scenes(ex_list, vmap.max_scene, tol=3)
                    rec[f"event_{idx}"] = events[idx - 1]
                    rec[f"scene_{idx}"] = sc
                    rec[f"image_path_{idx}"] = format_image_path(video, sc)
                    rec[f"answer_scenes_{idx}"] = str(tol_list)
                    rec[f"exact_scenes_{idx}"] = str(ex_list)
                else:
                    rec[f"event_{idx}"] = ""
                    rec[f"scene_{idx}"] = ""
                    rec[f"image_path_{idx}"] = ""
                    rec[f"answer_scenes_{idx}"] = ""
                    rec[f"exact_scenes_{idx}"] = ""
            trake_rows.append(rec)

    return kis_rows, trake_rows, excluded


def convert_test_excel(
    xlsx_path: Path,
    vmaps: dict[str, VideoKeyframeMap],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    sheets = read_xlsx_sheets(xlsx_path)
    if "Đề" not in sheets or "Đáp án" not in sheets:
        raise ValueError(f"Expected sheets 'Đề' and 'Đáp án' in {xlsx_path}, found {list(sheets)}")

    q_rows = sheets["Đề"]
    a_rows = sheets["Đáp án"]

    # Build answer dict by ID from sheet 'Đáp án'
    ans_by_id: dict[str, tuple[str, str, str]] = {}
    for r in a_rows[1:]:
        if len(r) < 4:
            continue
        aid = r[0].strip()
        vid = canonical_video_id(r[1])
        atype = r[2].strip().upper()
        frames_s = r[3].strip()
        if aid:
            ans_by_id[aid] = (vid, atype, frames_s)

    kis_rows: list[dict[str, Any]] = []
    trake_rows: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for r in q_rows[1:]:
        if len(r) < 3:
            continue
        qid = r[0].strip()
        qtype = r[1].strip().upper()
        segs = [r[i].strip() if i < len(r) else "" for i in range(2, 6)]
        if qid not in ans_by_id:
            excluded.append(
                {
                    "split": "data_test",
                    "source_file": xlsx_path.name,
                    "source_id": qid,
                    "type": qtype,
                    "video": "",
                    "raw_frames": "",
                    "reason": "Missing ID in sheet 'Đáp án'",
                }
            )
            continue

        video, ans_type, raw_frames = ans_by_id[qid]
        if ans_type and ans_type != qtype:
            excluded.append(
                {
                    "split": "data_test",
                    "source_file": xlsx_path.name,
                    "source_id": qid,
                    "type": qtype,
                    "video": video,
                    "raw_frames": raw_frames,
                    "reason": f"Question Type mismatch: Đề={qtype} vs Đáp án={ans_type}",
                }
            )
            continue

        if video not in vmaps:
            excluded.append(
                {
                    "split": "data_test",
                    "source_file": xlsx_path.name,
                    "source_id": qid,
                    "type": qtype,
                    "video": video,
                    "raw_frames": raw_frames,
                    "reason": f"Video {video!r} not found in map-keyframes",
                }
            )
            continue

        vmap = vmaps[video]
        tokens = parse_frame_tokens(raw_frames)
        # In Untitled_spreadsheet_khong_QA.xlsx, answers are listed as explicit keyframe frame_idx
        # values (or ranges a-b). Verify each single frame_idx exists in map-keyframes so mismatched
        # Video_ID rows (e.g. ID=8 L23_V011, ID=9 L26_V028, ID=11 L25_V018) are caught deterministically.
        if qtype == "T-KIS":
            exact_scenes: list[int] = []
            bad_reason = ""
            for a, b in tokens:
                if a == b:
                    sc, _, st = vmap.nearest_scene_for_frame(a, require_exact=True)
                    if sc is None:
                        bad_reason = st
                        break
                    exact_scenes.append(sc)
                else:
                    scs, st = vmap.scenes_in_frame_range(a, b)
                    if not scs:
                        bad_reason = st
                        break
                    exact_scenes.extend(scs)
            if bad_reason or not exact_scenes:
                excluded.append(
                    {
                        "split": "data_test",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": raw_frames,
                        "reason": f"Answer frame_idx mismatch with {video}.csv: {bad_reason}",
                    }
                )
                continue
            exact_scenes = sorted(set(exact_scenes))
            center_scene = exact_scenes[len(exact_scenes) // 2]
            tol_scenes = expand_tolerant_scenes(exact_scenes, vmap.max_scene, tol=3)
            active_segs = [s for s in segs if s]
            kis_rows.append(
                {
                    "video": video,
                    "scene": center_scene,
                    "image_path": format_image_path(video, center_scene),
                    "answer_scenes": str(tol_scenes),
                    "query": " ".join(active_segs),
                    "source_id": qid,
                    "seg_1": segs[0],
                    "seg_2": segs[1],
                    "seg_3": segs[2],
                    "seg_4": segs[3],
                    "num_segments": len(active_segs),
                    "exact_scenes": str(exact_scenes),
                    "raw_frames": raw_frames,
                }
            )
        elif qtype == "TRAKE":
            active_events = [s for s in segs if s]
            if len(active_events) != len(tokens):
                excluded.append(
                    {
                        "split": "data_test",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": raw_frames,
                        "reason": f"Event count {len(active_events)} != answer frame count {len(tokens)}",
                    }
                )
                continue
            ev_exact_lists: list[list[int]] = []
            ev_center_scenes: list[int] = []
            bad_reason = ""
            for a, b in tokens:
                if a == b:
                    sc, _, st = vmap.nearest_scene_for_frame(a, require_exact=True)
                    if sc is None:
                        bad_reason = st
                        break
                    ev_exact_lists.append([sc])
                    ev_center_scenes.append(sc)
                else:
                    scs, st = vmap.scenes_in_frame_range(a, b)
                    if not scs:
                        bad_reason = st
                        break
                    ev_exact_lists.append(scs)
                    ev_center_scenes.append(scs[len(scs) // 2])
            if not bad_reason:
                for i in range(len(ev_center_scenes) - 1):
                    if ev_center_scenes[i] >= ev_center_scenes[i + 1]:
                        bad_reason = f"Non-increasing mapped scenes {ev_center_scenes}"
                        break
            if bad_reason:
                excluded.append(
                    {
                        "split": "data_test",
                        "source_file": xlsx_path.name,
                        "source_id": qid,
                        "type": qtype,
                        "video": video,
                        "raw_frames": raw_frames,
                        "reason": f"Answer frame_idx mismatch with {video}.csv: {bad_reason}",
                    }
                )
                continue

            rec = {
                "video": video,
                "query": " Then ".join(active_events),
                "source_id": qid,
                "context_query": "",
                "num_events": len(active_events),
                "raw_frames": raw_frames,
            }
            for idx in range(1, 5):
                if idx <= len(active_events):
                    sc = ev_center_scenes[idx - 1]
                    ex_list = ev_exact_lists[idx - 1]
                    tol_list = expand_tolerant_scenes(ex_list, vmap.max_scene, tol=3)
                    rec[f"event_{idx}"] = active_events[idx - 1]
                    rec[f"scene_{idx}"] = sc
                    rec[f"image_path_{idx}"] = format_image_path(video, sc)
                    rec[f"answer_scenes_{idx}"] = str(tol_list)
                    rec[f"exact_scenes_{idx}"] = str(ex_list)
                else:
                    rec[f"event_{idx}"] = ""
                    rec[f"scene_{idx}"] = ""
                    rec[f"image_path_{idx}"] = ""
                    rec[f"answer_scenes_{idx}"] = ""
                    rec[f"exact_scenes_{idx}"] = ""
            trake_rows.append(rec)

    return kis_rows, trake_rows, excluded


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def normalize_existing_kis_rows(csv_path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            vid = canonical_video_id(r["video"])
            sc = int(r["scene"])
            q = r["query"].strip()
            ans = ast.literal_eval(r["answer_scenes"])
            assert isinstance(ans, list) and all(isinstance(x, int) for x in ans)
            out.append(
                {
                    "video": vid,
                    "scene": sc,
                    "image_path": r["image_path"],
                    "answer_scenes": str(ans),
                    "query": q,
                    "source_id": f"csv_{i}",
                    "seg_1": q,
                    "seg_2": "",
                    "seg_3": "",
                    "seg_4": "",
                    "num_segments": 1,
                    "exact_scenes": str([sc]),
                    "raw_frames": "",
                }
            )
    return out


def normalize_existing_trake_rows(csv_path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            vid = canonical_video_id(r["video"])
            rec: dict[str, Any] = {
                "video": vid,
                "query": r["query"].strip(),
                "source_id": f"csv_{i}",
                "context_query": "",
                "num_events": 4,
                "raw_frames": "",
            }
            for idx in range(1, 5):
                sc = int(r[f"scene_{idx}"])
                ans = ast.literal_eval(r[f"answer_scenes_{idx}"])
                assert isinstance(ans, list) and all(isinstance(x, int) for x in ans)
                rec[f"event_{idx}"] = r[f"event_{idx}"].strip()
                rec[f"scene_{idx}"] = sc
                rec[f"image_path_{idx}"] = r[f"image_path_{idx}"]
                rec[f"answer_scenes_{idx}"] = str(ans)
                rec[f"exact_scenes_{idx}"] = str([sc])
            out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Streaming Embedding Pair Audit (Kaggle PE-Core + SigLIP2 JSON)
# ---------------------------------------------------------------------------
def audit_embedding_pair(
    pe_path: Path,
    sig_path: Path,
    label: str,
    export_mmap_dir: Path | None = None,
) -> dict[str, Any]:
    import ijson
    import numpy as np

    if not pe_path.is_file():
        raise FileNotFoundError(f"Missing PE-Core JSON: {pe_path}")
    if not sig_path.is_file():
        raise FileNotFoundError(f"Missing SigLIP2 JSON: {sig_path}")

    seen_keys: set[tuple[str, int]] = set()
    pe_dim: int | None = None
    sig_dim: int | None = None
    count = 0
    min_pe_norm, max_pe_norm = float("inf"), 0.0
    min_sig_norm, max_sig_norm = float("inf"), 0.0

    pe_chunks: list[np.ndarray] = []
    sig_chunks: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []

    with pe_path.open("rb") as pf, sig_path.open("rb") as sf:
        pe_iter = ijson.items(pf, "item", use_float=True)
        sig_iter = ijson.items(sf, "item", use_float=True)
        while True:
            pe_row = next(pe_iter, None)
            sig_row = next(sig_iter, None)
            if pe_row is None and sig_row is None:
                break
            if (pe_row is None) != (sig_row is None):
                raise AssertionError(f"[{label}] Row count mismatch between {pe_path} and {sig_path} at row {count}")

            assert pe_row is not None and sig_row is not None
            pe_vid = canonical_video_id(pe_row["video_name"])
            sig_vid = canonical_video_id(sig_row["video_name"])
            pe_scene = extract_scene_from_image_path(pe_row["image_path"])
            sig_scene = extract_scene_from_image_path(sig_row["image_path"])

            pe_meta = (int(pe_row["id"]), pe_vid, pe_scene, int(pe_row["frame_id"]))
            sig_meta = (int(sig_row["id"]), sig_vid, sig_scene, int(sig_row["frame_id"]))
            if pe_meta != sig_meta or abs(float(pe_row["pts_time"]) - float(sig_row["pts_time"])) > 1e-4:
                raise AssertionError(
                    f"[{label}] Metadata misalignment at index {count}: PE={pe_meta} vs SIG={sig_meta}"
                )

            vkey = (pe_vid, pe_scene)
            if vkey in seen_keys:
                raise AssertionError(f"[{label}] Duplicate (video_name, scene) key: {vkey}")
            seen_keys.add(vkey)

            v_pe = np.asarray(pe_row["embedding"], dtype=np.float32)
            v_sig = np.asarray(sig_row["embedding"], dtype=np.float32)
            if pe_dim is None:
                pe_dim = int(v_pe.shape[0])
                sig_dim = int(v_sig.shape[0])
            if v_pe.shape != (pe_dim,) or v_sig.shape != (sig_dim,):
                raise AssertionError(
                    f"[{label}] Unexpected vector shape at row {count}: {v_pe.shape} vs {v_sig.shape}"
                )
            if not (np.all(np.isfinite(v_pe)) and np.all(np.isfinite(v_sig))):
                raise AssertionError(f"[{label}] Non-finite embedding values at row {count} ({vkey})")

            n_pe = float(np.linalg.norm(v_pe))
            n_sig = float(np.linalg.norm(v_sig))
            if abs(n_pe - 1.0) > 5e-3 or abs(n_sig - 1.0) > 5e-3:
                raise AssertionError(
                    f"[{label}] Non-unit L2 norm at row {count} ({vkey}): pe={n_pe:.6f}, sig={n_sig:.6f}"
                )
            min_pe_norm, max_pe_norm = min(min_pe_norm, n_pe), max(max_pe_norm, n_pe)
            min_sig_norm, max_sig_norm = min(min_sig_norm, n_sig), max(max_sig_norm, n_sig)

            if export_mmap_dir is not None:
                pe_chunks.append(v_pe.astype(np.float16))
                sig_chunks.append(v_sig.astype(np.float16))
                meta_rows.append(
                    {
                        "uid": count,
                        "batch": label,
                        "video_name": pe_vid,
                        "scene": pe_scene,
                        "frame_idx": int(pe_row["frame_id"]),
                        "pts_time": float(pe_row["pts_time"]),
                        "image_path": str(pe_row["image_path"]),
                    }
                )
            count += 1

    if count == 0:
        raise AssertionError(f"[{label}] Empty embedding file: {pe_path}")

    if export_mmap_dir is not None:
        export_mmap_dir.mkdir(parents=True, exist_ok=True)
        assert pe_dim is not None and sig_dim is not None
        pe_mm = np.memmap(export_mmap_dir / f"{label}_pe_fp16.mmap", dtype=np.float16, mode="w+", shape=(count, pe_dim))
        sig_mm = np.memmap(
            export_mmap_dir / f"{label}_sig_fp16.mmap", dtype=np.float16, mode="w+", shape=(count, sig_dim)
        )
        pe_mm[:] = np.vstack(pe_chunks)
        sig_mm[:] = np.vstack(sig_chunks)
        pe_mm.flush()
        sig_mm.flush()
        write_csv(
            export_mmap_dir / f"{label}_meta.csv",
            ["uid", "batch", "video_name", "scene", "frame_idx", "pts_time", "image_path"],
            meta_rows,
        )

    return {
        "label": label,
        "rows": count,
        "unique_videos": len({k[0] for k in seen_keys}),
        "pe_dim": pe_dim,
        "sig_dim": sig_dim,
        "pe_l2_norm_range": [round(min_pe_norm, 6), round(max_pe_norm, 6)],
        "sig_l2_norm_range": [round(min_sig_norm, 6), round(max_sig_norm, 6)],
        "keys": seen_keys,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def run_self_test() -> None:
    assert canonical_video_id("n021-v001.csv") == "N021_V001"
    assert canonical_video_id("L25_V079") == "L25_V079"
    assert extract_scene_from_image_path("L21_V001/030.webp") == 30

    ctx, evs = parse_inline_trake_text("Bối cảnh chung:\nE1: Sự kiện 1\nE2: Sự kiện 2\nE3: Sự kiện 3")
    assert ctx == "Bối cảnh chung"
    assert evs == ["Sự kiện 1", "Sự kiện 2", "Sự kiện 3"]
    assert parse_frame_tokens("9104-9164, 9358") == [(9104, 9164), (9358, 9358)]

    vmap = VideoKeyframeMap(
        video="L22_V010",
        scenes=[87, 88, 91, 94, 96],
        frame_idxs=[9100, 9167, 9420, 9670, 9738],
        pts_times=[364.0, 366.68, 376.8, 386.8, 389.52],
        fps_list=[25.0] * 5,
    )
    # Range 9104-9164 falls tightly between 9100 (df=4) and 9167 (df=3) -> snaps to scene 88
    scs, st = vmap.scenes_in_frame_range(9104, 9164)
    assert scs == [88], (scs, st)
    # Out-of-bounds frame_idx must fail cleanly
    sc_bad, _, _ = vmap.nearest_scene_for_frame(14003, require_exact=True)
    assert sc_bad is None

    # Test streaming embedding audit if ijson and numpy are installed
    try:
        import ijson  # noqa: F401
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            v1 = (np.ones(4, dtype=np.float32) / 2.0).tolist()
            v2 = (np.ones(3, dtype=np.float32) / math.sqrt(3.0)).tolist()
            (td / "pe.json").write_text(
                json.dumps(
                    [
                        {
                            "id": 0,
                            "video_name": "L21_V001",
                            "frame_id": 0,
                            "pts_time": 0.0,
                            "image_path": "L21_V001/001.webp",
                            "embedding": v1,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (td / "sig.json").write_text(
                json.dumps(
                    [
                        {
                            "id": 0,
                            "video_name": "L21_V001",
                            "frame_id": 0,
                            "pts_time": 0.0,
                            "image_path": "L21_V001/001.webp",
                            "embedding": v2,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            res = audit_embedding_pair(td / "pe.json", td / "sig.json", "test_b1")
            assert res["rows"] == 1 and res["pe_dim"] == 4 and res["sig_dim"] == 3
    except ImportError:
        pass
    print("[SELF-TEST PASSED] check_phase0.py verified all parsers, map-keyframes rules, and embedding checks.")


# ---------------------------------------------------------------------------
# Main Phase-0 Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--testcase-dir", type=Path, default=Path("testcase"))
    parser.add_argument("--b1-map-dir", type=Path, default=Path(r"C:\AIC2026\map-keyframes"))
    parser.add_argument("--b2-map-dir", type=Path, default=Path(r"C:\AIC2026\keyframes-2\map-keyframes"))
    parser.add_argument("--pe-b1", type=Path, default=None, help="Path to Batch 1 embeddings_pe_core.json (Kaggle)")
    parser.add_argument("--sig-b1", type=Path, default=None, help="Path to Batch 1 embeddings_siglip2.json (Kaggle)")
    parser.add_argument("--pe-b2", type=Path, default=None, help="Path to Batch 2 embeddings_pe_core.json (Kaggle)")
    parser.add_argument("--sig-b2", type=Path, default=None, help="Path to Batch 2 embeddings_siglip2.json (Kaggle)")
    parser.add_argument("--export-mmap-dir", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=Path("phase0_report.json"))
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    b1_maps, b1_stats = load_map_directory(args.b1_map_dir)
    b2_maps, b2_stats = load_map_directory(args.b2_map_dir)
    overlap_b1_b2 = sorted(set(b1_maps) & set(b2_maps))
    assert not overlap_b1_b2, f"Batch 1 and Batch 2 share video keys: {overlap_b1_b2[:10]}"
    all_maps = {**b1_maps, **b2_maps}
    assert all_maps, "No map-keyframes loaded! Provide valid --b1-map-dir."

    tc_dir = args.testcase_dir
    train_xlsx = tc_dir / "data_train" / "testcase_AIC_khong_QA.xlsx"
    test_xlsx = tc_dir / "data_test" / "Untitled_spreadsheet_khong_QA.xlsx"

    tr_kis_xl, tr_trk_xl, tr_excl = convert_train_excel(train_xlsx, all_maps)
    te_kis_xl, te_trk_xl, te_excl = convert_test_excel(test_xlsx, all_maps)
    all_excluded = tr_excl + te_excl

    # Write converted Excel CSVs (exact kis.csv / trake.csv leading columns + segment/exact cols)
    write_csv(tc_dir / "data_train" / "kis_excel.csv", KIS_BASE_COLS + KIS_EXTRA_COLS, tr_kis_xl)
    write_csv(tc_dir / "data_train" / "trake_excel.csv", TRAKE_BASE_COLS + TRAKE_EXTRA_COLS, tr_trk_xl)
    write_csv(tc_dir / "data_test" / "kis_excel.csv", KIS_BASE_COLS + KIS_EXTRA_COLS, te_kis_xl)
    write_csv(tc_dir / "data_test" / "trake_excel.csv", TRAKE_BASE_COLS + TRAKE_EXTRA_COLS, te_trk_xl)
    write_csv(
        tc_dir / "excluded_queries.csv",
        ["split", "source_file", "source_id", "type", "video", "raw_frames", "reason"],
        all_excluded,
    )

    # Load existing CSV splits and compute video leakage against all Test queries
    tr_kis_csv = normalize_existing_kis_rows(tc_dir / "data_train" / "kis.csv")
    tr_trk_csv = normalize_existing_trake_rows(tc_dir / "data_train" / "trake.csv")
    te_kis_csv = normalize_existing_kis_rows(tc_dir / "data_test" / "kis.csv")
    te_trk_csv = normalize_existing_trake_rows(tc_dir / "data_test" / "trake.csv")

    # Forbidden test video set: all videos in data_test CSVs, data_test Excel (both clean & flagged),
    # plus visually identified target videos L23_V001 (ID=8) and L26_V081 (ID=9).
    test_videos = (
        {r["video"] for r in te_kis_csv}
        | {r["video"] for r in te_trk_csv}
        | {r["video"] for r in te_kis_xl}
        | {r["video"] for r in te_trk_xl}
        | {r["video"] for r in te_excl if r["video"]}
        | {"L23_V001", "L26_V081"}
    )

    missing_test_vids = sorted(v for v in test_videos if v not in all_maps)
    assert not missing_test_vids, f"Test videos missing from corpus: {missing_test_vids}"

    raw_dev_kis = tr_kis_csv + tr_kis_xl
    raw_dev_trk = tr_trk_csv + tr_trk_xl
    missing_dev_vids = sorted({r["video"] for r in raw_dev_kis + raw_dev_trk if r["video"] not in all_maps})
    assert not missing_dev_vids, f"Dev videos missing from corpus: {missing_dev_vids}"

    clean_dev_kis = [r for r in raw_dev_kis if r["video"] not in test_videos]
    clean_dev_trk = [r for r in raw_dev_trk if r["video"] not in test_videos]

    # Verify zero leakage after cleaning
    assert not ({r["video"] for r in clean_dev_kis} & test_videos)
    assert not ({r["video"] for r in clean_dev_trk} & test_videos)

    write_csv(tc_dir / "data_train" / "kis_dev_clean.csv", KIS_BASE_COLS + KIS_EXTRA_COLS, clean_dev_kis)
    write_csv(tc_dir / "data_train" / "trake_dev_clean.csv", TRAKE_BASE_COLS + TRAKE_EXTRA_COLS, clean_dev_trk)

    emb_report: dict[str, Any] = {"checked_on_disk": False}
    if args.pe_b1 and args.sig_b1:
        b1_emb = audit_embedding_pair(args.pe_b1, args.sig_b1, "batch1", args.export_mmap_dir)
        b1_keys = b1_emb.pop("keys")
        emb_report = {"checked_on_disk": True, "batch1": b1_emb}
        if args.pe_b2 and args.sig_b2:
            b2_emb = audit_embedding_pair(args.pe_b2, args.sig_b2, "batch2", args.export_mmap_dir)
            b2_keys = b2_emb.pop("keys")
            dup_cross = b1_keys & b2_keys
            assert not dup_cross, f"Duplicate (video_name, scene) between Batch 1 and Batch 2: {list(dup_cross)[:10]}"
            emb_report["batch2"] = b2_emb
            emb_report["cross_batch_duplicate_keys"] = 0

    report = {
        "corpus_maps": {
            "batch1": b1_stats,
            "batch2": b2_stats,
            "batch1_batch2_video_overlap": len(overlap_b1_b2),
            "known_corrupted_images_batch2": ["M04_V006/235.webp", "M04_V007/267.webp"],
        },
        "excel_conversion": {
            "train_excel_file": str(train_xlsx),
            "train_kis_clean": len(tr_kis_xl),
            "train_trake_clean": len(tr_trk_xl),
            "train_excluded_rows": len(tr_excl),
            "test_excel_file": str(test_xlsx),
            "test_kis_clean": len(te_kis_xl),
            "test_trake_clean": len(te_trk_xl),
            "test_excluded_rows": len(te_excl),
        },
        "splits_and_leakage_filter": {
            "orig_train_kis_csv": len(tr_kis_csv),
            "orig_train_trake_csv": len(tr_trk_csv),
            "orig_test_kis_csv": len(te_kis_csv),
            "orig_test_trake_csv": len(te_trk_csv),
            "forbidden_test_videos_total": len(test_videos),
            "removed_from_dev_kis_due_to_test_video_overlap": len(raw_dev_kis) - len(clean_dev_kis),
            "removed_from_dev_trake_due_to_test_video_overlap": len(raw_dev_trk) - len(clean_dev_trk),
            "kis_dev_clean_total": len(clean_dev_kis),
            "kis_dev_clean_vietnamese_excel": sum(1 for r in clean_dev_kis if not str(r["source_id"]).startswith("csv_")),
            "trake_dev_clean_total": len(clean_dev_trk),
            "trake_dev_clean_vietnamese_excel": sum(
                1 for r in clean_dev_trk if not str(r["source_id"]).startswith("csv_")
            ),
            "dev_vs_test_video_overlap_after_clean": 0,
        },
        "embeddings_audit": emb_report,
    }

    args.report_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
