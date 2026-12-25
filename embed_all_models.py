"""
embed_all_models.py — Standalone High-Speed 512-d ArcFace Embedding Builder

Computes YuNet + 512-d ArcFace ResNet-50 embeddings for all performers in
`pornstars_db.json` and saves them to `pornstars_db_embeddings.npz`.

Usage:
  python embed_all_models.py --workers 16
  python embed_all_models.py --rebuild --workers 16
  python embed_all_models.py --multi-template --workers 16
  python embed_all_models.py --stats
"""

from __future__ import annotations

import argparse
import concurrent.futures
import glob
import io
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import imagehash
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None

from face_engine import EMBEDDING_DIM, FaceEngine, get_face_engine
from pornstar_db import (
    DEFAULT_DB_PATH,
    HAS_FACE_ENGINE,
    HAS_VISION,
    UA,
    _norm_name,
    load_db,
    load_embeddings,
    save_db,
    save_embeddings,
)

_TLS = threading.local()


def print_stats(db_path: Path = DEFAULT_DB_PATH) -> None:
    db = load_db(db_path)
    performers = db.get("performers") or []
    with_img = sum(1 for p in performers if p.get("image") or p.get("face"))
    with_face = sum(1 for p in performers if p.get("face"))
    with_hash = sum(1 for p in performers if p.get("phash") or p.get("dhash"))
    emb_names, emb_mat = load_embeddings(db_path)
    unique_emb = len({_norm_name(n) for n in emb_names})
    dim = int(emb_mat.shape[1]) if emb_mat is not None and emb_mat.ndim == 2 else 0
    print(
        f"DB: {db_path}\n"
        f"  total performers : {len(performers)}\n"
        f"  with images      : {with_img} (face crops: {with_face})\n"
        f"  with hashes      : {with_hash}\n"
        f"  with embeddings  : {unique_emb} ({len(emb_names)} vectors, {dim}-d)\n"
        f"  vision_ready     : {HAS_VISION} | face_engine_ready: {HAS_FACE_ENGINE}",
        flush=True,
    )


def _get_thread_session():
    if cffi_requests is None:
        return None
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = cffi_requests.Session(impersonate="chrome")
        _TLS.session = sess
    return sess


def _get_thread_engine() -> FaceEngine:
    eng = getattr(_TLS, "engine", None)
    if eng is None:
        eng = FaceEngine()
        eng._ensure_loaded()
        _TLS.engine = eng
    return eng


def _fast_download(url: str, timeout: int = 12) -> bytes:
    sess = _get_thread_session()
    if sess is not None:
        r = sess.get(url, timeout=timeout)
        r.raise_for_status()
        return r.content
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _process_one(p: dict[str, Any], multi_template: bool, compute_hashes: bool) -> dict[str, Any]:
    name = str(p.get("name") or "")
    urls: list[str] = []
    if multi_template:
        for k in ("face", "image"):
            u = str(p.get(k) or "").strip()
            if u and u not in urls:
                urls.append(u)
    else:
        u = str(p.get("face") or p.get("image") or "").strip()
        if u:
            urls.append(u)

    engine = _get_thread_engine()
    embs: list[np.ndarray] = []
    ph = str(p.get("phash") or "")
    dh = str(p.get("dhash") or "")

    for img_url in urls:
        try:
            raw = _fast_download(img_url, timeout=12)
            pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
            if compute_hashes and not (ph and dh):
                ph = str(imagehash.phash(pil_img))
                dh = str(imagehash.dhash(pil_img))
            emb = engine.extract_primary_embedding_pil(pil_img)
            if emb is None:
                # Fallback retry with slightly lower detection threshold for angled portraits
                relaxed = FaceEngine(score_threshold=0.45)
                emb = relaxed.extract_primary_embedding_pil(pil_img)
            if emb is not None:
                embs.append(emb)
        except Exception:
            continue

    if len(embs) >= 2:
        mean_emb = np.mean(np.stack(embs, axis=0), axis=0).astype(np.float32)
        norm = float(np.linalg.norm(mean_emb))
        if norm > 1e-12:
            embs.append(mean_emb / norm)

    return {"name": name, "embs": embs, "phash": ph, "dhash": dh}


def merge_shard_files(pattern: str, out_npz: Path) -> int:
    """Merge multiple shard .npz files into one combined embeddings .npz file."""
    files = sorted(glob.glob(pattern, recursive=True))
    if not files:
        print(f"ERROR: No shard files matched pattern: {pattern}", file=sys.stderr)
        return 0
    all_names: list[str] = []
    all_mats: list[np.ndarray] = []
    for fp in files:
        try:
            data = np.load(fp, allow_pickle=False)
            names = [str(x) for x in data["names"].tolist()]
            mat = np.asarray(data["embeddings"], dtype=np.float32)
            if len(names) > 0 and mat.ndim == 2 and mat.shape[0] == len(names):
                all_names.extend(names)
                all_mats.append(mat)
                print(f"  + Loaded {Path(fp).name}: {len(names)} vectors ({mat.shape[1]}-d)", flush=True)
        except Exception as exc:
            print(f"  [warn] Skipped {fp}: {exc}", flush=True)

    merged_mat = np.concatenate(all_mats, axis=0) if all_mats else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_npz.with_name(out_npz.name + ".tmp.npz")
    np.savez_compressed(tmp, names=np.array(all_names, dtype=object).astype(str), embeddings=merged_mat)
    os.replace(tmp, out_npz)
    unique_cnt = len({_norm_name(n) for n in all_names})
    print(
        f"Merged {len(files)} shard(s) -> {out_npz} "
        f"({unique_cnt} unique performers, {len(all_names)} vectors, {merged_mat.shape[1]}-d)",
        flush=True,
    )
    return len(all_names)


def fast_embed_all(
    db_path: Path = DEFAULT_DB_PATH,
    workers: int = 16,
    limit: int = 0,
    checkpoint: int = 100,
    multi_template: bool = False,
    compute_hashes: bool = True,
    rebuild: bool = False,
    shard_index: int = 0,
    num_shards: int = 1,
    output_npz: Path | None = None,
) -> int:
    get_face_engine()._ensure_loaded()

    db = load_db(db_path)
    performers = db.get("performers") or []
    by_norm = {_norm_name(str(p.get("name") or "")): p for p in performers}

    is_sharded = num_shards > 1 or output_npz is not None
    if rebuild or is_sharded:
        existing_names: list[str] = []
        existing_vecs: list[np.ndarray] = []
    else:
        existing_names, existing_mat = load_embeddings(db_path)
        if len(existing_names) and existing_mat.shape[1] != EMBEDDING_DIM:
            print(
                f"Detected old {existing_mat.shape[1]}-d embeddings; upgrading automatically to {EMBEDDING_DIM}-d ArcFace...",
                flush=True,
            )
            existing_names = []
            existing_vecs = []
            rebuild = True
        else:
            existing_vecs = [existing_mat[i] for i in range(len(existing_names))] if len(existing_names) else []

    embedded_set = {_norm_name(n) for n in existing_names}
    targets = [
        p for p in performers
        if (p.get("face") or p.get("image"))
        and (rebuild or is_sharded or _norm_name(str(p.get("name") or "")) not in embedded_set)
    ]
    if num_shards > 1:
        targets = targets[shard_index::num_shards]
    if limit > 0:
        targets = targets[:limit]

    if not targets:
        print("All performers with images are already embedded.", flush=True)
        return 0

    t0 = time.monotonic()
    shard_label = f", shard {shard_index}/{num_shards}" if num_shards > 1 else ""
    print(
        f"Embedding {len(targets)} performer(s) with {workers} workers "
        f"({EMBEDDING_DIM}-d ArcFace, mode={'multi-template' if multi_template else 'fast-face'}{shard_label})...",
        flush=True,
    )

    new_names = list(existing_names)
    new_vecs = list(existing_vecs)
    done = 0
    no_face = 0
    processed = 0

    def _save_now() -> None:
        mat = np.stack(new_vecs, axis=0) if new_vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        if output_npz is not None:
            output_npz.parent.mkdir(parents=True, exist_ok=True)
            tmp = output_npz.with_name(output_npz.name + ".tmp.npz")
            np.savez_compressed(tmp, names=np.array(new_names, dtype=object).astype(str), embeddings=mat)
            os.replace(tmp, output_npz)
        else:
            save_embeddings(new_names, mat, db_path)
            if compute_hashes:
                save_db(db, db_path)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [
                pool.submit(_process_one, p, multi_template, compute_hashes)
                for p in targets
            ]
            for fut in concurrent.futures.as_completed(futures):
                res = fut.result()
                processed += 1
                nm = res["name"]
                embs = res["embs"]
                if res["phash"] and res["dhash"]:
                    rec = by_norm.get(_norm_name(nm))
                    if rec is not None:
                        rec["phash"] = res["phash"]
                        rec["dhash"] = res["dhash"]

                if embs:
                    for e in embs:
                        new_names.append(nm)
                        new_vecs.append(e)
                    done += 1
                else:
                    no_face += 1

                if processed % 25 == 0 or processed == len(targets):
                    elapsed = max(0.01, time.monotonic() - t0)
                    rate = processed / elapsed
                    eta = (len(targets) - processed) / max(0.01, rate)
                    print(
                        f"  [{processed}/{len(targets)}] embedded={done} no_face={no_face} | "
                        f"{rate:.1f} img/s | ETA {eta:.0f}s",
                        flush=True,
                    )

                if checkpoint > 0 and processed % checkpoint == 0:
                    _save_now()
    except KeyboardInterrupt:
        print(f"\n[interrupted] Saving {done} embedded performers...", flush=True)
    finally:
        _save_now()
        elapsed = time.monotonic() - t0
        print(
            f"Done in {elapsed:.1f}s: embedded {done}/{processed} (no_face={no_face}), "
            f"total {len(new_names)} vectors.",
            flush=True,
        )

    return done


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone 512-d ArcFace embedding builder")
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to pornstars_db.json")
    ap.add_argument("--stats", action="store_true", help="Show DB & embedding stats and exit")
    ap.add_argument("--workers", type=int, default=16, help="Parallel threads (default 16)")
    ap.add_argument("--limit", type=int, default=0, help="Max performers to embed (0 = all)")
    ap.add_argument("--checkpoint", type=int, default=100, help="Save every N performers (default 100)")
    ap.add_argument("--multi-template", action="store_true", help="Embed both face + image URLs")
    ap.add_argument("--no-hashes", action="store_true", help="Skip computing pHash/dHash")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild all embeddings from scratch")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based shard index for parallel CI runs")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards for parallel CI runs")
    ap.add_argument("--output-npz", default="", help="Custom output .npz path (used for shards or merging)")
    ap.add_argument("--merge-shards", default="", help="Glob pattern of shard .npz files to merge (e.g. 'shards/**/shard_*.npz')")
    args = ap.parse_args()

    db_path = Path(args.db)
    if args.stats:
        print_stats(db_path)
        return 0

    if args.merge_shards:
        out_p = Path(args.output_npz) if args.output_npz else db_path.with_name(db_path.stem + "_embeddings.npz")
        merge_shard_files(args.merge_shards, out_p)
        return 0

    fast_embed_all(
        db_path=db_path,
        workers=args.workers,
        limit=args.limit,
        checkpoint=args.checkpoint,
        multi_template=args.multi_template,
        compute_hashes=not args.no_hashes,
        rebuild=args.rebuild,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        output_npz=Path(args.output_npz) if args.output_npz else None,
    )
    if not args.output_npz:
        print_stats(db_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
