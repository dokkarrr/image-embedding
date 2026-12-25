"""
iafd_embed.py — Sharded IAFD Sitemap Scraper, Visible-Face 512-d ArcFace Embedder & DB Merger

Usage:
  1. --embed-shard : Fetches 1/N slice of an IAFD person sitemap (e.g. sitemap_person_0.xml),
                     skips performers already in base DB/embeddings, embeds ONLY visible faces (det >= 0.78)
  2. --merge       : Merges all shards into base pornstars_db.json + pornstars_db_embeddings.npz
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import glob
import html
import io
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from curl_cffi import requests as cffi_requests
from face_engine import EMBEDDING_DIM, FaceEngine, get_face_engine

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_H1_RE = re.compile(r"<h1[^>]*>(.*?)</h1>", re.I | re.S)
_HEADSHOT_RE = re.compile(r'<img[^>]+src="([^"]*graphics/headshots/[^"]+)"', re.I)
_TLS = threading.local()


def _norm_name(s: str) -> str:
    return " ".join(_TOKEN_RE.findall((s or "").lower()))


def _clean_name(s: str) -> str:
    s = re.sub(r"<[^>]+>", "", s or "")
    return re.sub(r"\s+", " ", html.unescape(s).strip())


def _get_session():
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = cffi_requests.Session(impersonate="chrome")
        _TLS.sess = sess
    return sess


def _get_engine() -> FaceEngine:
    eng = getattr(_TLS, "eng", None)
    if eng is None:
        eng = FaceEngine(score_threshold=0.78)
        eng._ensure_loaded()
        _TLS.eng = eng
    return eng


def _fetch(url: str, timeout: int = 20, retries: int = 3) -> bytes:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def _load_existing_norms(db_path: Path, base_npz: Path) -> set[str]:
    norms: set[str] = set()
    if db_path.exists():
        db = json.loads(db_path.read_text(encoding="utf-8"))
        for p in db.get("performers") or []:
            nm = _norm_name(str(p.get("name") or ""))
            if nm:
                norms.add(nm)
            for al in p.get("aliases") or []:
                an = _norm_name(str(al))
                if an:
                    norms.add(an)
    if base_npz.exists():
        bdata = np.load(base_npz, allow_pickle=False)
        for nm in bdata["names"].tolist():
            nn = _norm_name(str(nm))
            if nn:
                norms.add(nn)
    return norms


def _process_person_url(url: str, existing_norms: set[str], delay: float) -> dict[str, Any]:
    if delay > 0:
        time.sleep(delay)
    try:
        raw_html = _fetch(url, timeout=20, retries=3).decode("utf-8", errors="replace")
    except Exception:
        return {"status": "fetch_err"}

    hm = _H1_RE.search(raw_html)
    if not hm:
        return {"status": "no_name"}
    name = _clean_name(hm.group(1))
    norm = _norm_name(name)
    if not norm or len(norm) < 3:
        return {"status": "no_name"}
    if norm in existing_norms:
        return {"status": "exists"}

    im = _HEADSHOT_RE.search(raw_html)
    if not im:
        return {"status": "no_headshot"}
    img_url = html.unescape(im.group(1)).strip()
    if img_url.startswith("/"):
        img_url = "https://www.iafd.com" + img_url
    low_u = img_url.lower()
    if any(k in low_u for k in ("nophoto", "no_photo", "blank", "placeholder", "thumbs/th_iafd_ad")):
        return {"status": "no_headshot"}

    # Infer gender from headshot filename pattern (_m_ / _f_) or page text
    gender = ""
    if "_m_" in low_u or "/gender=m" in raw_html.lower():
        gender = "Male"
    elif "_f_" in low_u or "/gender=f" in raw_html.lower():
        gender = "Female"

    try:
        raw_img = _fetch(img_url, timeout=15, retries=2)
        pil_img = Image.open(io.BytesIO(raw_img)).convert("RGB")
        faces = _get_engine().detect_and_embed_pil(
            pil_img,
            min_face_size=28,
            min_sharpness=15.0,
            max_faces=1,
            use_flip_tta=True,
        )
        if not faces or float(faces[0]["det_score"]) < 0.78:
            return {"status": "no_face"}
        return {
            "status": "ok",
            "name": name,
            "gender": gender,
            "image": img_url,
            "emb": faces[0]["embedding"],
            "quality": float(faces[0]["quality"]),
        }
    except Exception:
        return {"status": "no_face"}


def embed_shard(
    sitemap_url: str,
    db_path: Path,
    base_npz: Path,
    shard_index: int,
    num_shards: int,
    workers: int,
    delay: float,
    out_prefix: Path,
) -> int:
    get_face_engine()._ensure_loaded()
    existing_norms = _load_existing_norms(db_path, base_npz)
    print(f"Loaded {len(existing_norms)} existing DB/embedding names to skip.", flush=True)

    sm_xml = _fetch(sitemap_url, timeout=30, retries=4).decode("utf-8", errors="replace")
    all_urls = re.findall(r"<loc>(.*?)</loc>", sm_xml)
    targets = all_urls[shard_index::num_shards]
    print(
        f"Shard {shard_index}/{num_shards}: processing {len(targets)}/{len(all_urls)} IAFD URLs "
        f"from {sitemap_url} (workers={workers}, delay={delay}s)...",
        flush=True,
    )

    t0 = time.monotonic()
    names: list[str] = []
    vecs: list[np.ndarray] = []
    meta_out: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    processed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_process_person_url, u, existing_norms, delay) for u in targets]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            processed += 1
            st = res["status"]
            counts[st] = counts.get(st, 0) + 1
            if st == "ok":
                names.append(res["name"])
                vecs.append(res["emb"])
                meta_out.append({
                    "name": res["name"],
                    "gender": res["gender"],
                    "image": res["image"],
                    "quality": round(res["quality"], 4),
                })

            if processed % 50 == 0 or processed == len(targets):
                elapsed = max(0.01, time.monotonic() - t0)
                rate = processed / elapsed
                eta = (len(targets) - processed) / max(0.01, rate)
                print(
                    f"  [{processed}/{len(targets)}] ok={len(names)} stats={counts} | {rate:.2f}/s | ETA {eta:.0f}s",
                    flush=True,
                )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(str(out_prefix) + ".npz")
    meta_path = Path(str(out_prefix) + "_meta.json")

    mat = np.stack(vecs, axis=0).astype(np.float32) if vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    np.savez_compressed(npz_path, names=np.array(names, dtype=object).astype(str), embeddings=mat)
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    print(f"Shard {shard_index} complete in {time.monotonic()-t0:.1f}s: {len(names)} new visible-face models", flush=True)
    return len(names)


def _save_db(performers: list[dict[str, Any]], db_path: Path) -> None:
    performers = sorted(performers, key=lambda p: str(p.get("name") or "").lower())
    out = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "count": len(performers),
        "with_images": sum(1 for p in performers if p.get("image") or p.get("face")),
        "with_hashes": sum(1 for p in performers if p.get("phash") or p.get("dhash")),
    }
    tmp = db_path.with_suffix(".tmp")
    lines = [json.dumps(p, ensure_ascii=False) for p in performers]
    header = (
        "{\n"
        f'  "updated_at": {json.dumps(out["updated_at"])},\n'
        f'  "count": {out["count"]},\n'
        f'  "with_images": {out["with_images"]},\n'
        f'  "with_hashes": {out["with_hashes"]},\n'
        '  "performers": [\n'
    )
    body = ",\n".join("    " + ln for ln in lines)
    tmp.write_text(header + body + "\n  ]\n}\n", encoding="utf-8")
    os.replace(tmp, db_path)


def merge_shards(db_path: Path, base_npz: Path, shards_glob: str, out_db: Path, out_npz: Path) -> int:
    db = json.loads(db_path.read_text(encoding="utf-8"))
    performers: list[dict[str, Any]] = db.get("performers") or []
    by_norm: dict[str, dict[str, Any]] = {_norm_name(str(p.get("name") or "")): p for p in performers}

    new_names: list[str] = []
    new_vecs: list[np.ndarray] = []
    if base_npz.exists():
        bdata = np.load(base_npz, allow_pickle=False)
        bnames = [str(x) for x in bdata["names"].tolist()]
        bmat = np.asarray(bdata["embeddings"], dtype=np.float32)
        if bmat.ndim == 2 and bmat.shape[1] == EMBEDDING_DIM:
            new_names.extend(bnames)
            new_vecs.extend(bmat[i] for i in range(len(bnames)))
            print(f"Loaded base embeddings: {len(bnames)} vectors ({EMBEDDING_DIM}-d)", flush=True)

    embedded_norms = {_norm_name(n) for n in new_names}
    added = 0

    for fp in sorted(glob.glob(shards_glob, recursive=True)):
        p = Path(fp)
        meta_p = p.with_name(p.stem + "_meta.json")
        meta_map: dict[str, dict[str, Any]] = {}
        if meta_p.exists():
            for m in json.loads(meta_p.read_text(encoding="utf-8")):
                meta_map[_norm_name(m["name"])] = m

        data = np.load(p, allow_pickle=False)
        snames = [str(x) for x in data["names"].tolist()]
        smat = np.asarray(data["embeddings"], dtype=np.float32)
        if smat.ndim != 2 or len(snames) == 0:
            continue

        for i, nm in enumerate(snames):
            norm = _norm_name(nm)
            if not norm or norm in by_norm or norm in embedded_norms:
                continue
            m_info = meta_map.get(norm, {})
            rec = {
                "name": nm,
                "aliases": [],
                "gender": str(m_info.get("gender") or ""),
                "image": str(m_info.get("image") or ""),
                "face": "",
                "phash": "",
                "dhash": "",
                "tpdb_id": "",
            }
            performers.append(rec)
            by_norm[norm] = rec
            embedded_norms.add(norm)
            new_names.append(nm)
            new_vecs.append(smat[i])
            added += 1

    out_db.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    _save_db(performers, out_db)

    mat_out = np.stack(new_vecs, axis=0).astype(np.float32) if new_vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    tmp_npz = out_npz.with_name(out_npz.name + ".tmp.npz")
    np.savez_compressed(tmp_npz, names=np.array(new_names, dtype=object).astype(str), embeddings=mat_out)
    os.replace(tmp_npz, out_npz)

    unique_emb = len({_norm_name(n) for n in new_names})
    print("\n=== IAFD MERGE COMPLETE ===")
    print(f"  New visible-face IAFD models added : {added}")
    print(f"  Total DB performers                : {len(performers)}")
    print(f"  Total embedded performers          : {unique_emb} ({len(new_names)} vectors, {EMBEDDING_DIM}-d)")
    return len(new_names)


def main() -> int:
    ap = argparse.ArgumentParser(description="IAFD sharded sitemap embedder (visible faces only, skip existing)")
    ap.add_argument("--embed-shard", action="store_true")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--sitemap-url", default="https://www.iafd.com/sitemap_person_0.xml")
    ap.add_argument("--db", default="base_db.json")
    ap.add_argument("--base-npz", default="base_embeddings.npz")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--delay", type=float, default=0.35)
    ap.add_argument("--out-prefix", default="iafd_shard_0")
    ap.add_argument("--shards-glob", default="shards/**/iafd_shard_*.npz")
    ap.add_argument("--out-db", default="pornstars_db.json")
    ap.add_argument("--out-npz", default="pornstars_db_embeddings.npz")
    args = ap.parse_args()

    if args.embed_shard:
        embed_shard(
            sitemap_url=args.sitemap_url,
            db_path=Path(args.db),
            base_npz=Path(args.base_npz),
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            workers=args.workers,
            delay=args.delay,
            out_prefix=Path(args.out_prefix),
        )
        return 0
    if args.merge:
        merge_shards(Path(args.db), Path(args.base_npz), args.shards_glob, Path(args.out_db), Path(args.out_npz))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
