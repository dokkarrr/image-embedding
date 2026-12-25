"""
analvids_embed.py — Sharded Scraper, 512-d ArcFace Embedder & DB Merger for AnalVids

Stages:
  1. --scrape       : Scrapes all Female, Male, Trans (tx), and Gay models from analvids.com
  2. --embed-shard  : Embeds shard N/M in parallel using YuNet + 512-d ArcFace (face_engine.py)
  3. --merge        : Merges all shards into existing pornstars_db.json + pornstars_db_embeddings.npz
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

CATEGORIES: list[tuple[str, str]] = [
    ("Female", "https://www.analvids.com/models"),
    ("Male", "https://www.analvids.com/models/sex/male/sort/popularity"),
    ("Trans", "https://www.analvids.com/models/sex/tx/sort/popularity"),
    ("Gay", "https://www.analvids.com/models/sex/gay/sort/popularity"),
]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CARD_RE = re.compile(
    r'<div class="model-top">\s*<a[^>]+>\s*<img\s+src="([^"]+)"[^>]*>.*?'
    r'<div class="model-top__name"[^>]*>([^<]+)</div>',
    re.I | re.S,
)
_TLS = threading.local()


def _norm_name(s: str) -> str:
    return " ".join(_TOKEN_RE.findall((s or "").lower()))


def _get_session():
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = cffi_requests.Session(impersonate="chrome")
        _TLS.sess = sess
    return sess


def _fetch(url: str, timeout: int = 20, retries: int = 4) -> bytes:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def _get_engine(thresh: float = 0.78) -> FaceEngine:
    key = f"eng_{thresh}"
    eng = getattr(_TLS, key, None)
    if eng is None:
        eng = FaceEngine(score_threshold=thresh)
        eng._ensure_loaded()
        setattr(_TLS, key, eng)
    return eng


def _parse_cards(raw_html: str, gender: str) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for img_u, nm in _CARD_RE.findall(raw_html):
        img_url = html.unescape(img_u).strip()
        name = re.sub(r"\s+", " ", html.unescape(nm).strip())
        if not name or not img_url.startswith("http"):
            continue
        if "/assets/img/" in img_url or "no-photo" in img_url.lower() or "placeholder" in img_url.lower():
            continue
        items.append({"name": name, "gender": gender, "image": img_url})
    return items


def scrape_all(out_path: Path, workers: int = 16) -> int:
    t0 = time.monotonic()
    tasks: list[tuple[str, str, int]] = []
    first_pages: dict[tuple[str, int], list[dict[str, str]]] = {}

    for gender, base_url in CATEGORIES:
        u1 = f"{base_url}/page/1/"
        raw1 = _fetch(u1, timeout=25, retries=4).decode("utf-8", errors="replace")
        pages = [int(x) for x in re.findall(r"/page/(\d+)/", raw1)]
        max_pg = max(pages) if pages else 1
        first_pages[(gender, 1)] = _parse_cards(raw1, gender)
        print(f"Category {gender:6s}: detected {max_pg} pages ({len(first_pages[(gender, 1)])} cards on p1)", flush=True)
        for pg in range(2, max_pg + 1):
            tasks.append((gender, base_url, pg))

    print(f"Scraping remaining {len(tasks)} pages with {workers} threads...", flush=True)
    results: dict[tuple[str, int], list[dict[str, str]]] = dict(first_pages)
    failed = 0

    def _scrape_one(t: tuple[str, str, int]) -> tuple[str, int, list[dict[str, str]]]:
        gender, base_url, pg = t
        raw = _fetch(f"{base_url}/page/{pg}/", timeout=20, retries=4).decode("utf-8", errors="replace")
        return gender, pg, _parse_cards(raw, gender)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_scrape_one, t) for t in tasks]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            done += 1
            try:
                g, pg, items = fut.result()
                results[(g, pg)] = items
            except Exception as exc:
                failed += 1
                if failed <= 15:
                    print(f"  [warn] page scrape failed: {exc}", flush=True)
            if done % 100 == 0 or done == len(tasks):
                tot = sum(len(v) for v in results.values())
                print(f"  [{done}/{len(tasks)}] pages done | {tot} raw cards | {time.monotonic() - t0:.1f}s", flush=True)

    # Deduplicate by normalized name (Female -> Male -> Trans -> Gay order)
    unique: list[dict[str, str]] = []
    seen: set[str] = set()
    by_gender: dict[str, int] = {}
    for gender, _ in CATEGORIES:
        pgs = sorted(pg for (g, pg) in results if g == gender)
        for pg in pgs:
            for item in results[(gender, pg)]:
                norm = _norm_name(item["name"])
                if not norm or norm in seen:
                    continue
                seen.add(norm)
                unique.append(item)
                by_gender[gender] = by_gender.get(gender, 0) + 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(unique, ensure_ascii=False), encoding="utf-8")
    print(
        f"Scrape complete in {time.monotonic() - t0:.1f}s: {len(unique)} unique models "
        f"(by gender: {by_gender}, failed pages: {failed}) -> {out_path}",
        flush=True,
    )
    return len(unique)


def _embed_one(item: dict[str, str]) -> dict[str, Any]:
    name = item["name"]
    img_url = item["image"]
    gender = item.get("gender", "")
    try:
        raw = _fetch(img_url, timeout=15, retries=3)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        faces = _get_engine(0.78).detect_and_embed_pil(pil_img, min_face_size=24, min_sharpness=5.0, max_faces=1)
        if not faces:
            faces = _get_engine(0.60).detect_and_embed_pil(pil_img, min_face_size=24, min_sharpness=5.0, max_faces=1)
        if not faces:
            return {"name": name, "gender": gender, "image": img_url, "emb": None, "quality": 0.0}
        f = faces[0]
        return {
            "name": name,
            "gender": gender,
            "image": img_url,
            "emb": f["embedding"],
            "quality": float(f["quality"]),
        }
    except Exception:
        return {"name": name, "gender": gender, "image": img_url, "emb": None, "quality": 0.0}


def embed_shard(
    input_json: Path,
    shard_index: int,
    num_shards: int,
    workers: int,
    out_prefix: Path,
) -> int:
    get_face_engine()._ensure_loaded()
    all_items: list[dict[str, str]] = json.loads(input_json.read_text(encoding="utf-8"))
    targets = all_items[shard_index::num_shards]
    print(
        f"Shard {shard_index}/{num_shards}: embedding {len(targets)} models with {workers} threads (512-d ArcFace)...",
        flush=True,
    )

    t0 = time.monotonic()
    names: list[str] = []
    vecs: list[np.ndarray] = []
    quals: list[float] = []
    meta_out: list[dict[str, Any]] = []
    no_face = 0
    processed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_embed_one, it) for it in targets]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            processed += 1
            meta_out.append({
                "name": r["name"],
                "gender": r["gender"],
                "image": r["image"],
                "quality": round(r["quality"], 4),
            })
            if r["emb"] is not None:
                names.append(r["name"])
                vecs.append(r["emb"])
                quals.append(r["quality"])
            else:
                no_face += 1

            if processed % 100 == 0 or processed == len(targets):
                elapsed = max(0.01, time.monotonic() - t0)
                rate = processed / elapsed
                eta = (len(targets) - processed) / max(0.01, rate)
                print(
                    f"  [{processed}/{len(targets)}] embedded={len(names)} no_face={no_face} | "
                    f"{rate:.1f} img/s | ETA {eta:.0f}s",
                    flush=True,
                )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(str(out_prefix) + ".npz")
    meta_path = Path(str(out_prefix) + "_meta.json")

    mat = np.stack(vecs, axis=0).astype(np.float32) if vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    np.savez_compressed(
        npz_path,
        names=np.array(names, dtype=object).astype(str),
        embeddings=mat,
        qualities=np.array(quals, dtype=np.float32),
    )
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    print(
        f"Shard {shard_index} complete in {time.monotonic() - t0:.1f}s: "
        f"{len(names)}/{len(targets)} embedded (no_face={no_face}) -> {npz_path.name}",
        flush=True,
    )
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


def merge_all(
    db_path: Path,
    base_npz: Path,
    shards_glob: str,
    out_db: Path,
    out_npz: Path,
) -> int:
    db = json.loads(db_path.read_text(encoding="utf-8"))
    performers: list[dict[str, Any]] = db.get("performers") or []
    by_norm: dict[str, dict[str, Any]] = {_norm_name(str(p.get("name") or "")): p for p in performers}

    new_names: list[str] = []
    new_vecs: list[np.ndarray] = []
    emb_by_norm: dict[str, list[np.ndarray]] = {}

    if base_npz.exists():
        bdata = np.load(base_npz, allow_pickle=False)
        bnames = [str(x) for x in bdata["names"].tolist()]
        bmat = np.asarray(bdata["embeddings"], dtype=np.float32)
        if bmat.ndim == 2 and bmat.shape[1] == EMBEDDING_DIM:
            new_names.extend(bnames)
            for i, nm in enumerate(bnames):
                v = bmat[i]
                new_vecs.append(v)
                emb_by_norm.setdefault(_norm_name(nm), []).append(v)
            print(f"Loaded base embeddings: {len(bnames)} vectors ({bmat.shape[1]}-d) from {base_npz}", flush=True)
        else:
            print(f"[warn] Ignored base {base_npz} due to dimension {bmat.shape}", flush=True)

    npz_files = sorted(glob.glob(shards_glob, recursive=True))
    print(f"Found {len(npz_files)} shard .npz file(s) matching {shards_glob}", flush=True)

    added_performers = 0
    added_new_embs = 0
    added_extra_templates = 0
    updated_images = 0
    skipped_dup = 0
    skipped_mismatch = 0

    for fp in npz_files:
        p = Path(fp)
        meta_p = p.with_name(p.stem + "_meta.json")
        meta_map: dict[str, dict[str, Any]] = {}
        if meta_p.exists():
            for m in json.loads(meta_p.read_text(encoding="utf-8")):
                meta_map[_norm_name(m["name"])] = m

        data = np.load(p, allow_pickle=False)
        snames = [str(x) for x in data["names"].tolist()]
        smat = np.asarray(data["embeddings"], dtype=np.float32)
        squals = data["qualities"].tolist() if "qualities" in data else [0.85] * len(snames)

        # First ensure all metadata entries (even those without faces) are added if brand new
        for norm_m, m in meta_map.items():
            if norm_m and norm_m not in by_norm:
                rec = {
                    "name": m["name"],
                    "aliases": [],
                    "gender": m.get("gender", ""),
                    "image": m.get("image", ""),
                    "face": "",
                    "phash": "",
                    "dhash": "",
                    "tpdb_id": "",
                }
                performers.append(rec)
                by_norm[norm_m] = rec
                added_performers += 1

        if smat.ndim != 2 or len(snames) == 0:
            continue

        for i, nm in enumerate(snames):
            norm = _norm_name(nm)
            if not norm:
                continue
            emb = smat[i]
            qual = float(squals[i])
            m_info = meta_map.get(norm, {})
            img_url = str(m_info.get("image") or "")
            gender = str(m_info.get("gender") or "")

            existing = by_norm.get(norm)
            if existing is None:
                rec = {
                    "name": nm,
                    "aliases": [],
                    "gender": gender,
                    "image": img_url,
                    "face": "",
                    "phash": "",
                    "dhash": "",
                    "tpdb_id": "",
                }
                performers.append(rec)
                by_norm[norm] = rec
                added_performers += 1
                new_names.append(nm)
                new_vecs.append(emb)
                emb_by_norm.setdefault(norm, []).append(emb)
                added_new_embs += 1
            else:
                canon = str(existing.get("name") or nm)
                if gender and not existing.get("gender"):
                    existing["gender"] = gender
                prev_vecs = emb_by_norm.get(norm) or []
                if not prev_vecs:
                    new_names.append(canon)
                    new_vecs.append(emb)
                    emb_by_norm.setdefault(norm, []).append(emb)
                    added_new_embs += 1
                    if img_url and not existing.get("image"):
                        existing["image"] = img_url
                        updated_images += 1
                else:
                    max_sim = max(float(np.dot(v, emb)) for v in prev_vecs)
                    if max_sim >= 0.985:
                        skipped_dup += 1
                    elif max_sim >= 0.32:
                        if len(prev_vecs) < 3:
                            new_names.append(canon)
                            new_vecs.append(emb)
                            prev_vecs.append(emb)
                            added_extra_templates += 1
                        if img_url and qual >= 0.88 and not existing.get("face"):
                            existing["image"] = img_url
                            updated_images += 1
                    else:
                        skipped_mismatch += 1

    out_db.parent.mkdir(parents=True, exist_ok=True)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    _save_db(performers, out_db)

    mat_out = np.stack(new_vecs, axis=0).astype(np.float32) if new_vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    tmp_npz = out_npz.with_name(out_npz.name + ".tmp.npz")
    np.savez_compressed(tmp_npz, names=np.array(new_names, dtype=object).astype(str), embeddings=mat_out)
    os.replace(tmp_npz, out_npz)

    genders: dict[str, int] = {}
    for p in performers:
        g = str(p.get("gender") or "").strip() or "(empty)"
        genders[g] = genders.get(g, 0) + 1
    unique_emb = len({_norm_name(n) for n in new_names})
    print("\n=== MERGE COMPLETE ===")
    print(f"  New performers added         : {added_performers}")
    print(f"  New embeddings added         : {added_new_embs}")
    print(f"  Extra clean templates added  : {added_extra_templates}")
    print(f"  Clean images updated         : {updated_images}")
    print(f"  Identical skipped            : {skipped_dup}")
    print(f"  Mismatch/collision skipped   : {skipped_mismatch}")
    print(f"  Total DB performers          : {len(performers)} | by gender: {genders}")
    print(f"  Total embedded performers    : {unique_emb} ({len(new_names)} vectors, {EMBEDDING_DIM}-d)")
    return len(new_names)


def main() -> int:
    ap = argparse.ArgumentParser(description="AnalVids sharded scraper, 512-d ArcFace embedder, and DB merger")
    ap.add_argument("--scrape", action="store_true", help="Scrape all AnalVids categories")
    ap.add_argument("--output", default="analvids_scraped.json", help="Output JSON for --scrape")
    ap.add_argument("--embed-shard", action="store_true", help="Embed one shard of scraped models")
    ap.add_argument("--input", default="analvids_scraped.json", help="Input scraped JSON for --embed-shard")
    ap.add_argument("--shard-index", type=int, default=0, help="0-based shard index")
    ap.add_argument("--num-shards", type=int, default=20, help="Total shards")
    ap.add_argument("--workers", type=int, default=8, help="Parallel threads")
    ap.add_argument("--out-prefix", default="shard_0", help="Output file prefix for --embed-shard")
    ap.add_argument("--merge", action="store_true", help="Merge shards with base DB + embeddings")
    ap.add_argument("--db", default="pornstars_db.json", help="Base pornstars_db.json")
    ap.add_argument("--base-npz", default="base_embeddings.npz", help="Base 512-d embeddings .npz")
    ap.add_argument("--shards-glob", default="shards/**/shard_*.npz", help="Glob pattern of shard .npz files")
    ap.add_argument("--out-db", default="pornstars_db.json", help="Merged output DB JSON")
    ap.add_argument("--out-npz", default="pornstars_db_embeddings.npz", help="Merged output embeddings .npz")
    args = ap.parse_args()

    if args.scrape:
        scrape_all(Path(args.output), workers=args.workers)
        return 0
    if args.embed_shard:
        embed_shard(
            input_json=Path(args.input),
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            workers=args.workers,
            out_prefix=Path(args.out_prefix),
        )
        return 0
    if args.merge:
        merge_all(
            db_path=Path(args.db),
            base_npz=Path(args.base_npz),
            shards_glob=args.shards_glob,
            out_db=Path(args.out_db),
            out_npz=Path(args.out_npz),
        )
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
