"""
multisite_embed.py — Multi-Site Performer Scraper, Deduplicator, 512-d ArcFace Embedder & Merger

Supported sites:
  - pornhub        : https://www.pornhub.com/pornstars?page=1..1694
  - xvideos        : https://www.xvideos.com/pornstars-index/0..991
  - naughtyamerica : https://www.naughtyamerica.com/pornstars/top-rated?page=1..80
  - brazzers       : Project1 public actors API (3,265+ actors)
  - bangbros       : Project1 public actors API (4,730+ actors)
  - vixen          : __NEXT_DATA__ performers JSON (pages 1..21)
  - bellesa        : REST v1 performers API (pages 1..164)

Rules:
  - Skips any performer already present in pornstars_db.json or pornstars_db_embeddings.npz
  - Only adds performers whose portrait has a visible, detectable, valid face (det >= 0.78)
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
_TLS = threading.local()


def _norm_name(s: str) -> str:
    return " ".join(_TOKEN_RE.findall((s or "").lower()))


def _clean_name(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(s or "").strip())


def _get_session():
    sess = getattr(_TLS, "sess", None)
    if sess is None:
        sess = cffi_requests.Session(impersonate="chrome")
        _TLS.sess = sess
    return sess


def _fetch_text(url: str, headers: dict[str, str] | None = None, timeout: int = 20, retries: int = 4) -> str:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504, 520, 522, 525):
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.text
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def _fetch_bytes(url: str, timeout: int = 15, retries: int = 3) -> bytes:
    sess = _get_session()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504, 520, 522, 525):
                time.sleep(1.2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.content
        except Exception as exc:
            last_err = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed {url}: {last_err}")


def _is_bad_img(url: str) -> bool:
    low = (url or "").lower().strip()
    if not low.startswith("http"):
        return True
    return any(k in low for k in (
        "placeholder", "no-photo", "nophoto", "default_avatar", "blank.", "spacer.",
        "temp_placeholders", "/assets/img/logo", "/flags/",
    ))


# ---------------- Site Scrapers ----------------

def _scrape_pornhub(max_pages: int = 1694, workers: int = 12) -> list[dict[str, str]]:
    card_re = re.compile(r'<li[^>]*class="[^"]*performerCard[^"]*"[^>]*>(.*?)</li>', re.I | re.S)
    alt_re = re.compile(r'\balt="([^"]+)"', re.I)
    img_re = re.compile(r'data-image="([^"]+)"|data-src="([^"]+)"|\bsrc="(https://[^"]+)"', re.I)

    def _one(pg: int) -> list[dict[str, str]]:
        txt = _fetch_text(f"https://www.pornhub.com/pornstars?page={pg}", timeout=20, retries=3)
        out: list[dict[str, str]] = []
        for card in card_re.findall(txt):
            am = alt_re.search(card)
            im = img_re.search(card)
            if not am or not im:
                continue
            name = _clean_name(am.group(1))
            img_u = html.unescape(im.group(1) or im.group(2) or im.group(3) or "").strip()
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": "", "image": img_u, "source": "pornhub"})
        return out

    return _run_paged("pornhub", range(1, max_pages + 1), _one, workers=workers)


def _scrape_xvideos(max_page: int = 991, workers: int = 12) -> list[dict[str, str]]:
    block_re = re.compile(r'<div id="profile_[^"]+" class="thumb-block.*?<p class="profile-counts">', re.I | re.S)
    img_re = re.compile(r'profile_thumb:\\?\'(https://[^\\\']+)\\?\'|<img[^>]+src="(https://[^"]+)"', re.I)
    name_re = re.compile(r'<p class="profile-name">.*?<a[^>]*>([^<]+)</a>', re.I | re.S)

    def _one(pg: int) -> list[dict[str, str]]:
        txt = _fetch_text(f"https://www.xvideos.com/pornstars-index/{pg}", timeout=20, retries=3)
        out: list[dict[str, str]] = []
        for blk in block_re.findall(txt):
            nm = name_re.search(blk)
            im = img_re.search(blk)
            if not nm or not im:
                continue
            name = _clean_name(nm.group(1))
            img_u = html.unescape(im.group(1) or im.group(2) or "").strip()
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": "", "image": img_u, "source": "xvideos"})
        return out

    return _run_paged("xvideos", range(0, max_page + 1), _one, workers=workers)


def _scrape_naughtyamerica(max_pages: int = 80, workers: int = 8) -> list[dict[str, str]]:
    block_re = re.compile(r'<div class="performer-block">(.*?)</a>', re.I | re.S)
    title_re = re.compile(r'data-title="([^"]+)"', re.I)
    src_re = re.compile(r'srcset="(//[^"\s]+|https?://[^"\s]+)"|\bsrc="(//[^"]+)"', re.I)

    def _one(pg: int) -> list[dict[str, str]]:
        txt = _fetch_text(f"https://www.naughtyamerica.com/pornstars/top-rated?page={pg}", timeout=20, retries=3)
        out: list[dict[str, str]] = []
        for blk in block_re.findall(txt):
            tm = title_re.search(blk)
            sm = src_re.search(blk)
            if not tm or not sm:
                continue
            name = _clean_name(tm.group(1))
            img_u = html.unescape(sm.group(1) or sm.group(2) or "").strip()
            if img_u.startswith("//"):
                img_u = "https:" + img_u
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": "", "image": img_u, "source": "naughtyamerica"})
        return out

    return _run_paged("naughtyamerica", range(1, max_pages + 1), _one, workers=workers)


def _scrape_project1(site_name: str, landing_url: str, origin: str) -> list[dict[str, str]]:
    t0 = time.monotonic()
    txt = _fetch_text(landing_url, timeout=25, retries=4)
    tok_m = re.search(r'eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+', txt)
    if not tok_m:
        print(f"[{site_name}] Could not find public instance token", flush=True)
        return []
    token = tok_m.group(0)
    headers = {"Instance": token, "Origin": origin, "Referer": origin + "/"}

    out: list[dict[str, str]] = []
    limit = 100
    offset = 0
    total = None
    while True:
        raw = _fetch_text(
            f"https://site-api.project1service.com/v1/actors?limit={limit}&offset={offset}",
            headers=headers,
            timeout=20,
            retries=4,
        )
        data = json.loads(raw)
        if total is None:
            total = int(data.get("meta", {}).get("total", 0))
            print(f"[{site_name}] API total actors: {total}", flush=True)
        rows = data.get("result") or []
        if not rows:
            break
        for a in rows:
            name = _clean_name(str(a.get("name") or ""))
            g_raw = str(a.get("gender") or "").strip().lower()
            gender = "Female" if g_raw == "female" else ("Male" if g_raw == "male" else ("Trans" if "trans" in g_raw else ""))
            img_u = ""
            prof = (a.get("images") or {}).get("profile")
            if isinstance(prof, dict):
                first = prof.get("0") or next(iter(prof.values()), None)
                if isinstance(first, dict):
                    for sz in ("lg", "md", "sm", "xs"):
                        entry = first.get(sz)
                        if isinstance(entry, dict):
                            u = entry.get("url") or (entry.get("urls") or {}).get("default") or ""
                            if u:
                                img_u = str(u)
                                break
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": gender, "image": img_u, "source": site_name})
        offset += len(rows)
        if offset % 1000 == 0 or (total and offset >= total):
            print(f"  [{site_name}] {offset}/{total} fetched ({len(out)} with images) | {time.monotonic()-t0:.1f}s", flush=True)
        if total and offset >= total:
            break
    return out


def _scrape_vixen(max_pages: int = 21, workers: int = 6) -> list[dict[str, str]]:
    next_re = re.compile(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S)

    def _one(pg: int) -> list[dict[str, str]]:
        txt = _fetch_text(f"https://www.vixen.com/performers?page={pg}", timeout=20, retries=3)
        m = next_re.search(txt)
        if not m:
            return []
        d = json.loads(m.group(1))
        models = d.get("props", {}).get("pageProps", {}).get("models") or []
        out: list[dict[str, str]] = []
        for mod in models:
            name = _clean_name(str(mod.get("name") or ""))
            imgs = (mod.get("images") or {}).get("listing") or []
            img_u = ""
            if imgs and isinstance(imgs[0], dict):
                img_u = str(imgs[0].get("src") or "")
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": "", "image": img_u, "source": "vixen"})
        return out

    return _run_paged("vixen", range(1, max_pages + 1), _one, workers=workers)


def _scrape_bellesa(max_pages: int = 164, workers: int = 6) -> list[dict[str, str]]:
    def _one(pg: int) -> list[dict[str, str]]:
        txt = _fetch_text(f"https://www.bellesa.co/api/rest/v1/performers?limit=50&page={pg}", timeout=20, retries=4)
        rows = json.loads(txt)
        if not isinstance(rows, list):
            return []
        out: list[dict[str, str]] = []
        for r in rows:
            name = _clean_name(str(r.get("name") or ""))
            g_raw = str(r.get("gender") or "").strip().lower()
            gender = "Female" if g_raw == "female" else ("Male" if g_raw == "male" else "")
            img_u = str(r.get("image") or r.get("hero") or "").strip()
            if img_u.startswith("//"):
                img_u = "https:" + img_u
            if name and not _is_bad_img(img_u):
                out.append({"name": name, "gender": gender, "image": img_u, "source": "bellesa"})
        return out

    return _run_paged("bellesa", range(1, max_pages + 1), _one, workers=workers)


def _scrape_pornpics(max_pages: int = 527, workers: int = 12) -> list[dict[str, str]]:
    card_re = re.compile(r"<li[^>]*class=['\"]thumbwook[^>]*>(.*?)</li>", re.I | re.S)
    name_re = re.compile(r'class=["\']m-name["\']>([^<]+)</span>|\balt=[\'"]([^\'"]+)[\'"]', re.I)
    dsrc_re = re.compile(r"data-src=['\"](https?://[^'\"]+)['\"]", re.I)
    src_re = re.compile(r"\bsrc=['\"](https?://[^'\"]+)['\"]", re.I)

    def _one(pg: int) -> list[dict[str, str]]:
        u = "https://www.pornpics.com/pornstars/" if pg == 1 else f"https://www.pornpics.com/pornstars/{pg}/"
        txt = _fetch_text(u, timeout=20, retries=3)
        out: list[dict[str, str]] = []
        for card in card_re.findall(txt):
            nm = name_re.search(card)
            if not nm:
                continue
            name = _clean_name(nm.group(1) or nm.group(2) or "")
            im = dsrc_re.search(card) or src_re.search(card)
            if not im:
                continue
            img_u = html.unescape(im.group(1)).strip()
            if "1px.png" in img_u or _is_bad_img(img_u):
                continue
            if name:
                out.append({"name": name, "gender": "", "image": img_u, "source": "pornpics"})
        return out

    return _run_paged("pornpics", range(1, max_pages + 1), _one, workers=workers)


def _run_paged(label: str, pages, fn, workers: int = 10) -> list[dict[str, str]]:
    t0 = time.monotonic()
    page_list = list(pages)
    results: dict[int, list[dict[str, str]]] = {}
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(fn, pg): pg for pg in page_list}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            pg = futs[fut]
            done += 1
            try:
                results[pg] = fut.result()
            except Exception as exc:
                failed += 1
                if failed <= 10:
                    print(f"  [{label}] page {pg} failed: {exc}", flush=True)
            if done % 100 == 0 or done == len(page_list):
                tot = sum(len(v) for v in results.values())
                print(
                    f"  [{label}] [{done}/{len(page_list)}] pages | {tot} cards | failed={failed} | {time.monotonic()-t0:.1f}s",
                    flush=True,
                )
    out: list[dict[str, str]] = []
    for pg in page_list:
        out.extend(results.get(pg, []))
    return out


def scrape_site(site: str, out_json: Path, workers: int = 10) -> int:
    if site == "pornhub":
        items = _scrape_pornhub(1694, workers=workers)
    elif site == "xvideos":
        items = _scrape_xvideos(991, workers=workers)
    elif site == "naughtyamerica":
        items = _scrape_naughtyamerica(80, workers=min(workers, 8))
    elif site == "brazzers":
        items = _scrape_project1("brazzers", "https://www.brazzers.com/pornstars/page/1", "https://www.brazzers.com")
    elif site == "bangbros":
        items = _scrape_project1("bangbros", "https://bangbros.com/girls/page/1", "https://bangbros.com")
    elif site == "vixen":
        items = _scrape_vixen(21, workers=min(workers, 6))
    elif site == "bellesa":
        items = _scrape_bellesa(164, workers=min(workers, 6))
    elif site == "pornpics":
        items = _scrape_pornpics(527, workers=workers)
    else:
        raise ValueError(f"Unknown site: {site}")

    unique: list[dict[str, str]] = []
    seen: set[str] = set()
    for it in items:
        norm = _norm_name(it["name"])
        if norm and len(norm) >= 3 and norm not in seen:
            seen.add(norm)
            unique.append(it)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(unique, ensure_ascii=False), encoding="utf-8")
    print(f"[{site}] Saved {len(unique)} unique models -> {out_json}", flush=True)
    return len(unique)


# ---------------- Deduplicate Against Existing DB ----------------

def dedup_candidates(
    site_glob: str,
    db_path: Path,
    base_npz: Path,
    out_json: Path,
) -> int:
    existing_norms: set[str] = set()
    existing_imgs: set[str] = set()

    if db_path.exists():
        db = json.loads(db_path.read_text(encoding="utf-8"))
        for p in db.get("performers") or []:
            nm = _norm_name(str(p.get("name") or ""))
            if nm:
                existing_norms.add(nm)
            for al in p.get("aliases") or []:
                an = _norm_name(str(al))
                if an:
                    existing_norms.add(an)
            for k in ("image", "face"):
                u = str(p.get(k) or "").strip()
                if u:
                    existing_imgs.add(u)

    if base_npz.exists():
        bdata = np.load(base_npz, allow_pickle=False)
        for nm in bdata["names"].tolist():
            nn = _norm_name(str(nm))
            if nn:
                existing_norms.add(nn)

    print(f"Existing DB/embeddings: {len(existing_norms)} unique names, {len(existing_imgs)} image URLs", flush=True)

    files = sorted(glob.glob(site_glob, recursive=True))
    print(f"Loading {len(files)} site catalog(s) matching {site_glob}", flush=True)

    new_items: list[dict[str, str]] = []
    seen_new: set[str] = set()
    skipped_existing = 0
    by_source: dict[str, int] = {}

    for fp in files:
        rows = json.loads(Path(fp).read_text(encoding="utf-8"))
        for r in rows:
            norm = _norm_name(str(r.get("name") or ""))
            img_u = str(r.get("image") or "").strip()
            if not norm or len(norm) < 3 or not img_u:
                continue
            if norm in existing_norms or img_u in existing_imgs:
                skipped_existing += 1
                continue
            if norm in seen_new:
                continue
            seen_new.add(norm)
            new_items.append(r)
            src = str(r.get("source") or "unknown")
            by_source[src] = by_source.get(src, 0) + 1

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(new_items, ensure_ascii=False), encoding="utf-8")
    print(
        f"Dedup complete: {len(new_items)} brand-new candidates (skipped {skipped_existing} already in DB/embeddings) "
        f"| by source: {by_source} -> {out_json}",
        flush=True,
    )
    return len(new_items)


# ---------------- Embed Only Visible, Detectable Faces ----------------

def _get_engine() -> FaceEngine:
    eng = getattr(_TLS, "eng", None)
    if eng is None:
        # Strict score_threshold=0.78 + landmark geometry validation -> ONLY visible, detectable faces!
        eng = FaceEngine(score_threshold=0.78)
        eng._ensure_loaded()
        _TLS.eng = eng
    return eng


def _embed_one(item: dict[str, str]) -> dict[str, Any] | None:
    try:
        raw = _fetch_bytes(item["image"], timeout=14, retries=2)
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
        faces = _get_engine().detect_and_embed_pil(
            pil_img,
            min_face_size=28,
            min_sharpness=15.0,
            max_faces=1,
            use_flip_tta=True,
        )
        if not faces:
            return None
        f = faces[0]
        if float(f["det_score"]) < 0.78:
            return None
        return {
            "name": item["name"],
            "gender": item.get("gender", ""),
            "image": item["image"],
            "emb": f["embedding"],
            "quality": float(f["quality"]),
        }
    except Exception:
        return None


def embed_shard(input_json: Path, shard_index: int, num_shards: int, workers: int, out_prefix: Path) -> int:
    get_face_engine()._ensure_loaded()
    all_items: list[dict[str, str]] = json.loads(input_json.read_text(encoding="utf-8"))
    targets = all_items[shard_index::num_shards]
    print(
        f"Shard {shard_index}/{num_shards}: checking & embedding {len(targets)} new candidates "
        f"with {workers} threads (visible faces only, det >= 0.78)...",
        flush=True,
    )

    t0 = time.monotonic()
    names: list[str] = []
    vecs: list[np.ndarray] = []
    meta_out: list[dict[str, Any]] = []
    skipped_no_face = 0
    processed = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = [pool.submit(_embed_one, it) for it in targets]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            processed += 1
            if res is not None:
                names.append(res["name"])
                vecs.append(res["emb"])
                meta_out.append({
                    "name": res["name"],
                    "gender": res["gender"],
                    "image": res["image"],
                    "quality": round(res["quality"], 4),
                })
            else:
                skipped_no_face += 1

            if processed % 100 == 0 or processed == len(targets):
                elapsed = max(0.01, time.monotonic() - t0)
                rate = processed / elapsed
                eta = (len(targets) - processed) / max(0.01, rate)
                print(
                    f"  [{processed}/{len(targets)}] valid_faces={len(names)} skipped_no_face={skipped_no_face} | "
                    f"{rate:.1f} img/s | ETA {eta:.0f}s",
                    flush=True,
                )

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(str(out_prefix) + ".npz")
    meta_path = Path(str(out_prefix) + "_meta.json")

    mat = np.stack(vecs, axis=0).astype(np.float32) if vecs else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    np.savez_compressed(npz_path, names=np.array(names, dtype=object).astype(str), embeddings=mat)
    meta_path.write_text(json.dumps(meta_out, ensure_ascii=False), encoding="utf-8")
    print(
        f"Shard {shard_index} complete in {time.monotonic()-t0:.1f}s: "
        f"{len(names)}/{len(targets)} visible faces saved (skipped {skipped_no_face})",
        flush=True,
    )
    return len(names)


# ---------------- Final Merge ----------------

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
    print("\n=== MULTISITE MERGE COMPLETE ===")
    print(f"  New visible-face models added : {added}")
    print(f"  Total DB performers           : {len(performers)}")
    print(f"  Total embedded performers     : {unique_emb} ({len(new_names)} vectors, {EMBEDDING_DIM}-d)")
    return len(new_names)


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-site performer scraper, deduplicator, and 512-d ArcFace embedder")
    ap.add_argument("--scrape-site", default="", help="Site to scrape")
    ap.add_argument("--dedup", action="store_true", help="Deduplicate scraped site JSONs against existing DB")
    ap.add_argument("--embed-shard", action="store_true", help="Embed one shard of new candidates")
    ap.add_argument("--merge", action="store_true", help="Merge embedded shards into base DB + embeddings")
    ap.add_argument("--site-glob", default="site_catalogs/**/site_*.json")
    ap.add_argument("--db", default="pornstars_db.json")
    ap.add_argument("--base-npz", default="base_embeddings.npz")
    ap.add_argument("--input", default="new_candidates.json")
    ap.add_argument("--output", default="out.json")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-prefix", default="shard_0")
    ap.add_argument("--shards-glob", default="shards/**/shard_*.npz")
    ap.add_argument("--out-db", default="pornstars_db.json")
    ap.add_argument("--out-npz", default="pornstars_db_embeddings.npz")
    args = ap.parse_args()

    if args.scrape_site:
        scrape_site(args.scrape_site, Path(args.output), workers=args.workers)
        return 0
    if args.dedup:
        dedup_candidates(args.site_glob, Path(args.db), Path(args.base_npz), Path(args.output))
        return 0
    if args.embed_shard:
        embed_shard(Path(args.input), args.shard_index, args.num_shards, args.workers, Path(args.out_prefix))
        return 0
    if args.merge:
        merge_shards(Path(args.db), Path(args.base_npz), args.shards_glob, Path(args.out_db), Path(args.out_npz))
        return 0
    ap.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
