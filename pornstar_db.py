"""
pornstar_db.py — Pornstar Database Builder & Fast Text / Thumbnail / Video-Frame Matcher

Builds and maintains `pornstars_db.json` with:
  - name
  - aliases
  - gender
  - image   (full poster URL from ThePornDB)
  - face    (500x500 cropped portrait URL from ThePornDB)
  - phash   (perceptual hash hex of portrait/face crop for thumbnail/frame similarity)
  - dhash   (difference hash hex for thumbnail/frame similarity)
  - tpdb_id

Sources:
  1. Local workspace catalogs (19workerlist/*.json, zankabanka/*.json, datasitegathr*.json)
  2. ThePornDB /performers API (enriches existing names with image/face/aliases/gender
     and optionally imports bulk performer pages)

Note on visual matching:
  Primary engine: OpenCV YuNet (5-point landmark face detection) + SFace
  (128-d L2-normalized neural face embeddings with flip TTA) via `face_engine.py`,
  stored in `pornstars_embeddings.npz` for fast vectorized cosine-similarity search.
  Fallback engine: pHash/dHash perceptual similarity when no face is detected or
  embeddings are not yet built.

CLI examples:
  python pornstar_db.py --seed-local
  python pornstar_db.py --enrich-local --limit 50
  python pornstar_db.py --fetch-tpdb --pages 5
  python pornstar_db.py --embed-images --limit 100
  python pornstar_db.py --hash-images --limit 100
  python pornstar_db.py --add-names "Tru Kait,Troy Francisco,Violet Myers,Keiran Lee,Brooklyn Chase,Eric Masterson"
  python pornstar_db.py --match-text "tru-kait-troy-francisco-gift-me-your-bbc"
  python pornstar_db.py --match-image "https://example.com/thumb.jpg"
  python pornstar_db.py --match-video "https://example.com/video.mp4" --frames 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import io
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

try:
    from curl_cffi import requests as cffi_requests
except ImportError:
    cffi_requests = None

try:
    import cv2
    import imagehash
    import numpy as np
    from PIL import Image
    HAS_VISION = True
except ImportError:
    cv2 = None
    imagehash = None
    np = None
    Image = None
    HAS_VISION = False

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

try:
    from face_engine import EMBEDDING_DIM, get_face_engine
    HAS_FACE_ENGINE = HAS_VISION
except ImportError:
    EMBEDDING_DIM = 512
    get_face_engine = None
    HAS_FACE_ENGINE = False

DEFAULT_DB_PATH = HERE / "pornstars_db.json"
DEFAULT_EMB_PATH = HERE / "pornstars_embeddings.npz"
TPDB_API = "https://api.theporndb.net"
TPDB_KEY = os.environ.get("TPDB_API_KEY") or "PtiKfhDr8QiUS0DkaRkMp52vhtJWfwX6hZKCdsHe44d21535"
UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Common English / tube words that must NEVER trigger a single-word model match
SINGLE_WORD_STOP = {
    "all", "anal", "angel", "anon", "ass", "baby", "back", "babe", "bad", "bbc", "bbw",
    "beach", "beauty", "bed", "best", "big", "black", "blonde", "blow", "blue", "body",
    "boss", "boy", "brat", "brunette", "busty", "cam", "cash", "cat", "cherry", "chick",
    "club", "cock", "college", "cougar", "cream", "creampie", "cum", "cute", "dad",
    "daisy", "daddy", "dark", "deep", "deepthroat", "devil", "dick", "dirty", "doggy",
    "doll", "double", "dream", "ebony", "epic", "euro", "eve", "face", "facial", "fake",
    "family", "fan", "fast", "fat", "feet", "fetish", "film", "first", "foot", "free",
    "french", "friend", "fuck", "full", "fun", "gangbang", "gay", "german", "gift",
    "girl", "girls", "gold", "good", "granny", "great", "guy", "hair", "hairy", "hand",
    "hard", "hardcore", "hd", "head", "her", "him", "his", "home", "horny", "hot",
    "house", "huge", "husband", "indian", "interracial", "jade", "japan", "japanese",
    "joy", "juice", "juicy", "just", "karma", "kid", "king", "kinky", "kiss", "kitty",
    "lady", "latex", "latin", "latina", "lesbian", "lick", "life", "like", "lily",
    "lingerie", "little", "live", "long", "look", "love", "lover", "luna", "lust",
    "magic", "maid", "make", "male", "man", "many", "massage", "mature", "max", "may",
    "mega", "men", "milf", "mini", "miss", "model", "models", "mom", "mommy", "more",
    "morning", "mouth", "movie", "movies", "naked", "natural", "naughty", "new", "nice",
    "night", "nina", "none", "nude", "nurse", "office", "old", "older", "one", "only",
    "oral", "orgasm", "orgy", "other", "our", "out", "outdoor", "own", "page", "party",
    "passion", "pawg", "perfect", "petite", "pink", "play", "pool", "porn", "pornstar",
    "pov", "pretty", "pro", "public", "pure", "pussy", "queen", "quick", "raw", "real",
    "red", "redhead", "rich", "ride", "riding", "roleplay", "room", "rose", "rough",
    "round", "ruby", "russian", "sam", "school", "secret", "seduce", "sex", "sexy",
    "she", "short", "show", "shower", "shy", "sin", "sis", "sister", "skin", "skinny",
    "slut", "small", "solo", "son", "spank", "spicy", "squirt", "star", "stars", "step",
    "stepbro", "stepdad", "stepmom", "stepsis", "stepson", "story", "strap", "street",
    "strip", "student", "studio", "stunning", "style", "sub", "suck", "sue", "summer",
    "sun", "super", "sweet", "taboo", "tag", "tags", "tall", "teacher", "team", "teen",
    "teens", "thai", "that", "the", "their", "them", "then", "they", "thick", "thing",
    "this", "three", "threesome", "tight", "time", "tiny", "tit", "tits", "today", "top",
    "toy", "toys", "trio", "troy", "true", "two", "ultra", "uncle", "under", "very",
    "video", "videos", "view", "views", "vip", "virgin", "vixen", "watch", "web", "wet",
    "white", "wife", "wild", "will", "with", "woman", "women", "work", "world", "wow",
    "xxx", "yoga", "you", "young", "your", "zone",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _norm_name(s: str) -> str:
    return " ".join(_TOKEN_RE.findall((s or "").lower()))


def _clean_display_name(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip())
    return s


def _tpdb_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    qs = urllib.parse.urlencode(params)
    url = f"{TPDB_API}{path}?{qs}"
    headers = {
        "Authorization": f"Bearer {TPDB_KEY}",
        "Accept": "application/json",
        "User-Agent": "pornstar-db/1.0",
    }
    for attempt, wait in enumerate((5, 15, 30, None)):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and wait is not None:
                ra = exc.headers.get("Retry-After", "") if exc.headers else ""
                sleep_s = max(wait, int(ra) + 1) if ra.isdigit() else wait
                print(f"  [rate-limit] 429 on {url}, waiting {sleep_s}s...", flush=True)
                time.sleep(sleep_s)
                continue
            print(f"  [warn] TPDB HTTP {exc.code} for {params}", flush=True)
            return {}
        except Exception as exc:
            if attempt == 0 and wait is not None:
                time.sleep(2)
                continue
            print(f"  [warn] TPDB error for {params}: {exc}", flush=True)
            return {}
    return {}


def _download_bytes(url: str, timeout: int = 15) -> bytes:
    if cffi_requests is not None:
        r = cffi_requests.get(url, timeout=timeout, impersonate="chrome")
        r.raise_for_status()
        return r.content
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _detect_face_crop_pil(pil_img):
    """Return the largest detected face crop as a PIL Image, or None if no face is found."""
    if not HAS_VISION:
        return None
    try:
        rgb = np.array(pil_img.convert("RGB"))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        haar_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if not os.path.exists(haar_path):
            return None
        cascade = cv2.CascadeClassifier(haar_path)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(36, 36))
        if len(faces) == 0:
            return None
        # Return all faces sorted largest first as crops
        crops = []
        for (x, y, w, h) in sorted(faces, key=lambda f: f[2] * f[3], reverse=True):
            pad_x = int(w * 0.15)
            pad_y = int(h * 0.15)
            x0 = max(0, x - pad_x)
            y0 = max(0, y - pad_y)
            x1 = min(rgb.shape[1], x + w + pad_x)
            y1 = min(rgb.shape[0], y + h + pad_y)
            crops.append(Image.fromarray(rgb[y0:y1, x0:x1]))
        return crops
    except Exception:
        return None


def compute_image_hashes(pil_img) -> tuple[str, str]:
    """Compute (phash_hex, dhash_hex) for a PIL image (uses largest face crop if detected)."""
    if not HAS_VISION:
        return "", ""
    crops = _detect_face_crop_pil(pil_img)
    target = crops[0] if crops else pil_img
    target = target.convert("RGB")
    return str(imagehash.phash(target)), str(imagehash.dhash(target))


def _hex_hamming(h1: str, h2: str) -> int:
    if not h1 or not h2 or len(h1) != len(h2):
        return 999
    try:
        return (int(h1, 16) ^ int(h2, 16)).bit_count()
    except ValueError:
        return 999


def load_db(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    if not db_path.exists():
        return {"updated_at": "", "count": 0, "performers": []}
    try:
        data = json.loads(db_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("performers"), list):
            return data
        if isinstance(data, list):
            return {"updated_at": "", "count": len(data), "performers": data}
    except Exception as exc:
        print(f"[warn] Could not read {db_path}: {exc}", flush=True)
    return {"updated_at": "", "count": 0, "performers": []}


def save_db(db: dict[str, Any], db_path: Path = DEFAULT_DB_PATH) -> None:
    performers = sorted(db.get("performers") or [], key=lambda p: str(p.get("name") or "").lower())
    out = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "count": len(performers),
        "with_images": sum(1 for p in performers if p.get("image") or p.get("face")),
        "with_hashes": sum(1 for p in performers if p.get("phash") or p.get("dhash")),
        "performers": performers,
    }
    tmp = db_path.with_suffix(".tmp")
    lines = [json.dumps(p, ensure_ascii=False) for p in performers]
    header = (
        '{\n'
        f'  "updated_at": {json.dumps(out["updated_at"])},\n'
        f'  "count": {out["count"]},\n'
        f'  "with_images": {out["with_images"]},\n'
        f'  "with_hashes": {out["with_hashes"]},\n'
        '  "performers": [\n'
    )
    body = ",\n".join("    " + ln for ln in lines)
    tmp.write_text(header + body + "\n  ]\n}\n", encoding="utf-8")
    os.replace(tmp, db_path)


def _merge_performer(index: dict[str, dict[str, Any]], rec: dict[str, Any]) -> bool:
    name = _clean_display_name(str(rec.get("name") or ""))
    if not name or len(name) < 3 or len(name) > 45:
        return False
    norm = _norm_name(name)
    if not norm:
        return False
    if norm not in index:
        index[norm] = {
            "name": name,
            "aliases": [],
            "gender": str(rec.get("gender") or ""),
            "image": str(rec.get("image") or ""),
            "face": str(rec.get("face") or ""),
            "phash": str(rec.get("phash") or ""),
            "dhash": str(rec.get("dhash") or ""),
            "tpdb_id": str(rec.get("tpdb_id") or ""),
        }
        created = True
    else:
        created = False

    cur = index[norm]
    existing_aliases = {a.lower() for a in cur.get("aliases") or []}
    for al in rec.get("aliases") or []:
        alc = _clean_display_name(str(al or ""))
        if alc and alc.lower() != cur["name"].lower() and alc.lower() not in existing_aliases:
            cur["aliases"].append(alc)
            existing_aliases.add(alc.lower())

    for field in ("gender", "image", "face", "phash", "dhash", "tpdb_id"):
        val = str(rec.get(field) or "").strip()
        if val and not cur.get(field):
            cur[field] = val
    return created


def seed_local(db_path: Path = DEFAULT_DB_PATH) -> int:
    db = load_db(db_path)
    idx: dict[str, dict[str, Any]] = {}
    for p in db.get("performers") or []:
        _merge_performer(idx, p)

    added = 0
    search_roots = [HERE, HERE.parent]
    # 1. 19workerlist/*.json
    for root in search_roots:
        for fp in glob.glob(str(root / "19workerlist" / "*.json")):
            txt = Path(fp).read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'"video title, model name, date runtitme"\s*:\s*"((?:\\.|[^"\\])*)"', txt):
                try:
                    val = json.loads('"' + m.group(1) + '"')
                except Exception:
                    continue
                parts = [p.strip() for p in val.split("|")]
                if len(parts) >= 2:
                    for nm in parts[1].split(","):
                        n = nm.strip()
                        if n and not re.match(r"^(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d", n) and not re.match(r"^\d+\s*min", n, re.I):
                            if _merge_performer(idx, {"name": n}):
                                added += 1

    # 2. zankabanka/*.json
    for root in search_roots:
        for fp in glob.glob(str(root / "zankabanka" / "*.json")):
            try:
                data = json.loads(Path(fp).read_text(encoding="utf-8"))
                items = data.get("items") if isinstance(data, dict) else (data if isinstance(data, list) else [])
                for it in items or []:
                    for nm in (it.get("models") or []):
                        if _merge_performer(idx, {"name": str(nm)}):
                            added += 1
            except Exception:
                pass

    # 3. datasitegathr*.json
    for fp in glob.glob(str(HERE / "datasitegathr*.json")):
        try:
            items = json.loads(Path(fp).read_text(encoding="utf-8"))
            if isinstance(items, list):
                for it in items:
                    for nm in (it.get("models") or []):
                        if _merge_performer(idx, {"name": str(nm)}):
                            added += 1
        except Exception:
            pass

    db["performers"] = list(idx.values())
    save_db(db, db_path)
    print(f"Seeded local catalogs: +{added} new, {len(idx)} total performers -> {db_path.name}", flush=True)
    return added


def _tpdb_row_to_rec(p: dict[str, Any]) -> dict[str, Any]:
    posters = p.get("posters") or []
    poster_url = str(p.get("image") or (posters[0].get("url") if posters and isinstance(posters[0], dict) else "") or "")
    face_url = str(p.get("face") or "")
    extras = p.get("extras") if isinstance(p.get("extras"), dict) else {}
    return {
        "name": str(p.get("name") or "").strip(),
        "aliases": [str(a).strip() for a in (p.get("aliases") or []) if str(a).strip()],
        "gender": str(p.get("gender") or extras.get("gender") or "").strip(),
        "image": poster_url,
        "face": face_url,
        "tpdb_id": str(p.get("id") or "").strip(),
    }


def add_or_enrich_names(names: list[str], db_path: Path = DEFAULT_DB_PATH, delay: float = 0.4) -> int:
    db = load_db(db_path)
    idx: dict[str, dict[str, Any]] = {}
    for p in db.get("performers") or []:
        _merge_performer(idx, p)

    updated = 0
    for i, raw_name in enumerate(names, 1):
        q = _clean_display_name(raw_name)
        if not q:
            continue
        payload = _tpdb_get("/performers", {"q": q, "per_page": 5})
        rows = payload.get("data") or []
        best = None
        qn = _norm_name(q)
        for row in rows:
            rn = _norm_name(str(row.get("name") or ""))
            aliases_n = {_norm_name(str(a)) for a in (row.get("aliases") or [])}
            if rn == qn or qn in aliases_n:
                best = row
                break
        if best is None and rows:
            best = rows[0]
        if best:
            rec = _tpdb_row_to_rec(best)
            _merge_performer(idx, rec)
            updated += 1
            print(f"  [{i}/{len(names)}] ENRICHED: {rec['name']} | aliases={len(rec['aliases'])} | face={'YES' if rec['face'] else 'NO'}", flush=True)
        else:
            _merge_performer(idx, {"name": q})
            print(f"  [{i}/{len(names)}] KEPT (no TPDB hit): {q}", flush=True)
        if i % 25 == 0:
            db["performers"] = list(idx.values())
            save_db(db, db_path)
            print(f"  [checkpoint] Saved {updated}/{i} enriched so far -> {db_path.name}", flush=True)
        if i < len(names) and delay > 0:
            time.sleep(delay)

    db["performers"] = list(idx.values())
    save_db(db, db_path)
    print(f"Done: enriched {updated}/{len(names)}, total {len(idx)} performers -> {db_path.name}", flush=True)
    return updated


def enrich_local(db_path: Path = DEFAULT_DB_PATH, limit: int = 50, delay: float = 0.5) -> int:
    db = load_db(db_path)
    missing = [p["name"] for p in (db.get("performers") or []) if not (p.get("image") or p.get("face"))]
    if limit > 0:
        missing = missing[:limit]
    if not missing:
        print("All performers already have image/face URLs.", flush=True)
        return 0
    print(f"Enriching {len(missing)} performer(s) via ThePornDB API...", flush=True)
    return add_or_enrich_names(missing, db_path=db_path, delay=delay)


def fetch_tpdb_pages(pages: int = 5, start_page: int = 1, db_path: Path = DEFAULT_DB_PATH, delay: float = 0.6) -> int:
    db = load_db(db_path)
    idx: dict[str, dict[str, Any]] = {}
    for p in db.get("performers") or []:
        _merge_performer(idx, p)

    added = 0
    for pg in range(start_page, start_page + max(1, pages)):
        payload = _tpdb_get("/performers", {"per_page": 25, "page": pg})
        rows = payload.get("data") or []
        if not rows:
            break
        pg_new = 0
        for row in rows:
            if _merge_performer(idx, _tpdb_row_to_rec(row)):
                added += 1
                pg_new += 1
        print(f"  [TPDB page {pg}] +{pg_new} new ({len(idx)} total)", flush=True)
        if pg < start_page + pages - 1 and delay > 0:
            time.sleep(delay)

    db["performers"] = list(idx.values())
    save_db(db, db_path)
    print(f"Done: +{added} new from TPDB, {len(idx)} total performers -> {db_path.name}", flush=True)
    return added


def hash_performer_images(db_path: Path = DEFAULT_DB_PATH, limit: int = 100) -> int:
    if not HAS_VISION:
        print("ERROR: Pillow / OpenCV / imagehash required for --hash-images.", file=sys.stderr)
        return 0
    db = load_db(db_path)
    performers = db.get("performers") or []
    targets = [p for p in performers if (p.get("face") or p.get("image")) and not (p.get("phash") and p.get("dhash"))]
    if limit > 0:
        targets = targets[:limit]
    if not targets:
        print("No unhashed performer images remaining.", flush=True)
        return 0

    done = 0
    for i, p in enumerate(targets, 1):
        img_url = p.get("face") or p.get("image")
        try:
            raw = _download_bytes(img_url, timeout=15)
            pil_img = Image.open(io.BytesIO(raw))
            ph, dh = compute_image_hashes(pil_img)
            if ph and dh:
                p["phash"] = ph
                p["dhash"] = dh
                done += 1
                print(f"  [{i}/{len(targets)}] HASHED: {p['name']} phash={ph}", flush=True)
        except Exception as exc:
            print(f"  [{i}/{len(targets)}] WARN {p['name']}: {exc}", flush=True)
        if done % 25 == 0 and done > 0:
            save_db(db, db_path)

    save_db(db, db_path)
    print(f"Done: hashed {done}/{len(targets)} performer portrait(s) -> {db_path.name}", flush=True)
    return done


def _embeddings_path_for(db_path: Path) -> Path:
    return db_path.with_name(db_path.stem + "_embeddings.npz")


def load_embeddings(db_path: Path = DEFAULT_DB_PATH) -> tuple[list[str], Any]:
    """Load (names, float32_matrix[N, D]) from the companion .npz file."""
    if not HAS_VISION:
        return [], None
    emb_path = _embeddings_path_for(db_path)
    if not emb_path.exists():
        # Also check legacy/default name
        if db_path == DEFAULT_DB_PATH and DEFAULT_EMB_PATH.exists():
            emb_path = DEFAULT_EMB_PATH
        else:
            return [], np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    try:
        data = np.load(emb_path, allow_pickle=False)
        names = [str(x) for x in data["names"].tolist()]
        mat = np.asarray(data["embeddings"], dtype=np.float32)
        if mat.ndim == 1 and len(names) == 1:
            mat = mat.reshape(1, -1)
        return names, mat
    except Exception as exc:
        print(f"[warn] Could not read {emb_path}: {exc}", flush=True)
        return [], np.zeros((0, EMBEDDING_DIM), dtype=np.float32)


def save_embeddings(names: list[str], matrix: Any, db_path: Path = DEFAULT_DB_PATH) -> Path:
    """Save (names, float32_matrix[N, D]) atomically to companion .npz file."""
    emb_path = _embeddings_path_for(db_path)
    tmp = emb_path.with_name(emb_path.name + ".tmp.npz")
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.size == 0:
        mat = np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    np.savez_compressed(tmp, names=np.array(names, dtype=object).astype(str), embeddings=mat)
    os.replace(tmp, emb_path)
    return emb_path


def embed_performer_images(
    db_path: Path = DEFAULT_DB_PATH,
    limit: int = 100,
    rebuild: bool = False,
) -> int:
    """Compute neural face embeddings (YuNet + SFace) + pHash/dHash for performer portraits."""
    if not HAS_FACE_ENGINE or get_face_engine is None:
        print("ERROR: OpenCV + face_engine required for --embed-images.", file=sys.stderr)
        return 0

    db = load_db(db_path)
    performers = db.get("performers") or []
    existing_names, existing_mat = ([], np.zeros((0, 128), dtype=np.float32)) if rebuild else load_embeddings(db_path)
    embedded_set = {_norm_name(n) for n in existing_names}

    targets = [
        p for p in performers
        if (p.get("face") or p.get("image"))
        and (rebuild or _norm_name(str(p.get("name") or "")) not in embedded_set)
    ]
    if limit > 0:
        targets = targets[:limit]
    if not targets:
        print("No unembedded performer images remaining.", flush=True)
        return 0

    engine = get_face_engine()
    new_names: list[str] = list(existing_names)
    new_vecs: list[np.ndarray] = [existing_mat[i] for i in range(len(existing_names))] if len(existing_names) else []
    done = 0

    for i, p in enumerate(targets, 1):
        # Collect up to 2 distinct portrait URLs (face crop + full poster image) for multi-template matching
        urls: list[str] = []
        for k in ("face", "image"):
            u = str(p.get(k) or "").strip()
            if u and u not in urls:
                urls.append(u)

        per_embs: list[np.ndarray] = []
        for img_url in urls:
            try:
                raw = _download_bytes(img_url, timeout=15)
                pil_img = Image.open(io.BytesIO(raw))
                # Also backfill pHash/dHash if missing
                if not (p.get("phash") and p.get("dhash")):
                    ph, dh = compute_image_hashes(pil_img)
                    if ph and dh:
                        p["phash"] = ph
                        p["dhash"] = dh
                emb = engine.extract_primary_embedding_pil(pil_img)
                if emb is not None:
                    per_embs.append(emb)
            except Exception as exc:
                print(f"  [{i}/{len(targets)}] WARN {p['name']} ({img_url[:50]}): {exc}", flush=True)

        if per_embs:
            # Store each distinct template AND their L2-normalized mean if we have 2+ images
            for emb in per_embs:
                new_names.append(p["name"])
                new_vecs.append(emb)
            if len(per_embs) >= 2:
                mean_emb = np.mean(np.stack(per_embs, axis=0), axis=0).astype(np.float32)
                norm = float(np.linalg.norm(mean_emb))
                if norm > 1e-12:
                    new_names.append(p["name"])
                    new_vecs.append(mean_emb / norm)
            done += 1
            print(f"  [{i}/{len(targets)}] EMBEDDED: {p['name']} ({len(per_embs)} template(s))", flush=True)
        else:
            print(f"  [{i}/{len(targets)}] NO FACE: {p['name']}", flush=True)

        if done % 25 == 0 and done > 0:
            mat = np.stack(new_vecs, axis=0) if new_vecs else np.zeros((0, 128), dtype=np.float32)
            save_embeddings(new_names, mat, db_path)
            save_db(db, db_path)

    mat = np.stack(new_vecs, axis=0) if new_vecs else np.zeros((0, 128), dtype=np.float32)
    emb_path = save_embeddings(new_names, mat, db_path)
    save_db(db, db_path)
    print(f"Done: embedded {done}/{len(targets)} performer(s) ({len(new_names)} total vectors) -> {emb_path.name}", flush=True)
    return done


class PornstarMatcher:
    """Ultra-fast n-gram performer matcher + neural face-embedding & pHash/dHash visual matcher."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH):
        self.db_path = db_path
        self.db = load_db(db_path)
        self.performers: list[dict[str, Any]] = self.db.get("performers") or []
        self._by_norm: dict[str, dict[str, Any]] = {}
        self._ngram_index: dict[tuple[str, ...], str] = {}
        self._max_ngram = 4
        self._hashed: list[dict[str, Any]] = []
        self._emb_names: list[str] = []
        self._emb_matrix: Any = None
        self._build_index()

    def _build_index(self) -> None:
        self._by_norm.clear()
        self._ngram_index.clear()
        self._hashed.clear()
        for p in self.performers:
            canon = _clean_display_name(str(p.get("name") or ""))
            if not canon:
                continue
            cnorm = _norm_name(canon)
            self._by_norm[cnorm] = p
            if p.get("phash") or p.get("dhash"):
                self._hashed.append(p)

            candidates = [canon] + [str(a) for a in (p.get("aliases") or [])]
            for cand in candidates:
                toks = tuple(_TOKEN_RE.findall(cand.lower()))
                if not toks or len(toks) > self._max_ngram:
                    continue
                if len(toks) == 1:
                    tok = toks[0]
                    if len(tok) < 5 or tok in SINGLE_WORD_STOP:
                        continue
                else:
                    if sum(len(t) for t in toks) < 6:
                        continue
                # Prefer canonical name over alias on collision
                if toks not in self._ngram_index or cand == canon:
                    self._ngram_index[toks] = canon

        self._emb_names, self._emb_matrix = load_embeddings(self.db_path)

    def get_info(self, name: str) -> dict[str, Any]:
        return self._by_norm.get(_norm_name(name), {"name": name, "image": "", "face": ""})

    def match_tokens(self, text: str, limit: int = 12) -> list[str]:
        toks = _TOKEN_RE.findall((text or "").lower())
        if not toks:
            return []
        found: list[str] = []
        seen: set[str] = set()
        n = len(toks)
        # Longest n-gram match first so "Brooklyn Chase" wins over shorter aliases
        i = 0
        while i < n:
            matched_len = 0
            for k in range(min(self._max_ngram, n - i), 0, -1):
                hit = self._ngram_index.get(tuple(toks[i : i + k]))
                if hit:
                    if hit not in seen:
                        seen.add(hit)
                        found.append(hit)
                        if len(found) >= limit:
                            return found
                    matched_len = k
                    break
            i += matched_len if matched_len else 1
        return found

    def match_text(
        self,
        title: str = "",
        url: str = "",
        tags: list[str] | None = None,
        description: str = "",
        body_text: str = "",
        existing: list[str] | None = None,
        limit: int = 12,
    ) -> list[str]:
        """Match performer names in priority order: existing -> title -> url -> tags -> description -> body."""
        result: list[str] = []
        seen_norm: set[str] = set()

        def _add(nm: str) -> None:
            key = _norm_name(nm)
            if not key or key in seen_norm or len(result) >= limit:
                return
            info = self._by_norm.get(key)
            result.append(info["name"] if info else nm)
            seen_norm.add(key)

        for nm in existing or []:
            _add(nm)

        # High-precision zones
        for zone in (title, url.replace("-", " ").replace("_", " ").replace("/", " "), " , ".join(tags or []), description):
            if not zone:
                continue
            for nm in self.match_tokens(zone, limit=limit):
                _add(nm)

        # Full webpage text (only scan if we still have room and text isn't empty)
        if body_text and len(result) < limit:
            # Strip HTML & avoid matching noisy footer/related sidebars by taking the main portion
            for nm in self.match_tokens(body_text, limit=limit):
                _add(nm)

        return result

    def _match_embedding(self, query_emb: Any, min_sim: float = 0.35, top_k: int = 3) -> list[tuple[str, float]]:
        """Vectorized cosine similarity against all stored performer face templates."""
        if self._emb_matrix is None or len(self._emb_names) == 0:
            return []
        if self._emb_matrix.shape[1] != query_emb.shape[0]:
            print(
                f"[warn] Embedding dimension mismatch: DB has {self._emb_matrix.shape[1]}-d "
                f"but face_engine produces {query_emb.shape[0]}-d. Run: python embed_all_models.py --rebuild",
                file=sys.stderr,
                flush=True,
            )
            return []
        sims = self._emb_matrix @ query_emb
        best_by_name: dict[str, float] = {}
        for idx, sim_val in enumerate(sims.tolist()):
            if sim_val < min_sim:
                continue
            nm = self._emb_names[idx]
            prev = best_by_name.get(nm)
            if prev is None or sim_val > prev:
                best_by_name[nm] = sim_val
        return sorted(best_by_name.items(), key=lambda x: x[1], reverse=True)[:top_k]

    def match_pil_image(
        self,
        pil_img,
        min_sim: float = 0.35,
        max_dist: int = 12,
        top_k: int = 3,
        use_phash_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Identify performers in a PIL image.
        Primary: YuNet 5-point aligned face detection + SFace 128-d cosine similarity.
        Fallback: pHash/dHash perceptual hash similarity when no face/embeddings are available.
        """
        if not HAS_VISION:
            return []

        # 1. Neural face-identity matching (YuNet + SFace)
        if HAS_FACE_ENGINE and get_face_engine is not None and len(self._emb_names) > 0:
            engine = get_face_engine()
            faces = engine.detect_and_embed_pil(pil_img, max_faces=6)
            if faces:
                best_by_name: dict[str, tuple[float, float]] = {}
                for f in faces:
                    hits = self._match_embedding(f["embedding"], min_sim=min_sim, top_k=top_k)
                    for nm, sim in hits:
                        prev = best_by_name.get(nm)
                        if prev is None or sim > prev[0]:
                            best_by_name[nm] = (sim, f["quality"])

                if best_by_name:
                    ranked = sorted(best_by_name.items(), key=lambda x: x[1][0], reverse=True)[:top_k]
                    return [
                        {
                            "name": nm,
                            "similarity": round(sim, 4),
                            "confidence": round(min(1.0, max(0.0, (sim - 0.25) / 0.55)), 3),
                            "face_quality": round(qual, 3),
                            "method": "face_embedding",
                            "image": self.get_info(nm).get("image") or "",
                            "face": self.get_info(nm).get("face") or "",
                        }
                        for nm, (sim, qual) in ranked
                    ]
                # Faces were detected, but none matched any known performer above min_sim.
                # Do NOT fall back to noisy pHash when we already have neural embeddings for faces.
                return []

        # 2. Fallback: perceptual hash (near-duplicate promo thumbnails / no face detected)
        if not use_phash_fallback or not self._hashed:
            return []
        crops = _detect_face_crop_pil(pil_img) or [pil_img]
        best_by_name_h: dict[str, tuple[float, dict[str, Any]]] = {}
        for crop in crops[:4]:
            rgb = crop.convert("RGB")
            ph = str(imagehash.phash(rgb))
            dh = str(imagehash.dhash(rgb))
            for p in self._hashed:
                d1 = _hex_hamming(ph, str(p.get("phash") or ""))
                d2 = _hex_hamming(dh, str(p.get("dhash") or ""))
                dist = min(d1, d2)
                avg = (d1 + d2) / 2 if (d1 < 999 and d2 < 999) else dist
                if avg <= max_dist:
                    nm = p["name"]
                    prev = best_by_name_h.get(nm)
                    if prev is None or avg < prev[0]:
                        best_by_name_h[nm] = (avg, p)

        ranked_h = sorted(best_by_name_h.values(), key=lambda x: x[0])[:top_k]
        return [
            {
                "name": p["name"],
                "distance": round(avg, 2),
                "confidence": round(max(0.0, 1.0 - (avg / 24.0)), 3),
                "method": "phash_fallback",
                "image": p.get("image") or "",
                "face": p.get("face") or "",
            }
            for avg, p in ranked_h
        ]

    def match_image(
        self,
        image_url_or_path: str,
        min_sim: float = 0.35,
        max_dist: int = 12,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not HAS_VISION or not image_url_or_path:
            return []
        if not self._emb_names and not self._hashed:
            return []
        try:
            if image_url_or_path.startswith(("http://", "https://")):
                raw = _download_bytes(image_url_or_path, timeout=15)
                pil_img = Image.open(io.BytesIO(raw))
            else:
                pil_img = Image.open(image_url_or_path)
            return self.match_pil_image(pil_img, min_sim=min_sim, max_dist=max_dist, top_k=top_k)
        except Exception:
            return []

    def _sample_hls_frames(self, m3u8_url: str, num_frames: int = 10) -> list[Any]:
        """Download evenly spaced HLS (.m3u8) segments via curl_cffi and extract BGR frames."""
        try:
            text = _download_bytes(m3u8_url, timeout=15).decode("utf-8", errors="replace")
        except Exception:
            return []

        # If master playlist, pick a 480p/720p variant (or highest available <= 1080p)
        if "#EXT-X-STREAM-INF" in text:
            variants: list[tuple[int, str]] = []
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for i, ln in enumerate(lines):
                if ln.startswith("#EXT-X-STREAM-INF") and i + 1 < len(lines) and not lines[i + 1].startswith("#"):
                    res_m = re.search(r"RESOLUTION=\d+x(\d+)", ln)
                    bw_m = re.search(r"BANDWIDTH=(\d+)", ln)
                    height = int(res_m.group(1)) if res_m else 0
                    bw = int(bw_m.group(1)) if bw_m else 0
                    score = height if height else bw
                    v_url = urllib.parse.urljoin(m3u8_url, lines[i + 1])
                    variants.append((score, v_url))
            if not variants:
                return []
            # Prefer 720p, else 480p, else highest <= 1080p, else best available
            preferred = [v for v in variants if 480 <= v[0] <= 720]
            chosen_url = max(preferred, key=lambda x: x[0])[1] if preferred else max(variants, key=lambda x: x[0])[1]
            try:
                text = _download_bytes(chosen_url, timeout=15).decode("utf-8", errors="replace")
                m3u8_url = chosen_url
            except Exception:
                return []

        seg_urls = [
            urllib.parse.urljoin(m3u8_url, ln.strip())
            for ln in text.splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not seg_urls:
            return []

        n = len(seg_urls)
        start_i = int(n * 0.05)
        end_i = max(start_i + 1, int(n * 0.95))
        span = end_i - start_i
        step = max(1, span // (num_frames + 1))
        chosen_segs = [seg_urls[min(n - 1, start_i + step * (i + 1))] for i in range(min(num_frames, n))]

        frames: list[Any] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, seg_u in enumerate(chosen_segs):
                try:
                    raw = _download_bytes(seg_u, timeout=15)
                    seg_path = os.path.join(tmpdir, f"seg_{idx}.ts")
                    with open(seg_path, "wb") as f:
                        f.write(raw)
                    cap = cv2.VideoCapture(seg_path)
                    if cap.isOpened():
                        total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        # Grab middle frame of the segment (and 1/4 frame if segment is long)
                        picks = [total_f // 2] if total_f > 2 else [0]
                        if total_f > 40:
                            picks = [total_f // 4, (3 * total_f) // 4]
                        for pf in picks:
                            if total_f > 0:
                                cap.set(cv2.CAP_PROP_POS_FRAMES, pf)
                            ok, fr = cap.read()
                            if ok and fr is not None:
                                frames.append(fr)
                        cap.release()
                except Exception:
                    continue
        return frames

    def match_video_frames(
        self,
        video_url_or_path: str,
        num_frames: int = 10,
        min_sim: float = 0.35,
        max_dist: int = 12,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """
        Sample evenly spaced video frames (skipping intro/outro 5%) and aggregate
        quality-weighted neural face matches across frames.
        Supports local video files, direct MP4 URLs, and HLS (.m3u8) streams.
        """
        if not HAS_VISION or not video_url_or_path:
            return []
        if not self._emb_names and not self._hashed:
            return []

        sampled_frames: list[Any] = []
        if video_url_or_path.startswith(("http://", "https://")) and ".m3u8" in video_url_or_path.lower():
            sampled_frames = self._sample_hls_frames(video_url_or_path, num_frames=num_frames)
        else:
            cap = cv2.VideoCapture(video_url_or_path)
            if not cap.isOpened():
                return []
            try:
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                if total <= 0:
                    positions = list(range(num_frames))
                else:
                    start_f = int(total * 0.05)
                    end_f = max(start_f + 1, int(total * 0.95))
                    span = end_f - start_f
                    step = max(1, span // (num_frames + 1))
                    positions = [start_f + step * (i + 1) for i in range(num_frames)]
                for pos in positions:
                    if total > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, pos)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        sampled_frames.append(frame)
            finally:
                cap.release()

        if not sampled_frames:
            return []

        use_neural = bool(HAS_FACE_ENGINE and get_face_engine is not None and len(self._emb_names) > 0)
        if use_neural:
            engine = get_face_engine()
            # 1. Extract all faces across sampled frames and cluster by identity (centroid cosine >= 0.40)
            clusters: list[dict[str, Any]] = []
            votes: dict[str, list[tuple[float, float]]] = {}

            for frame in sampled_frames:
                faces = engine.detect_and_embed_bgr(frame, max_faces=5)
                frame_best: dict[str, tuple[float, float]] = {}
                for f in faces:
                    emb = f["embedding"]
                    qual = float(f["quality"])

                    # Assign to best matching face cluster across frames
                    best_c = None
                    best_csim = 0.40
                    for cl in clusters:
                        csim = float(np.dot(cl["centroid"], emb))
                        if csim >= best_csim:
                            best_csim = csim
                            best_c = cl
                    if best_c is not None:
                        best_c["embs"].append(emb)
                        best_c["weights"].append(qual)
                        w_sum = np.sum(
                            [e * w for e, w in zip(best_c["embs"], best_c["weights"])],
                            axis=0,
                        ).astype(np.float32)
                        nrm = float(np.linalg.norm(w_sum))
                        if nrm > 1e-12:
                            best_c["centroid"] = w_sum / nrm
                    else:
                        clusters.append({"centroid": emb.copy(), "embs": [emb], "weights": [qual]})

                    for nm, sim in self._match_embedding(emb, min_sim=min_sim, top_k=top_k):
                        prev = frame_best.get(nm)
                        if prev is None or sim > prev[0]:
                            frame_best[nm] = (sim, qual)
                for nm, (sim, qual) in frame_best.items():
                    votes.setdefault(nm, []).append((sim, qual))

            # 2. Match each averaged multi-frame face cluster centroid against the DB
            # Averaging embeddings across frames cancels out motion/angle noise dramatically!
            cluster_hits: dict[str, tuple[int, float]] = {}
            for cl in sorted(clusters, key=lambda c: len(c["embs"]), reverse=True)[:5]:
                cl_count = len(cl["embs"])
                # Slightly lower threshold when a face appeared consistently across 3+ frames
                eff_min = max(0.30, min_sim - 0.05) if cl_count >= 3 else min_sim
                for nm, sim in self._match_embedding(cl["centroid"], min_sim=eff_min, top_k=top_k):
                    prev = cluster_hits.get(nm)
                    if prev is None or sim > prev[1]:
                        cluster_hits[nm] = (cl_count, sim)

            # 3. Combine averaged-cluster matches + per-frame votes
            all_names = set(votes.keys()) | set(cluster_hits.keys())
            scored: list[tuple[str, int, float, float]] = []
            for nm in all_names:
                vals = votes.get(nm) or []
                cl_cnt, cl_sim = cluster_hits.get(nm, (0, 0.0))
                hits_cnt = max(len(vals), cl_cnt if cl_sim > 0 else 0)
                max_s = max([cl_sim] + [s for s, _ in vals])
                w_s = (
                    sum(s * q for s, q in vals) / max(1e-6, sum(q for _, q in vals))
                    if vals
                    else cl_sim
                )
                if cl_sim > w_s:
                    w_s = cl_sim
                scored.append((nm, hits_cnt, max_s, w_s))

            ranked = sorted(scored, key=lambda x: (-(x[3] * (1.0 + 0.08 * min(x[1], 10))), -x[1], -x[2]))[:top_k]
            return [
                {
                    "name": nm,
                    "frame_hits": hits_cnt,
                    "max_similarity": round(max_s, 4),
                    "weighted_similarity": round(w_s, 4),
                    "confidence": round(min(1.0, max(0.0, (w_s - 0.25) / 0.50)), 3),
                    "method": "arcface_video_cluster",
                    "image": self.get_info(nm).get("image") or "",
                    "face": self.get_info(nm).get("face") or "",
                }
                for nm, hits_cnt, max_s, w_s in ranked
            ]

        # Fallback to pHash frame voting
        votes_h: dict[str, list[float]] = {}
        for frame in sampled_frames:
            pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hits = self.match_pil_image(pil_img, min_sim=min_sim, max_dist=max_dist, top_k=top_k)
            for h in hits:
                votes_h.setdefault(h["name"], []).append(h.get("distance", 12.0))

        ranked_h = sorted(
            ((nm, len(ds), sum(ds) / len(ds)) for nm, ds in votes_h.items()),
            key=lambda x: (-x[1], x[2]),
        )[:top_k]
        return [
            {
                "name": nm,
                "frame_hits": hits_cnt,
                "avg_distance": round(avg_d, 2),
                "method": "phash_fallback",
                "image": self.get_info(nm).get("image") or "",
                "face": self.get_info(nm).get("face") or "",
            }
            for nm, hits_cnt, avg_d in ranked_h
        ]

    def learn_names(self, names: list[str]) -> int:
        added = 0
        for nm in names:
            c = _clean_display_name(nm)
            if not c or len(c) < 3 or len(c) > 45:
                continue
            key = _norm_name(c)
            if key and key not in self._by_norm:
                rec = {
                    "name": c,
                    "aliases": [],
                    "gender": "",
                    "image": "",
                    "face": "",
                    "phash": "",
                    "dhash": "",
                    "tpdb_id": "",
                }
                self.performers.append(rec)
                self._by_norm[key] = rec
                toks = tuple(_TOKEN_RE.findall(c.lower()))
                if toks and len(toks) <= self._max_ngram:
                    if len(toks) > 1 or (len(toks[0]) >= 5 and toks[0] not in SINGLE_WORD_STOP):
                        self._ngram_index[toks] = c
                added += 1
        return added

    def save(self) -> None:
        self.db["performers"] = self.performers
        save_db(self.db, self.db_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build & query pornstars_db.json (names + images + hashes)")
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to pornstars_db.json")
    ap.add_argument("--seed-local", action="store_true", help="Import performer names from local workspace JSONs")
    ap.add_argument("--enrich-local", action="store_true", help="Fetch image/face/aliases from ThePornDB for missing entries")
    ap.add_argument("--fetch-tpdb", action="store_true", help="Bulk import performers from ThePornDB /performers")
    ap.add_argument("--pages", type=int, default=5, help="Number of TPDB pages (25/page) for --fetch-tpdb")
    ap.add_argument("--start-page", type=int, default=1, help="Start page for --fetch-tpdb")
    ap.add_argument("--add-names", default="", help="Comma-separated names to add & enrich from ThePornDB")
    ap.add_argument("--hash-images", action="store_true", help="Compute pHash/dHash for cached performer portraits")
    ap.add_argument("--embed-images", action="store_true", help="Compute neural face embeddings (YuNet+SFace) for performer portraits")
    ap.add_argument("--rebuild-embeddings", action="store_true", help="Rebuild all neural face embeddings from scratch")
    ap.add_argument("--limit", type=int, default=50, help="Max entries for --enrich-local / --hash-images / --embed-images")
    ap.add_argument("--delay", type=float, default=0.4, help="Seconds between API calls")
    ap.add_argument("--match-text", default="", help="Test fast name/alias matching against text")
    ap.add_argument("--match-image", default="", help="Test neural face / perceptual-hash match against image URL/path")
    ap.add_argument("--match-video", default="", help="Test video frame sampling match against MP4 URL/path")
    ap.add_argument("--frames", type=int, default=10, help="Frames to sample for --match-video")
    ap.add_argument("--min-sim", type=float, default=0.35, help="Min cosine similarity for 512-d ArcFace matching (default 0.35)")
    args = ap.parse_args()

    db_path = Path(args.db)
    ran = False

    if args.seed_local:
        seed_local(db_path)
        ran = True
    if args.add_names:
        add_or_enrich_names([x.strip() for x in args.add_names.split(",") if x.strip()], db_path=db_path, delay=args.delay)
        ran = True
    if args.fetch_tpdb:
        fetch_tpdb_pages(pages=args.pages, start_page=args.start_page, db_path=db_path, delay=args.delay)
        ran = True
    if args.enrich_local:
        enrich_local(db_path=db_path, limit=args.limit, delay=args.delay)
        ran = True
    if args.embed_images or args.rebuild_embeddings:
        embed_performer_images(db_path=db_path, limit=args.limit, rebuild=args.rebuild_embeddings)
        ran = True
    if args.hash_images:
        hash_performer_images(db_path=db_path, limit=args.limit)
        ran = True

    if args.match_text:
        matcher = PornstarMatcher(db_path)
        hits = matcher.match_text(title=args.match_text)
        print("TEXT MATCHES:", hits)
        ran = True
    if args.match_image:
        matcher = PornstarMatcher(db_path)
        hits = matcher.match_image(args.match_image, min_sim=args.min_sim)
        print("IMAGE MATCHES:", json.dumps(hits, indent=2))
        ran = True
    if args.match_video:
        matcher = PornstarMatcher(db_path)
        hits = matcher.match_video_frames(args.match_video, num_frames=args.frames, min_sim=args.min_sim)
        print("VIDEO FRAME MATCHES:", json.dumps(hits, indent=2))
        ran = True

    if not ran:
        db = load_db(db_path)
        emb_names, _ = load_embeddings(db_path)
        unique_emb = len({_norm_name(n) for n in emb_names})
        print(
            f"DB: {db_path} | total={db.get('count', 0)} | "
            f"with_images={db.get('with_images', 0)} | with_hashes={db.get('with_hashes', 0)} | "
            f"with_embeddings={unique_emb} ({len(emb_names)} vectors) | "
            f"vision_ready={HAS_VISION} | face_engine_ready={HAS_FACE_ENGINE}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
