r"""
match.py — Simple CLI to Identify Models from Any Image or Video (Local File or URL)

Auto-detects whether the target is an image (jpg/png/webp/etc.) or a video
(mp4/mkv/webm/mov/avi/m3u8) and runs 512-d ArcFace + YuNet face recognition
against `pornstars_db.json` + `pornstars_db_embeddings.npz`.

Usage:
  # Identify from an image URL or local file:
  python match.py "https://example.com/photo.jpg"
  python match.py "C:\path\to\photo.png"

  # Identify from a video file, MP4 URL, or HLS .m3u8 stream:
  python match.py "C:\path\to\video.mp4" --frames 12
  python match.py "https://example.com/master.m3u8" --frames 15

  # Show database stats:
  python match.py --stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from embed_all_models import print_stats
from pornstar_db import DEFAULT_DB_PATH, PornstarMatcher

_VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".mov", ".avi", ".flv", ".wmv", ".m4v", ".ts", ".m3u8")


def _is_video_target(target: str) -> bool:
    low = target.lower()
    if ".m3u8" in low:
        return True
    path = urlparse(low).path if low.startswith(("http://", "https://")) else low
    return path.endswith(_VIDEO_EXTS)


def main() -> int:
    ap = argparse.ArgumentParser(description="Identify models from an image or video (URL or local file)")
    ap.add_argument("target", nargs="?", default="", help="Image or video URL / local file path")
    ap.add_argument("--type", choices=("auto", "image", "video"), default="auto", help="Force image or video mode")
    ap.add_argument("--frames", type=int, default=12, help="Frames/segments to sample for videos (default 12)")
    ap.add_argument("--min-sim", type=float, default=0.35, help="Min 512-d ArcFace cosine similarity (default 0.35)")
    ap.add_argument("--top-k", type=int, default=3, help="Max matches to return (default 3)")
    ap.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to pornstars_db.json")
    ap.add_argument("--stats", action="store_true", help="Print database and embedding stats")
    args = ap.parse_args()

    db_path = Path(args.db)
    if args.stats or not args.target:
        print_stats(db_path)
        return 0

    matcher = PornstarMatcher(db_path)
    is_vid = (args.type == "video") or (args.type == "auto" and _is_video_target(args.target))

    if is_vid:
        hits = matcher.match_video_frames(
            args.target,
            num_frames=args.frames,
            min_sim=args.min_sim,
            top_k=args.top_k,
        )
        print("VIDEO MATCHES:", json.dumps(hits, indent=2, ensure_ascii=False))
    else:
        hits = matcher.match_image(
            args.target,
            min_sim=args.min_sim,
            top_k=args.top_k,
        )
        print("IMAGE MATCHES:", json.dumps(hits, indent=2, ensure_ascii=False))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
