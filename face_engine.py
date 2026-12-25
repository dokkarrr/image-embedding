"""
face_engine.py — Neural Face Detection (YuNet) + 512-d ArcFace ResNet-50 (w600k_r50)

Uses OpenCV YuNet for 5-point landmark face detection and InsightFace's
ArcFace ResNet-50 (`w600k_r50.onnx`, trained on WebFace600K) via ONNXRuntime
for high-accuracy 512-d L2-normalized face embeddings.

Features:
  - Standard InsightFace 112x112 5-point similarity alignment
  - Batched original + horizontal-flip TTA in a single ONNX forward pass
  - Shared thread-safe ONNXRuntime session (low RAM, fast parallel embedding)
  - Quality scoring (detection confidence + face size + Laplacian sharpness)
"""

from __future__ import annotations

import os
import threading
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
ARCFACE_FILENAME = "w600k_r50.onnx"
EMBEDDING_DIM = 512

YUNET_URLS = [
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
]
ARCFACE_URLS = [
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
    "https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
]

# Standard InsightFace / ArcFace 112x112 5-point reference landmarks
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],  # viewer's left eye
        [73.5318, 51.5014],  # viewer's right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # viewer's left mouth corner
        [70.7299, 92.2041],  # viewer's right mouth corner
    ],
    dtype=np.float32,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_ORT_LOCK = threading.Lock()
_SHARED_ORT_SESSION: ort.InferenceSession | None = None
_SHARED_ORT_INPUT: str = ""
_YUNET_PATH_CACHE: Path | None = None


def _download_model(urls: list[str], dest: Path, min_bytes: int = 10_000) -> Path:
    if dest.exists() and dest.stat().st_size > min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    last_err: Exception | None = None
    for url in urls:
        try:
            print(f"  [face_engine] Downloading {dest.name} from {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes)")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            print(f"  [face_engine] Saved {dest.name} ({len(data) / 1024 / 1024:.2f} MB)", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def _get_shared_arcface_session(models_dir: Path = MODELS_DIR) -> tuple[ort.InferenceSession, str]:
    global _SHARED_ORT_SESSION, _SHARED_ORT_INPUT
    if _SHARED_ORT_SESSION is not None:
        return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT
    with _ORT_LOCK:
        if _SHARED_ORT_SESSION is not None:
            return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT
        arc_path = _download_model(ARCFACE_URLS, models_dir / ARCFACE_FILENAME, min_bytes=50_000_000)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.log_severity_level = 3
        sess = ort.InferenceSession(str(arc_path), sess_options=opts, providers=["CPUExecutionProvider"])
        _SHARED_ORT_SESSION = sess
        _SHARED_ORT_INPUT = sess.get_inputs()[0].name
        return _SHARED_ORT_SESSION, _SHARED_ORT_INPUT


def _get_yunet_path(models_dir: Path = MODELS_DIR) -> Path:
    global _YUNET_PATH_CACHE
    if _YUNET_PATH_CACHE is not None and _YUNET_PATH_CACHE.exists():
        return _YUNET_PATH_CACHE
    with _ORT_LOCK:
        _YUNET_PATH_CACHE = _download_model(YUNET_URLS, models_dir / YUNET_FILENAME, min_bytes=10_000)
        return _YUNET_PATH_CACHE


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if norm > 1e-12:
        return v / norm
    return v


def _valid_face_geometry(yunet_row: np.ndarray) -> bool:
    """Reject anatomically impossible YuNet false-positive detections before embedding."""
    fw, fh = float(yunet_row[2]), float(yunet_row[3])
    if fw <= 0 or fh <= 0:
        return False
    aspect = fh / fw
    if aspect < 0.55 or aspect > 2.4:
        return False
    le_x, le_y = float(yunet_row[4]), float(yunet_row[5])
    re_x, re_y = float(yunet_row[6]), float(yunet_row[7])
    nose_y = float(yunet_row[9])
    ml_y, mr_y = float(yunet_row[11]), float(yunet_row[13])

    eye_dist = float(np.hypot(re_x - le_x, re_y - le_y))
    if eye_dist < fw * 0.12 or eye_dist > fw * 0.85:
        return False
    eye_y = 0.5 * (le_y + re_y)
    mouth_y = 0.5 * (ml_y + mr_y)
    if mouth_y <= eye_y + fh * 0.08:
        return False
    if nose_y < eye_y - fh * 0.10 or nose_y > mouth_y + fh * 0.10:
        return False
    return True


def _align_face_112(bgr: np.ndarray, yunet_row: np.ndarray) -> np.ndarray | None:
    """Warp BGR image to standard 112x112 ArcFace aligned crop using YuNet's 5 landmarks."""
    if not _valid_face_geometry(yunet_row):
        return None
    pts = np.array(
        [
            [yunet_row[4], yunet_row[5]],
            [yunet_row[6], yunet_row[7]],
            [yunet_row[8], yunet_row[9]],
            [yunet_row[10], yunet_row[11]],
            [yunet_row[12], yunet_row[13]],
        ],
        dtype=np.float32,
    )
    M, _ = cv2.estimateAffinePartial2D(pts, _ARCFACE_DST, method=cv2.RANSAC, ransacReprojThreshold=100.0)
    if M is None:
        return None
    return cv2.warpAffine(bgr, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)


def _face_sharpness(bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Compute Laplacian variance inside the face bounding box (higher = sharper)."""
    x, y, w, h = box
    h_img, w_img = bgr.shape[:2]
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w_img, x + w)
    y1 = min(h_img, y + h)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return 0.0
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class FaceEngine:
    """YuNet 5-point face detector + 512-d ArcFace ResNet-50 (w600k_r50) recognizer."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        score_threshold: float = 0.78,
        nms_threshold: float = 0.3,
        max_side: int = 1280,
    ):
        self.models_dir = Path(models_dir)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_side = max_side
        self._detector = None
        self._session: ort.InferenceSession | None = None
        self._input_name: str = ""

    def _ensure_loaded(self) -> None:
        if self._detector is not None and self._session is not None:
            return
        yunet_path = _get_yunet_path(self.models_dir)
        self._session, self._input_name = _get_shared_arcface_session(self.models_dir)
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (320, 320),
            self.score_threshold,
            self.nms_threshold,
            5000,
        )

    @staticmethod
    def pil_to_bgr(pil_img: Image.Image) -> np.ndarray:
        rgb = np.array(pil_img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def _resize_for_detection(self, bgr: np.ndarray) -> tuple[np.ndarray, float]:
        h, w = bgr.shape[:2]
        longest = max(h, w)
        if longest <= self.max_side:
            return bgr, 1.0
        scale = self.max_side / float(longest)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _embed_aligned_112(self, aligned_bgr: np.ndarray, use_flip_tta: bool = True) -> np.ndarray:
        rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        normed = (rgb - 127.5) / 127.5
        blob1 = np.transpose(normed, (2, 0, 1))[None, ...].astype(np.float32)
        e1 = _l2_normalize(self._session.run(None, {self._input_name: blob1})[0][0])
        if use_flip_tta:
            blob2 = np.transpose(normed[:, ::-1, :], (2, 0, 1))[None, ...].astype(np.float32)
            e2 = _l2_normalize(self._session.run(None, {self._input_name: blob2})[0][0])
            return _l2_normalize(e1 + e2)
        return e1

    def _refine_small_face_112(
        self,
        bgr: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        """
        For small/low-res faces (< 112px), crop a padded ROI, bicubic-upscale so the
        face is ~200px, and re-run YuNet for much more accurate 5-point landmarks.
        """
        fx, fy, fw, fh = box
        h_img, w_img = bgr.shape[:2]
        pad_x = int(fw * 0.65)
        pad_y = int(fh * 0.65)
        x0 = max(0, fx - pad_x)
        y0 = max(0, fy - pad_y)
        x1 = min(w_img, fx + fw + pad_x)
        y1 = min(h_img, fy + fh + pad_y)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None

        roi = bgr[y0:y1, x0:x1]
        up_scale = min(3.5, 200.0 / float(max(1, min(fw, fh))))
        if up_scale <= 1.25:
            return None

        up_w = int(roi.shape[1] * up_scale)
        up_h = int(roi.shape[0] * up_scale)
        up_roi = cv2.resize(roi, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        self._detector.setInputSize((up_w, up_h))
        _, sub_faces = self._detector.detect(up_roi)
        if sub_faces is None or len(sub_faces) == 0:
            return None

        # Pick the face closest to the ROI center with highest confidence
        cx, cy = up_w * 0.5, up_h * 0.5
        best_row = min(
            sub_faces,
            key=lambda r: (
                float(np.hypot((r[0] + r[2] * 0.5) - cx, (r[1] + r[3] * 0.5) - cy)) / max(1.0, up_w)
                - float(r[14]) * 0.5
            ),
        )
        if float(best_row[14]) < 0.72:
            return None
        return _align_face_112(up_roi, best_row)

    def detect_and_embed_bgr(
        self,
        bgr: np.ndarray,
        min_face_size: int = 28,
        min_sharpness: float = 15.0,
        max_faces: int = 6,
        use_flip_tta: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Detect faces in a BGR image, align each to 112x112 via 5-point landmarks,
        and compute L2-normalized 512-d ArcFace embeddings.
        """
        if bgr is None or bgr.size == 0:
            return []
        self._ensure_loaded()

        img, scale = self._resize_for_detection(bgr)
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return []

        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(img)
        if faces is None or len(faces) == 0:
            return []

        results: list[dict[str, Any]] = []
        for row in faces:
            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            det_score = float(row[14])
            if fw < min_face_size or fh < min_face_size:
                continue

            box = (int(fx), int(fy), int(fw), int(fh))
            sharpness = _face_sharpness(img, box)
            if sharpness < min_sharpness and det_score < 0.85:
                continue

            try:
                aligned = None
                if min(fw, fh) < 112.0:
                    aligned = self._refine_small_face_112(img, box)
                if aligned is None:
                    aligned = _align_face_112(img, row)
                if aligned is None:
                    continue
                emb = self._embed_aligned_112(aligned, use_flip_tta=use_flip_tta)
            except Exception:
                continue

            area_ratio = (fw * fh) / float(max(1, w * h))
            sharp_norm = min(1.0, sharpness / 150.0)
            size_norm = min(1.0, (min(fw, fh) / 112.0))
            quality = 0.50 * det_score + 0.30 * size_norm + 0.20 * sharp_norm

            orig_box = (
                int(fx / scale),
                int(fy / scale),
                int(fw / scale),
                int(fh / scale),
            )
            results.append({
                "embedding": emb,
                "det_score": round(det_score, 4),
                "box": orig_box,
                "area_ratio": round(area_ratio, 4),
                "sharpness": round(sharpness, 1),
                "quality": round(quality, 4),
            })

        results.sort(key=lambda r: (r["quality"], r["det_score"]), reverse=True)
        return results[:max_faces]

    def detect_and_embed_pil(
        self,
        pil_img: Image.Image,
        min_face_size: int = 28,
        min_sharpness: float = 15.0,
        max_faces: int = 6,
        use_flip_tta: bool = True,
    ) -> list[dict[str, Any]]:
        bgr = self.pil_to_bgr(pil_img)
        return self.detect_and_embed_bgr(
            bgr,
            min_face_size=min_face_size,
            min_sharpness=min_sharpness,
            max_faces=max_faces,
            use_flip_tta=use_flip_tta,
        )


_SINGLETON_ENGINE: FaceEngine | None = None


def get_face_engine() -> FaceEngine:
    global _SINGLETON_ENGINE
    if _SINGLETON_ENGINE is None:
        _SINGLETON_ENGINE = FaceEngine()
    return _SINGLETON_ENGINE
