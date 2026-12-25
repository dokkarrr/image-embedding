# imagevidematching

Standalone **Image & Video Model Identification** toolkit powered by **YuNet** (5-point landmark face detection) + **512-d ArcFace ResNet-50** (`w600k_r50.onnx`) with multi-frame video face clustering and HLS `.m3u8` support.

## Files
- `match.py` — Simple one-command CLI for identifying models from any picture or video (URL or local file).
- `face_engine.py` — YuNet 5-point landmark alignment + 512-d ArcFace ResNet-50 engine.
- `pornstar_db.py` — Database & `PornstarMatcher` (image, video, HLS `.m3u8`, text matching).
- `embed_all_models.py` — High-speed multi-threaded 512-d ArcFace embedding builder.
- `pornstars_db.json` — Performer database (`6,505` performers with image URLs).
- `pornstars_db_embeddings.npz` — Precomputed face embedding vectors.
- `models/` — Local ONNX models (`face_detection_yunet_2023mar.onnx`, `w600k_r50.onnx`).

## Quick Usage

```powershell
cd c:\Users\un\Desktop\odult\matchingporndb\imagevidematching

# 1. Check DB & embedding status
python match.py --stats

# 2. Rebuild embeddings into 512-d ArcFace (run once after upgrading from 128-d SFace)
python embed_all_models.py --rebuild --workers 16

# 3. Identify a model from an image URL or local file
python match.py "https://example.com/photo.jpg"
python match.py "C:\path\to\photo.jpg"

# 4. Identify a model from a local video, MP4 URL, or HLS .m3u8 stream
python match.py "C:\path\to\video.mp4" --frames 12
python match.py "https://example.com/master.m3u8" --frames 15

# 5. Add a new performer and embed them
python pornstar_db.py --add-names "Performer Name"
python embed_all_models.py --workers 16
```
