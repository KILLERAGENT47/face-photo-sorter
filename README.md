# FaceIndex — Local Photo Recognition & Face Sorter

A privacy-first local photo organizer that scans folders on your PC, detects and groups every face with an index number (`0001_Unknown`, `0002_Alice`, ...), creates folder links (or copies) so group photos appear inside every matched person's folder, and lets you upload any face photo to see who it is and browse all photos inside their folder.

## Features
- **Local-only processing**: Runs on CPU via **InsightFace** (`SCRFD` detector + `ArcFace` embeddings) and **ONNX Runtime** — no cloud uploads, no CMake/dlib compiler required.
- **Incremental scan cache**: Stores file stats (`size_bytes`, `mtime`) and 512-d face embeddings in SQLite (`data/facesorter.db`), so re-scanning a folder skips unchanged photos.
- **Automatic indexed folders**: Clusters embeddings with `DBSCAN(metric="cosine")` and places photos into `<output>/0001_<name>/` using symlinks (default, saves disk space) or copies. Photos with no faces go to `0000_No_Faces/`.
- **Upload face to identify**: Drop any image in the **Find by face** tab to match against indexed faces and view all photos containing that person.
- **Rename & preserve labels**: Rename any person index from the UI to rename their folder on disk; re-clustering preserves labeled people when centroids match.

## Run Locally

### Option 1: Sort a specific folder directly (CLI)
Pass any folder (for example `a`) and all images inside it run straight through scan, clustering, and indexed folder export:
```bash
python3 run.py --folder /path/to/a
```
By default, sorted folders are written to `/path/to/a_sorted`. You can customize it:
```bash
python3 run.py --folder /path/to/a --output /path/to/out --mode copy --threshold 0.45
python3 run.py --folder /path/to/a --serve   # sort folder 'a', then launch the web UI
```

### Option 2: Web UI server
```bash
cd face-photo-sorter
pip install -r requirements.txt
python3 run.py
```
Then open `http://127.0.0.1:8000` in your browser.

> First scan downloads the lightweight InsightFace `buffalo_sc` model weights locally to `~/.insightface`. Use `--model buffalo_l` (or `FACEINDEX_MODEL=buffalo_l`) when you want higher accuracy on side profiles or older photos.

## Lightweight Model & Repo Comparison (Pros & Cons)
| Option / Repo | What it does | Pros | Cons |
| --- | --- | --- | --- |
| [`insightface` `buffalo_sc`](https://github.com/deepinsight/insightface) (**default**) | SCRFD-500M detector + MobileFaceNet ArcFace recognizer | Tiny footprint, Detection+Recognition only (no gender/age/3D landmark overhead), runs directly in ONNX Runtime CPU, ~10× lighter than `buffalo_l` | Slightly lower recall on hard profile views, age gaps, and small/blurry faces (`IJB-C TAR@FAR=1e-4`: ~90–93% vs ~95–96%) |
| [`insightface` `buffalo_l`](https://github.com/deepinsight/insightface) | SCRFD-10G detector + ResNet-50 ArcFace recognizer | Stronger matching ratio on profiles, lighting, and large galleries (`--model buffalo_l`) | ~10× heavier download and slower per-photo CPU inference |
| [`ShiqiYu/YuNet`](https://github.com/ShiqiYu/YuNet) + SFace ([`opencv_zoo`](https://github.com/opencv/opencv_zoo)) | OpenCV DNN detector (~230 KB) + SFace recognizer (~37 MB) | Ultra-light pure CPU OpenCV pipeline, no PyTorch | Separate `.onnx` downloads needed, 128-d embeddings (incompatible with 512-d ArcFace DB), lower matching accuracy |
| [`Ultra-Light-Fast-Generic-Face-Detector-1MB`](https://github.com/linzaer/ultra-light-fast-generic-face-detector-1mb) | ~1 MB FP32 (~300 KB INT8) face detector | ~90–109 MFLOPs at 320×240, great as a fast edge detector | Detection only (no landmarks, no face recognition embeddings), still needs a recognizer |

## Efficiency Optimizations Built In
- **Detection + Recognition only (`allowed_modules`)**: skips loading/running gender, age, and 3D landmark sub-models.
- **Pre-resize (`--max-side 1280`)**: downscales huge camera photos before CPU detection and maps bounding boxes back to original resolution.
- **Single-decode scan**: decodes each image once and reuses it for both inference and thumbnail cropping.
- **Batched SQLite commits**: reuses one DB connection per scan and commits every 25 photos instead of 3–4 connections per photo.
- **Vectorized matching ratio**: `identify_face` scores all stored L2-normalized embeddings with one NumPy matrix multiply (`matrix @ q_vec`) and fetches photo rows only for the top matches.

## Run Tests
```bash
python3 -m unittest discover -s tests -v
```

## Reference GitHub Repositories
- [deepinsight/insightface](https://github.com/deepinsight/insightface) — SCRFD + ArcFace models and local album clustering workflow.
- [ChuckBuilds/FaceSorter](https://github.com/ChuckBuilds/FaceSorter) — Local CPU InsightFace photo sorter with cached SQLite fingerprints and group-photo export.
- [DarthAmk97/SortMoments](https://github.com/DarthAmk97/SortMoments) — InsightFace-based event photo organizer.
- [serengil/deepface](https://github.com/serengil/deepface) — Alternative Python face recognition framework.
- [ageitgey/face_recognition](https://github.com/ageitgey/face_recognition) — Classic dlib-based Python face recognition reference.

## API Overview
- `GET /api/v1/health` — library counts, engine name, saved settings.
- `POST /api/v1/scans` — start background scan + clustering (`202 Accepted`).
- `GET /api/v1/scans/{job_id}` — poll scan progress.
- `POST /api/v1/cluster` — re-cluster cached embeddings with a new similarity threshold.
- `POST /api/v1/export` — materialize indexed person folders (`symlink` or `copy`).
- `GET /api/v1/people` — list indexed people (supports `search`, `limit`, `offset`).
- `GET /api/v1/people/{person_id}` — view a person's photos and folder path.
- `PATCH /api/v1/people/{person_id}` — rename a person and rename their output folder.
- `POST /api/v1/identify` — upload a face photo and get ranked matches with all their photos.
