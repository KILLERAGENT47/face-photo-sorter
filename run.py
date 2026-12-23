"""Launcher for FaceIndex: run the web UI or sort a specific folder via CLI."""
from __future__ import annotations

import argparse
import sys
import uuid
from pathlib import Path

from backend.db import get_conn, init_db, utc_now
from backend.engine import InsightFaceEngine
from backend.pipeline import export_sorted_folders, scan_directory

BASE_DIR = Path(__file__).resolve().parent


def run_folder_pipeline(
    folder: Path,
    output: Path | None = None,
    threshold: float = 0.45,
    mode: str = "symlink",
    model: str = "buffalo_sc",
    max_side: int = 1280,
    min_det_score: float = 0.5,
    data_dir: Path | None = None,
    engine=None,
) -> dict:
    src = folder.expanduser().resolve()
    if not src.exists() or not src.is_dir():
        raise FileNotFoundError(f"Folder does not exist: {src}")

    out = (output.expanduser().resolve() if output else src.parent / f"{src.name}_sorted")
    resolved_data = (data_dir or BASE_DIR / "data").resolve()
    db_path = resolved_data / "facesorter.db"
    thumbs_dir = resolved_data / "thumbs"
    init_db(db_path)

    job_id = uuid.uuid4().hex[:12]
    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO scan_jobs (id, source_dir, status, started_at) VALUES (?, ?, 'running', ?)",
            (job_id, str(src), utc_now()),
        )

    face_engine = engine or InsightFaceEngine(
        model_name=model,
        max_side=max_side,
        min_det_score=min_det_score,
    )
    scan_res = scan_directory(db_path, thumbs_dir, face_engine, src, job_id, threshold=threshold)
    export_res = export_sorted_folders(db_path, out, mode=mode)
    return {**scan_res, **export_res}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="FaceIndex — local face recognition photo sorter"
    )
    parser.add_argument(
        "--folder",
        type=Path,
        help="Run the sorting pipeline directly on all images in this folder (e.g. --folder ./a)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output folder for indexed person folders (default: <folder>_sorted)",
    )
    parser.add_argument(
        "--mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="Place photos via symlink (default) or copy",
    )
    parser.add_argument(
        "--model",
        choices=("buffalo_sc", "buffalo_s", "buffalo_l"),
        default="buffalo_sc",
        help="InsightFace pack: buffalo_sc (lightest/fastest default), buffalo_s, or buffalo_l (highest accuracy)",
    )
    parser.add_argument(
        "--max-side",
        type=int,
        default=1280,
        help="Downscale images larger than this side before CPU detection (0 disables)",
    )
    parser.add_argument(
        "--min-det-score",
        type=float,
        default=0.5,
        help="Minimum face detection confidence to embed and cluster (default: 0.5)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.45,
        help="Cosine similarity threshold for grouping faces (default: 0.45)",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Start the web UI server after sorting --folder",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    if args.folder is not None:
        try:
            res = run_folder_pipeline(
                args.folder,
                output=args.output,
                threshold=args.threshold,
                mode=args.mode,
                model=args.model,
                max_side=args.max_side,
                min_det_score=args.min_det_score,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            f"Sorted {res['processed_files']} photos ({res['faces_found']} faces) "
            f"into {res['people_count']} person folders at {res['output_dir']} "
            f"(no-face photos: {res['no_face_count']})"
        )
        if not args.serve:
            return 0

    import uvicorn

    uvicorn.run("backend.app:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
