"""FastAPI backend for local face-based photo sorting and upload lookup."""
from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .db import get_conn, get_setting, init_db, utc_now
from .engine import FaceEngine, InsightFaceEngine
from .pipeline import (
    cluster_faces,
    export_sorted_folders,
    identify_face,
    rename_person,
    scan_directory,
)

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
BASE_DIR = Path(__file__).resolve().parent.parent


class ScanRequest(BaseModel):
    source_dir: str = Field(..., min_length=1)
    output_dir: str | None = None
    threshold: float = Field(0.45, ge=0.1, le=0.95)
    mode: Literal["symlink", "copy"] = "symlink"


class ClusterRequest(BaseModel):
    threshold: float = Field(0.45, ge=0.1, le=0.95)


class ExportRequest(BaseModel):
    output_dir: str = Field(..., min_length=1)
    mode: Literal["symlink", "copy"] = "symlink"


class RenameRequest(BaseModel):
    label: str = Field(..., max_length=60)


def problem(status: int, title: str, detail: str, instance: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content={
            "type": f"about:blank#{status}",
            "title": title,
            "status": status,
            "detail": detail,
            "instance": instance,
        },
    )


def create_app(
    data_dir: Path | None = None,
    engine: FaceEngine | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    resolved_data = (data_dir or BASE_DIR / "data").resolve()
    db_path = resolved_data / "facesorter.db"
    thumbs_dir = resolved_data / "thumbs"
    resolved_static = (static_dir or BASE_DIR / "static").resolve()
    init_db(db_path)

    face_engine: FaceEngine = engine or InsightFaceEngine()
    app = FastAPI(title="FaceSort Local API", version="1.0.0")
    app.state.db_path = db_path
    app.state.thumbs_dir = thumbs_dir
    app.state.engine = face_engine

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        with get_conn(db_path) as conn:
            photos = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
            indexed = conn.execute(
                "SELECT COUNT(*) FROM photos WHERE status IN ('indexed', 'no_face')"
            ).fetchone()[0]
            faces = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            people = conn.execute("SELECT COUNT(*) FROM people").fetchone()[0]
            no_faces = conn.execute(
                "SELECT COUNT(*) FROM photos WHERE status = 'no_face'"
            ).fetchone()[0]
            settings = {
                "source_dir": get_setting(conn, "source_dir", ""),
                "output_dir": get_setting(conn, "output_dir", ""),
                "threshold": float(get_setting(conn, "threshold", "0.45") or 0.45),
                "sort_mode": get_setting(conn, "sort_mode", "symlink"),
            }
        return {
            "status": "ok",
            "engine": getattr(face_engine, "name", "custom"),
            "max_side": getattr(face_engine, "max_side", None),
            "min_det_score": getattr(face_engine, "min_det_score", None),
            "counts": {
                "photos": photos,
                "indexed": indexed,
                "faces": faces,
                "people": people,
                "no_faces": no_faces,
            },
            "settings": settings,
        }

    @app.post("/api/v1/scans", status_code=202)
    def start_scan(payload: ScanRequest, request: Request):
        src = Path(payload.source_dir).expanduser().resolve()
        if not src.exists() or not src.is_dir():
            return problem(400, "Invalid source directory", f"Directory does not exist: {src}", request.url.path)

        job_id = uuid.uuid4().hex[:12]
        with get_conn(db_path) as conn:
            conn.execute(
                "INSERT INTO scan_jobs (id, source_dir, status, started_at) VALUES (?, ?, 'running', ?)",
                (job_id, str(src), utc_now()),
            )

        def _worker() -> None:
            try:
                scan_directory(db_path, thumbs_dir, face_engine, src, job_id, threshold=payload.threshold)
                if payload.output_dir:
                    export_sorted_folders(db_path, Path(payload.output_dir).expanduser(), mode=payload.mode)
            except Exception as exc:
                with get_conn(db_path) as conn:
                    conn.execute(
                        "UPDATE scan_jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
                        (str(exc)[:500], utc_now(), job_id),
                    )

        threading.Thread(target=_worker, daemon=True).start()
        return JSONResponse(
            status_code=202,
            headers={"Location": f"/api/v1/scans/{job_id}"},
            content={"id": job_id, "status": "running", "source_dir": str(src)},
        )

    @app.get("/api/v1/scans/{job_id}")
    def get_scan(job_id: str, request: Request):
        with get_conn(db_path) as conn:
            row = conn.execute("SELECT * FROM scan_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return problem(404, "Scan job not found", f"No scan job with id '{job_id}'.", request.url.path)
        return dict(row)

    @app.post("/api/v1/cluster")
    def recluster(payload: ClusterRequest):
        return cluster_faces(db_path, similarity_threshold=payload.threshold)

    @app.post("/api/v1/export")
    def export_folders(payload: ExportRequest, request: Request):
        out = Path(payload.output_dir).expanduser().resolve()
        try:
            return export_sorted_folders(db_path, out, mode=payload.mode)
        except Exception as exc:
            return problem(400, "Export failed", str(exc), request.url.path)

    @app.get("/api/v1/people")
    def list_people(
        limit: int = Query(50, ge=1, le=200),
        offset: int = Query(0, ge=0),
        search: str = Query("", max_length=60),
    ) -> dict[str, Any]:
        with get_conn(db_path) as conn:
            params: list[Any] = []
            where = ""
            if search.strip():
                where = "WHERE COALESCE(p.label, '') LIKE ? OR p.folder_name LIKE ?"
                like = f"%{search.strip()}%"
                params.extend([like, like])

            total = conn.execute(f"SELECT COUNT(*) FROM people p {where}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT p.id, p.person_index, p.label, p.folder_name, p.cover_face_id, "
                f"COUNT(DISTINCT f.photo_id) AS photo_count "
                f"FROM people p LEFT JOIN faces f ON f.person_id = p.id "
                f"{where} "
                f"GROUP BY p.id ORDER BY p.person_index ASC LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        data = [
            {
                "id": int(r["id"]),
                "person_index": int(r["person_index"]),
                "label": r["label"],
                "folder_name": str(r["folder_name"]),
                "photo_count": int(r["photo_count"]),
                "cover_url": f"/api/v1/media/thumb/{r['cover_face_id']}" if r["cover_face_id"] else None,
            }
            for r in rows
        ]
        return {"data": data, "total": total, "limit": limit, "offset": offset}

    @app.get("/api/v1/people/{person_id}")
    def get_person(person_id: int, request: Request):
        with get_conn(db_path) as conn:
            person = conn.execute(
                "SELECT id, person_index, label, folder_name, cover_face_id FROM people WHERE id = ?",
                (person_id,),
            ).fetchone()
            if not person:
                return problem(404, "Person not found", f"No person with id {person_id}.", request.url.path)
            photos = conn.execute(
                "SELECT DISTINCT ph.id, ph.filename, ph.path, ph.width, ph.height, MAX(f.similarity) AS similarity "
                "FROM photos ph JOIN faces f ON f.photo_id = ph.id "
                "WHERE f.person_id = ? GROUP BY ph.id ORDER BY similarity DESC, ph.id ASC",
                (person_id,),
            ).fetchall()
            out_dir = get_setting(conn, "output_dir", "")
        return {
            "id": int(person["id"]),
            "person_index": int(person["person_index"]),
            "label": person["label"],
            "folder_name": str(person["folder_name"]),
            "folder_path": str(Path(out_dir) / str(person["folder_name"])) if out_dir else None,
            "cover_url": f"/api/v1/media/thumb/{person['cover_face_id']}"
            if person["cover_face_id"]
            else None,
            "photos": [
                {
                    "id": int(ph["id"]),
                    "filename": str(ph["filename"]),
                    "path": str(ph["path"]),
                    "width": ph["width"],
                    "height": ph["height"],
                    "similarity": ph["similarity"],
                    "url": f"/api/v1/media/photo/{int(ph['id'])}",
                }
                for ph in photos
            ],
        }

    @app.patch("/api/v1/people/{person_id}")
    def patch_person(person_id: int, payload: RenameRequest, request: Request):
        updated = rename_person(db_path, person_id, payload.label)
        if not updated:
            return problem(404, "Person not found", f"No person with id {person_id}.", request.url.path)
        return updated

    @app.get("/api/v1/photos/no-face")
    def list_no_face_photos() -> dict[str, Any]:
        with get_conn(db_path) as conn:
            rows = conn.execute(
                "SELECT id, filename, path, width, height FROM photos WHERE status = 'no_face' ORDER BY id ASC"
            ).fetchall()
        return {
            "data": [
                {
                    "id": int(r["id"]),
                    "filename": str(r["filename"]),
                    "path": str(r["path"]),
                    "width": r["width"],
                    "height": r["height"],
                    "url": f"/api/v1/media/photo/{int(r['id'])}",
                }
                for r in rows
            ]
        }

    @app.post("/api/v1/identify")
    async def identify(
        request: Request,
        file: UploadFile = File(...),
        min_similarity: float = Query(0.35, ge=0.1, le=0.95),
        top_k: int = Query(5, ge=1, le=20),
    ):
        data = await file.read()
        if not data:
            return problem(400, "Empty file", "Uploaded image is empty.", request.url.path)
        if len(data) > MAX_UPLOAD_BYTES:
            return problem(413, "File too large", "Maximum upload size is 20 MB.", request.url.path)
        try:
            return identify_face(db_path, face_engine, data, top_k=top_k, min_similarity=min_similarity)
        except Exception as exc:
            return problem(400, "Could not analyze image", str(exc), request.url.path)

    @app.get("/api/v1/media/photo/{photo_id}")
    def serve_photo(photo_id: int, request: Request):
        with get_conn(db_path) as conn:
            row = conn.execute("SELECT path FROM photos WHERE id = ?", (photo_id,)).fetchone()
        if not row:
            return problem(404, "Photo not found", f"No photo with id {photo_id}.", request.url.path)
        p = Path(row["path"]).resolve()
        if not p.exists() or not p.is_file():
            return problem(404, "File missing on disk", "Original photo was moved or deleted.", request.url.path)
        return FileResponse(p)

    @app.get("/api/v1/media/thumb/{face_id}")
    def serve_thumb(face_id: int, request: Request):
        with get_conn(db_path) as conn:
            row = conn.execute("SELECT thumb_path FROM faces WHERE id = ?", (face_id,)).fetchone()
        if not row or not row["thumb_path"]:
            return problem(404, "Thumbnail not found", f"No thumbnail for face {face_id}.", request.url.path)
        p = Path(row["thumb_path"]).resolve()
        if thumbs_dir not in p.parents or not p.exists():
            return problem(404, "Thumbnail missing", "Thumbnail file is not available.", request.url.path)
        return FileResponse(p, media_type="image/jpeg")

    if resolved_static.exists():
        app.mount("/", StaticFiles(directory=str(resolved_static), html=True), name="static")

    return app


app = create_app()
