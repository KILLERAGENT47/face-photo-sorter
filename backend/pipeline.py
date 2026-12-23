"""Core photo scanning, face clustering, indexed folder export, and face lookup."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import DBSCAN

from .db import get_conn, get_setting, set_setting, utc_now
from .engine import FaceEngine, l2_normalize, load_rgb_image, save_face_thumbnail

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
UNSORTED_NO_FACE_DIR = "0000_No_Faces"


def sanitize_folder_label(label: str | None) -> str:
    if not label:
        return "Unknown"
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", label.strip()).strip(" .")
    return cleaned[:48] or "Unknown"


def format_folder_name(person_index: int, label: str | None) -> str:
    return f"{person_index:04d}_{sanitize_folder_label(label)}"


def discover_images(source_dir: Path) -> list[Path]:
    found: list[Path] = []
    for root, dirs, files in os.walk(source_dir):
        # Skip hidden dirs and generated output caches to avoid self-indexing loops
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(files):
            p = Path(root) / name
            if p.suffix.lower() in IMAGE_EXTS:
                found.append(p.resolve())
    return found


def scan_directory(
    db_path: Path,
    thumbs_dir: Path,
    engine: FaceEngine,
    source_dir: Path,
    job_id: str,
    threshold: float = 0.45,
    commit_every: int = 25,
) -> dict[str, Any]:
    source_resolved = source_dir.resolve()
    files = discover_images(source_resolved)
    has_detect_image = callable(getattr(engine, "detect_image", None))

    processed = 0
    faces_found = 0
    with get_conn(db_path) as conn:
        set_setting(conn, "source_dir", str(source_resolved))
        conn.execute(
            "UPDATE scan_jobs SET total_files = ? WHERE id = ?", (len(files), job_id)
        )
        conn.commit()

        for img_path in files:
            stat = img_path.stat()
            existing = conn.execute(
                "SELECT id, size_bytes, mtime, status FROM photos WHERE path = ?",
                (str(img_path),),
            ).fetchone()
            if (
                existing
                and existing["size_bytes"] == stat.st_size
                and abs(existing["mtime"] - stat.st_mtime) < 1e-6
                and existing["status"] in ("indexed", "no_face")
            ):
                processed += 1
                if processed % commit_every == 0:
                    conn.execute(
                        "UPDATE scan_jobs SET processed_files = ?, faces_found = ? WHERE id = ?",
                        (processed, faces_found, job_id),
                    )
                    conn.commit()
                continue

            now = utc_now()
            try:
                img_for_crop = None
                if has_detect_image:
                    img_for_crop = load_rgb_image(img_path)
                    width, height = img_for_crop.size
                    detected = engine.detect_image(img_for_crop)
                else:
                    detected, width, height = engine.detect_path(img_path)
                    if detected:
                        img_for_crop = load_rgb_image(img_path)

                status = "indexed" if detected else "no_face"
                conn.execute(
                    "INSERT INTO photos (path, filename, size_bytes, mtime, width, height, status, error, indexed_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?) "
                    "ON CONFLICT(path) DO UPDATE SET "
                    "filename=excluded.filename, size_bytes=excluded.size_bytes, mtime=excluded.mtime, "
                    "width=excluded.width, height=excluded.height, status=excluded.status, "
                    "error=NULL, indexed_at=excluded.indexed_at",
                    (str(img_path), img_path.name, stat.st_size, stat.st_mtime, width, height, status, now),
                )
                photo_id = int(
                    conn.execute("SELECT id FROM photos WHERE path = ?", (str(img_path),)).fetchone()["id"]
                )
                conn.execute("DELETE FROM faces WHERE photo_id = ?", (photo_id,))
                for face in detected:
                    emb = l2_normalize(face.embedding)
                    cur = conn.execute(
                        "INSERT INTO faces (photo_id, bbox_json, det_score, embedding) VALUES (?, ?, ?, ?)",
                        (photo_id, json.dumps(list(face.bbox)), float(face.det_score), emb.tobytes()),
                    )
                    face_id = int(cur.lastrowid)
                    thumb_path = thumbs_dir / f"{face_id}.jpg"
                    if img_for_crop is not None:
                        save_face_thumbnail(img_for_crop, face.bbox, thumb_path)
                        conn.execute(
                            "UPDATE faces SET thumb_path = ? WHERE id = ?",
                            (str(thumb_path), face_id),
                        )
                    faces_found += 1
            except Exception as exc:
                conn.execute(
                    "INSERT INTO photos (path, filename, size_bytes, mtime, status, error, indexed_at) "
                    "VALUES (?, ?, ?, ?, 'error', ?, ?) "
                    "ON CONFLICT(path) DO UPDATE SET status='error', error=excluded.error, indexed_at=excluded.indexed_at",
                    (str(img_path), img_path.name, stat.st_size, stat.st_mtime, str(exc)[:300], now),
                )

            processed += 1
            if processed % commit_every == 0:
                conn.execute(
                    "UPDATE scan_jobs SET processed_files = ?, faces_found = ? WHERE id = ?",
                    (processed, faces_found, job_id),
                )
                conn.commit()

        conn.execute(
            "UPDATE scan_jobs SET processed_files = ?, faces_found = ? WHERE id = ?",
            (processed, faces_found, job_id),
        )

    cluster_result = cluster_faces(db_path, similarity_threshold=threshold)
    with get_conn(db_path) as conn:
        conn.execute(
            "UPDATE scan_jobs SET status = 'succeeded', processed_files = ?, faces_found = ?, finished_at = ? WHERE id = ?",
            (processed, faces_found, utc_now(), job_id),
        )
    return {"processed_files": processed, "faces_found": faces_found, **cluster_result}


def cluster_faces(db_path: Path, similarity_threshold: float = 0.45) -> dict[str, Any]:
    """Cluster cached face embeddings with DBSCAN(cosine) and assign stable index numbers."""
    threshold = max(0.1, min(0.95, float(similarity_threshold)))
    eps = 1.0 - threshold

    with get_conn(db_path) as conn:
        set_setting(conn, "threshold", f"{threshold:.3f}")
        old_labeled = conn.execute(
            "SELECT p.person_index, p.label, f.embedding FROM people p "
            "JOIN faces f ON f.person_id = p.id "
            "WHERE p.label IS NOT NULL AND p.label != ''"
        ).fetchall()
        old_centroids: list[tuple[int, str, np.ndarray]] = []
        grouped_old: dict[int, tuple[str, list[np.ndarray]]] = {}
        for row in old_labeled:
            idx = int(row["person_index"])
            emb = l2_normalize(np.frombuffer(row["embedding"], dtype=np.float32))
            if idx not in grouped_old:
                grouped_old[idx] = (str(row["label"]), [])
            grouped_old[idx][1].append(emb)
        for idx, (lbl, vecs) in grouped_old.items():
            old_centroids.append((idx, lbl, l2_normalize(np.mean(np.stack(vecs), axis=0))))

        face_rows = conn.execute(
            "SELECT id, photo_id, det_score, embedding FROM faces ORDER BY id ASC"
        ).fetchall()
        if not face_rows:
            conn.execute("DELETE FROM people")
            return {"people_count": 0, "faces_clustered": 0, "threshold": threshold}

        face_ids = [int(r["id"]) for r in face_rows]
        det_scores = [float(r["det_score"]) for r in face_rows]
        matrix = np.stack(
            [l2_normalize(np.frombuffer(r["embedding"], dtype=np.float32)) for r in face_rows]
        )

        # min_samples=1 ensures even a single photo of a person gets their own indexed folder
        labels = DBSCAN(eps=eps, min_samples=1, metric="cosine").fit_predict(matrix)
        clusters: dict[int, list[int]] = {}
        for pos, cid in enumerate(labels):
            clusters.setdefault(int(cid), []).append(pos)

        # Sort biggest clusters first for intuitive indexing (0001 = most frequent person)
        ordered = sorted(clusters.values(), key=lambda idxs: (-len(idxs), face_ids[idxs[0]]))

        conn.execute("UPDATE faces SET person_id = NULL, similarity = NULL")
        conn.execute("DELETE FROM people")

        used_old_indices: set[int] = set()
        now = utc_now()
        next_free_idx = 1

        # First preserve previous labels when centroids still match
        assigned_meta: list[tuple[list[int], int | None, str | None]] = []
        for idxs in ordered:
            centroid = l2_normalize(np.mean(matrix[idxs], axis=0))
            best_sim = -1.0
            best_match: tuple[int, str] | None = None
            for o_idx, o_lbl, o_vec in old_centroids:
                if o_idx in used_old_indices:
                    continue
                sim = float(np.dot(centroid, o_vec))
                if sim >= threshold and sim > best_sim:
                    best_sim = sim
                    best_match = (o_idx, o_lbl)
            if best_match is not None:
                used_old_indices.add(best_match[0])
                assigned_meta.append((idxs, best_match[0], best_match[1]))
            else:
                assigned_meta.append((idxs, None, None))

        reserved = {idx for _, idx, _ in assigned_meta if idx is not None}
        for idxs, forced_idx, label in assigned_meta:
            if forced_idx is not None:
                person_index = forced_idx
            else:
                while next_free_idx in reserved:
                    next_free_idx += 1
                person_index = next_free_idx
                reserved.add(person_index)

            folder_name = format_folder_name(person_index, label)
            cover_pos = max(idxs, key=lambda p: det_scores[p])
            cur = conn.execute(
                "INSERT INTO people (person_index, label, folder_name, cover_face_id, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (person_index, label, folder_name, face_ids[cover_pos], now, now),
            )
            person_id = int(cur.lastrowid)
            centroid = l2_normalize(np.mean(matrix[idxs], axis=0))
            for p in idxs:
                sim = float(np.dot(matrix[p], centroid))
                conn.execute(
                    "UPDATE faces SET person_id = ?, similarity = ? WHERE id = ?",
                    (person_id, round(sim, 4), face_ids[p]),
                )

    return {
        "people_count": len(ordered),
        "faces_clustered": len(face_ids),
        "threshold": threshold,
    }


def export_sorted_folders(
    db_path: Path, output_dir: Path, mode: str = "symlink"
) -> dict[str, Any]:
    """Create indexed person folders on disk with symlinks (default) or copies."""
    if mode not in ("symlink", "copy"):
        raise ValueError("mode must be 'symlink' or 'copy'")
    out_resolved = output_dir.resolve()
    out_resolved.mkdir(parents=True, exist_ok=True)

    linked = 0
    folders_written = 0
    with get_conn(db_path) as conn:
        set_setting(conn, "output_dir", str(out_resolved))
        set_setting(conn, "sort_mode", mode)
        people = conn.execute(
            "SELECT id, person_index, folder_name FROM people ORDER BY person_index ASC"
        ).fetchall()
        for person in people:
            folder = out_resolved / str(person["folder_name"])
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)
            photos = conn.execute(
                "SELECT DISTINCT ph.id, ph.path, ph.filename FROM photos ph "
                "JOIN faces f ON f.photo_id = ph.id "
                "WHERE f.person_id = ? ORDER BY ph.id ASC",
                (person["id"],),
            ).fetchall()
            for ph in photos:
                src = Path(ph["path"])
                if not src.exists():
                    continue
                dst = folder / f"{int(ph['id']):05d}_{ph['filename']}"
                if mode == "symlink":
                    try:
                        dst.symlink_to(src)
                    except OSError:
                        shutil.copy2(src, dst)
                else:
                    shutil.copy2(src, dst)
                linked += 1
            folders_written += 1

        no_faces = conn.execute(
            "SELECT id, path, filename FROM photos WHERE status = 'no_face' ORDER BY id ASC"
        ).fetchall()
        if no_faces:
            nf_dir = out_resolved / UNSORTED_NO_FACE_DIR
            if nf_dir.exists():
                shutil.rmtree(nf_dir)
            nf_dir.mkdir(parents=True, exist_ok=True)
            for ph in no_faces:
                src = Path(ph["path"])
                if not src.exists():
                    continue
                dst = nf_dir / f"{int(ph['id']):05d}_{ph['filename']}"
                if mode == "symlink":
                    try:
                        dst.symlink_to(src)
                    except OSError:
                        shutil.copy2(src, dst)
                else:
                    shutil.copy2(src, dst)
                linked += 1

    return {
        "output_dir": str(out_resolved),
        "mode": mode,
        "folders_written": folders_written,
        "files_placed": linked,
        "no_face_count": len(no_faces),
    }


def rename_person(db_path: Path, person_id: int, new_label: str) -> dict[str, Any] | None:
    label_clean = new_label.strip() or None
    with get_conn(db_path) as conn:
        row = conn.execute(
            "SELECT id, person_index, label, folder_name FROM people WHERE id = ?",
            (person_id,),
        ).fetchone()
        if not row:
            return None
        old_folder_name = str(row["folder_name"])
        new_folder_name = format_folder_name(int(row["person_index"]), label_clean)
        conn.execute(
            "UPDATE people SET label = ?, folder_name = ?, updated_at = ? WHERE id = ?",
            (label_clean, new_folder_name, utc_now(), person_id),
        )
        out_dir_str = get_setting(conn, "output_dir", "")

    if out_dir_str and old_folder_name != new_folder_name:
        old_path = Path(out_dir_str) / old_folder_name
        new_path = Path(out_dir_str) / new_folder_name
        if old_path.exists() and not new_path.exists():
            old_path.rename(new_path)

    return {
        "id": person_id,
        "person_index": int(row["person_index"]),
        "label": label_clean,
        "folder_name": new_folder_name,
    }


def identify_face(
    db_path: Path,
    engine: FaceEngine,
    image_bytes: bytes,
    top_k: int = 5,
    min_similarity: float = 0.35,
) -> dict[str, Any]:
    """Detect face(s) in an uploaded image and find matching indexed people via vectorized cosine similarity."""
    detected = engine.detect_bytes(image_bytes)
    if not detected:
        return {"faces_detected": 0, "matches": []}

    # Pick the largest/highest-confidence face in the query upload
    query = max(detected, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]) * f.det_score)
    q_vec = l2_normalize(query.embedding)

    with get_conn(db_path) as conn:
        rows = conn.execute(
            "SELECT f.person_id, f.embedding, p.person_index, p.label, p.folder_name, p.cover_face_id "
            "FROM faces f JOIN people p ON p.id = f.person_id"
        ).fetchall()
        if not rows:
            return {"faces_detected": len(detected), "matches": []}

        # Embeddings stored in DB are already L2-normalized float32; single matrix multiply computes all ratios
        matrix = np.stack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        sims = matrix @ q_vec

        by_person: dict[int, dict[str, Any]] = {}
        for i, r in enumerate(rows):
            pid = int(r["person_id"])
            sim = float(sims[i])
            entry = by_person.get(pid)
            if entry is None:
                by_person[pid] = {
                    "person_id": pid,
                    "person_index": int(r["person_index"]),
                    "label": r["label"],
                    "folder_name": str(r["folder_name"]),
                    "cover_face_id": r["cover_face_id"],
                    "best_similarity": sim,
                    "indices": [i],
                }
            else:
                entry["indices"].append(i)
                if sim > entry["best_similarity"]:
                    entry["best_similarity"] = sim

        candidates: list[tuple[float, dict[str, Any]]] = []
        for entry in by_person.values():
            centroid = l2_normalize(np.mean(matrix[entry["indices"]], axis=0))
            score = max(entry["best_similarity"], float(np.dot(q_vec, centroid)))
            if score >= min_similarity:
                candidates.append((score, entry))

        candidates.sort(key=lambda x: -x[0])
        matches: list[dict[str, Any]] = []
        for score, entry in candidates[:top_k]:
            pid = entry["person_id"]
            photos = conn.execute(
                "SELECT DISTINCT ph.id, ph.filename, ph.path, ph.width, ph.height "
                "FROM photos ph JOIN faces f ON f.photo_id = ph.id "
                "WHERE f.person_id = ? ORDER BY ph.id ASC",
                (pid,),
            ).fetchall()
            matches.append(
                {
                    "person_id": pid,
                    "person_index": entry["person_index"],
                    "label": entry["label"],
                    "folder_name": entry["folder_name"],
                    "similarity": round(score, 4),
                    "confidence_pct": round(max(0.0, min(100.0, score * 100.0)), 1),
                    "cover_url": f"/api/v1/media/thumb/{entry['cover_face_id']}"
                    if entry["cover_face_id"]
                    else None,
                    "photo_count": len(photos),
                    "photos": [
                        {
                            "id": int(ph["id"]),
                            "filename": str(ph["filename"]),
                            "path": str(ph["path"]),
                            "url": f"/api/v1/media/photo/{int(ph['id'])}",
                        }
                        for ph in photos
                    ],
                }
            )

    return {"faces_detected": len(detected), "matches": matches}
