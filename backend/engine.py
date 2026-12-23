"""Local InsightFace (SCRFD + ArcFace) detection and embedding engine."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    det_score: float
    embedding: np.ndarray  # float32, L2-normalized


class FaceEngine(Protocol):
    name: str

    def detect_path(self, image_path: Path) -> tuple[list[DetectedFace], int, int]: ...

    def detect_bytes(self, data: bytes) -> list[DetectedFace]: ...


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 1e-12 else arr


def save_face_thumbnail(
    image: Image.Image, bbox: tuple[int, int, int, int], out_path: Path, size: int = 160
) -> None:
    w, h = image.size
    x1, y1, x2, y2 = bbox
    pad_x = int((x2 - x1) * 0.25)
    pad_y = int((y2 - y1) * 0.25)
    crop = image.crop(
        (max(0, x1 - pad_x), max(0, y1 - pad_y), min(w, x2 + pad_x), min(h, y2 + pad_y))
    )
    crop = crop.convert("RGB")
    crop.thumbnail((size, size), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="JPEG", quality=85)


def load_rgb_image(source: Path | bytes) -> Image.Image:
    if isinstance(source, Path):
        img = Image.open(source)
    else:
        from io import BytesIO

        img = Image.open(BytesIO(source))
    return ImageOps.exif_transpose(img).convert("RGB")


class InsightFaceEngine:
    """Lazy-loading InsightFace CPU engine (no compiler or GPU required)."""

    def __init__(self, model_name: str = "buffalo_l", det_size: tuple[int, int] = (640, 640)) -> None:
        self.name = f"insightface:{model_name}"
        self.model_name = model_name
        self.det_size = det_size
        self._app = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._app is not None:
            return self._app
        with self._lock:
            if self._app is None:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(name=self.model_name, providers=["CPUExecutionProvider"])
                app.prepare(ctx_id=-1, det_size=self.det_size)
                self._app = app
        return self._app

    def _detect_pil(self, img: Image.Image) -> list[DetectedFace]:
        app = self._ensure_loaded()
        rgb = np.asarray(img)
        bgr = rgb[:, :, ::-1].copy()
        raw_faces = app.get(bgr)
        results: list[DetectedFace] = []
        w, h = img.size
        for f in raw_faces:
            if getattr(f, "normed_embedding", None) is not None:
                emb = l2_normalize(f.normed_embedding)
            elif getattr(f, "embedding", None) is not None:
                emb = l2_normalize(f.embedding)
            else:
                continue
            bx1, by1, bx2, by2 = [int(round(v)) for v in f.bbox[:4]]
            bbox = (max(0, bx1), max(0, by1), min(w, bx2), min(h, by2))
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            results.append(DetectedFace(bbox=bbox, det_score=float(f.det_score), embedding=emb))
        return results

    def detect_path(self, image_path: Path) -> tuple[list[DetectedFace], int, int]:
        img = load_rgb_image(image_path)
        w, h = img.size
        return self._detect_pil(img), w, h

    def detect_bytes(self, data: bytes) -> list[DetectedFace]:
        img = load_rgb_image(data)
        return self._detect_pil(img)
