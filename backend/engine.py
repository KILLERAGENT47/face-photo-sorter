"""Local InsightFace (SCRFD + ArcFace) detection and embedding engine.

Defaults to the lightweight `buffalo_sc` pack with only detection and recognition
modules loaded so unused gender/age/3D landmark networks never consume CPU or RAM.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image, ImageOps

DEFAULT_MODEL = os.environ.get("FACEINDEX_MODEL", "buffalo_sc")
ALLOWED_MODULES = ["detection", "recognition"]


@dataclass(frozen=True)
class DetectedFace:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coords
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
        with Image.open(source) as raw:
            img = ImageOps.exif_transpose(raw).convert("RGB")
        return img
    with Image.open(BytesIO(source)) as raw:
        return ImageOps.exif_transpose(raw).convert("RGB")


def _downscale_for_inference(img: Image.Image, max_side: int) -> tuple[Image.Image, float, float]:
    """Resize huge photos before CPU detection and return (resized_img, sx, sy)."""
    w, h = img.size
    longest = max(w, h)
    if max_side <= 0 or longest <= max_side:
        return img, 1.0, 1.0
    scale = max_side / float(longest)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    return resized, w / float(nw), h / float(nh)


class InsightFaceEngine:
    """Lazy-loading lightweight InsightFace CPU engine (no compiler or GPU required)."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        det_size: tuple[int, int] = (480, 480),
        max_side: int = 1280,
        min_det_score: float = 0.5,
    ) -> None:
        self.name = f"insightface:{model_name}"
        self.model_name = model_name
        self.det_size = det_size
        self.max_side = max_side
        self.min_det_score = min_det_score
        self._app = None
        self._lock = threading.Lock()

    def _ensure_loaded(self):
        if self._app is not None:
            return self._app
        with self._lock:
            if self._app is None:
                from insightface.app import FaceAnalysis

                app = FaceAnalysis(
                    name=self.model_name,
                    allowed_modules=ALLOWED_MODULES,
                    providers=["CPUExecutionProvider"],
                )
                app.prepare(ctx_id=-1, det_size=self.det_size)
                self._app = app
        return self._app

    def detect_image(self, img: Image.Image) -> list[DetectedFace]:
        """Run detection + embedding on an already-decoded RGB PIL image."""
        app = self._ensure_loaded()
        orig_w, orig_h = img.size
        inf_img, sx, sy = _downscale_for_inference(img, self.max_side)
        rgb = np.asarray(inf_img)
        bgr = rgb[:, :, ::-1]
        raw_faces = app.get(bgr)
        results: list[DetectedFace] = []
        for f in raw_faces:
            score = float(f.det_score)
            if score < self.min_det_score:
                continue
            if getattr(f, "normed_embedding", None) is not None:
                emb = l2_normalize(f.normed_embedding)
            elif getattr(f, "embedding", None) is not None:
                emb = l2_normalize(f.embedding)
            else:
                continue
            bx1, by1, bx2, by2 = f.bbox[:4]
            bbox = (
                max(0, int(round(bx1 * sx))),
                max(0, int(round(by1 * sy))),
                min(orig_w, int(round(bx2 * sx))),
                min(orig_h, int(round(by2 * sy))),
            )
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            results.append(DetectedFace(bbox=bbox, det_score=score, embedding=emb))
        return results

    def detect_path(self, image_path: Path) -> tuple[list[DetectedFace], int, int]:
        img = load_rgb_image(image_path)
        w, h = img.size
        return self.detect_image(img), w, h

    def detect_bytes(self, data: bytes) -> list[DetectedFace]:
        img = load_rgb_image(data)
        return self.detect_image(img)
