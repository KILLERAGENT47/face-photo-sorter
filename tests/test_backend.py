"""Minimal backend verification suite for scanning, clustering, export, rename, and identify."""
from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from backend.db import init_db
from backend.engine import DetectedFace, l2_normalize
from backend.pipeline import (
    cluster_faces,
    export_sorted_folders,
    identify_face,
    rename_person,
    scan_directory,
)


def make_emb(seed: int, noise: float = 0.0, rng_seed: int = 0) -> np.ndarray:
    base = np.random.default_rng(seed).standard_normal(512).astype(np.float32)
    if noise > 0:
        jitter = np.random.default_rng(rng_seed).standard_normal(512).astype(np.float32)
        base = base + noise * jitter
    return l2_normalize(base)


class FakeEngine:
    name = "fake:test"

    def __init__(self, mapping: dict[str, list[DetectedFace]], query_faces: list[DetectedFace] | None = None):
        self.mapping = mapping
        self.query_faces = query_faces or []

    def detect_path(self, image_path: Path) -> tuple[list[DetectedFace], int, int]:
        return self.mapping.get(image_path.name, []), 200, 200

    def detect_bytes(self, data: bytes) -> list[DetectedFace]:
        return self.query_faces


def create_dummy_image(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 200), color).save(path, format="JPEG")


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="facesorter_test_"))
        self.photos_dir = self.tmp / "photos"
        self.out_dir = self.tmp / "sorted"
        self.data_dir = self.tmp / "data"
        self.db_path = self.data_dir / "facesorter.db"
        self.thumbs_dir = self.data_dir / "thumbs"
        init_db(self.db_path)

        create_dummy_image(self.photos_dir / "alice_1.jpg", (220, 120, 120))
        create_dummy_image(self.photos_dir / "alice_bob.jpg", (150, 150, 200))
        create_dummy_image(self.photos_dir / "bob_1.jpg", (120, 220, 120))
        create_dummy_image(self.photos_dir / "landscape.jpg", (80, 140, 200))

        self.alice_1 = make_emb(1, noise=0.04, rng_seed=10)
        self.alice_2 = make_emb(1, noise=0.04, rng_seed=11)
        self.bob_1 = make_emb(2, noise=0.04, rng_seed=20)
        self.bob_2 = make_emb(2, noise=0.04, rng_seed=21)

        self.engine = FakeEngine(
            {
                "alice_1.jpg": [DetectedFace((20, 20, 120, 120), 0.99, self.alice_1)],
                "alice_bob.jpg": [
                    DetectedFace((10, 20, 90, 120), 0.98, self.alice_2),
                    DetectedFace((110, 20, 190, 120), 0.97, self.bob_1),
                ],
                "bob_1.jpg": [DetectedFace((25, 25, 130, 130), 0.96, self.bob_2)],
                "landscape.jpg": [],
            },
            query_faces=[DetectedFace((15, 15, 115, 115), 0.99, make_emb(1, noise=0.03, rng_seed=99))],
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_scan_cluster_export_rename_identify(self) -> None:
        from backend.db import get_conn, utc_now

        with get_conn(self.db_path) as conn:
            conn.execute(
                "INSERT INTO scan_jobs (id, source_dir, status, started_at) VALUES ('j1', ?, 'running', ?)",
                (str(self.photos_dir), utc_now()),
            )
        res = scan_directory(
            self.db_path, self.thumbs_dir, self.engine, self.photos_dir, "j1", threshold=0.45
        )
        self.assertEqual(res["processed_files"], 4)
        self.assertEqual(res["faces_found"], 4)
        self.assertEqual(res["people_count"], 2)

        export = export_sorted_folders(self.db_path, self.out_dir, mode="symlink")
        self.assertEqual(export["folders_written"], 2)
        self.assertEqual(export["no_face_count"], 1)
        self.assertTrue((self.out_dir / "0001_Unknown").is_dir())
        self.assertTrue((self.out_dir / "0002_Unknown").is_dir())
        self.assertTrue((self.out_dir / "0000_No_Faces").is_dir())
        # Group photo appears in both people's folders
        self.assertEqual(len(list((self.out_dir / "0001_Unknown").iterdir())), 2)
        self.assertEqual(len(list((self.out_dir / "0002_Unknown").iterdir())), 2)

        # Rename person 1 -> Alice and verify folder rename on disk
        renamed = rename_person(self.db_path, 1, "Alice")
        self.assertIsNotNone(renamed)
        self.assertEqual(renamed["folder_name"], "0001_Alice")
        self.assertTrue((self.out_dir / "0001_Alice").is_dir())
        self.assertFalse((self.out_dir / "0001_Unknown").exists())

        # Re-cluster preserves Alice's label and index
        reclustered = cluster_faces(self.db_path, similarity_threshold=0.45)
        self.assertEqual(reclustered["people_count"], 2)

        # Identify uploaded face returns Alice with both of her photos
        match = identify_face(self.db_path, self.engine, b"ignored-by-fake", min_similarity=0.5)
        self.assertEqual(match["faces_detected"], 1)
        self.assertGreaterEqual(len(match["matches"]), 1)
        top = match["matches"][0]
        self.assertEqual(top["label"], "Alice")
        self.assertEqual(top["photo_count"], 2)
        self.assertGreater(top["similarity"], 0.9)

        # Copy mode works cleanly too
        copy_out = self.tmp / "sorted_copy"
        copy_res = export_sorted_folders(self.db_path, copy_out, mode="copy")
        self.assertEqual(copy_res["files_placed"], 5)
        self.assertTrue((copy_out / "0001_Alice").is_dir())

    def test_run_folder_pipeline_default_output(self) -> None:
        from run import run_folder_pipeline

        folder_a = self.tmp / "a"
        create_dummy_image(folder_a / "p1.jpg", (200, 100, 100))
        create_dummy_image(folder_a / "sub" / "p2.jpg", (100, 200, 100))
        eng = FakeEngine(
            {
                "p1.jpg": [DetectedFace((10, 10, 100, 100), 0.99, self.alice_1)],
                "p2.jpg": [DetectedFace((10, 10, 100, 100), 0.98, self.alice_2)],
            }
        )
        res = run_folder_pipeline(
            folder_a,
            mode="symlink",
            data_dir=self.tmp / "cli_data",
            engine=eng,
        )
        expected_out = self.tmp / "a_sorted"
        self.assertEqual(res["output_dir"], str(expected_out))
        self.assertEqual(res["processed_files"], 2)
        self.assertEqual(res["people_count"], 1)
        self.assertTrue((expected_out / "0001_Unknown").is_dir())
        self.assertEqual(len(list((expected_out / "0001_Unknown").iterdir())), 2)

    def test_downscale_and_single_decode_engine(self) -> None:
        from backend.engine import _downscale_for_inference
        from backend.db import get_conn, utc_now

        big = Image.new("RGB", (2560, 1280), (10, 20, 30))
        small, sx, sy = _downscale_for_inference(big, max_side=1280)
        self.assertEqual(small.size, (1280, 640))
        self.assertAlmostEqual(sx, 2.0)
        self.assertAlmostEqual(sy, 2.0)

        calls = {"detect_image": 0, "detect_path": 0}

        class SingleDecodeEngine:
            name = "fake:single"

            def detect_image(self, img):
                calls["detect_image"] += 1
                return [DetectedFace((10, 10, 100, 100), 0.99, self.emb)]

            def detect_path(self, path):
                calls["detect_path"] += 1
                return [], 0, 0

            def detect_bytes(self, data):
                return []

        eng = SingleDecodeEngine()
        eng.emb = self.alice_1
        folder_b = self.tmp / "b"
        create_dummy_image(folder_b / "only.jpg", (50, 100, 150))
        db_b = self.tmp / "b_data" / "facesorter.db"
        init_db(db_b)
        with get_conn(db_b) as conn:
            conn.execute(
                "INSERT INTO scan_jobs (id, source_dir, status, started_at) VALUES ('jb', ?, 'running', ?)",
                (str(folder_b), utc_now()),
            )
        scan_directory(db_b, self.tmp / "b_data" / "thumbs", eng, folder_b, "jb")
        self.assertEqual(calls["detect_image"], 1)
        self.assertEqual(calls["detect_path"], 0)


if __name__ == "__main__":
    unittest.main()
