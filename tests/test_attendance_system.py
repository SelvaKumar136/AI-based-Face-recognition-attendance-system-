"""
Unit tests for database, SFace embedding utilities, and model training.
Runs without requiring a webcam using temporary databases/directories.
"""

import os
import tempfile
import unittest
from datetime import date

import numpy as np

import database
import face_utils


class TestDatabaseLayer(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_attendance.db")
        database.init_db(self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_add_update_and_delete_student(self):
        lid = database.add_student("CS101", "Aarav Kumar", db_path=self.db_path)
        self.assertIsInstance(lid, int)

        row = database.get_student_by_roll("CS101", db_path=self.db_path)
        self.assertEqual(row, (lid, "CS101", "Aarav Kumar"))

        updated = database.update_student(lid, "CS102", "Aarav K.", db_path=self.db_path)
        self.assertTrue(updated)
        self.assertEqual(
            database.get_student_by_label(lid, db_path=self.db_path),
            (lid, "CS102", "Aarav K."),
        )

        deleted = database.delete_student(lid, db_path=self.db_path)
        self.assertTrue(deleted)
        self.assertIsNone(database.get_student_by_label(lid, db_path=self.db_path))

    def test_daily_attendance_deduplication(self):
        lid = database.add_student("CS201", "Priya", db_path=self.db_path)

        first = database.mark_attendance(lid, 0.78, engine="sface", db_path=self.db_path)
        second = database.mark_attendance(lid, 0.81, engine="sface", db_path=self.db_path)

        self.assertTrue(first)
        self.assertFalse(second)
        self.assertTrue(database.already_marked_today(lid, db_path=self.db_path))

        today = date.today().strftime("%Y-%m-%d")
        rows = database.get_attendance_for_date(today, db_path=self.db_path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "CS201")
        self.assertEqual(rows[0][6], "sface")

    def test_same_name_students_tracked_by_label_id(self):
        lid1 = database.add_student("R01", "Ananya", db_path=self.db_path)
        lid2 = database.add_student("R02", "Ananya", db_path=self.db_path)

        database.mark_attendance(lid1, 0.75, engine="sface", db_path=self.db_path)
        today = date.today().strftime("%Y-%m-%d")
        rows = database.get_attendance_for_date(today, db_path=self.db_path)

        present_ids = {r[0] for r in rows}
        self.assertIn(lid1, present_ids)
        self.assertNotIn(lid2, present_ids)

    def test_get_attendance_for_student_history(self):
        lid = database.add_student("CS301", "Meera", db_path=self.db_path)
        database.mark_attendance(lid, 0.82, engine="sface", db_path=self.db_path)
        history = database.get_attendance_for_student(lid, db_path=self.db_path)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0][2], 0.82)
        self.assertEqual(history[0][3], "sface")


class TestFaceUtils(unittest.TestCase):
    def test_save_and_load_embeddings_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz_path = os.path.join(tmp, "embeddings.npz")
            v1 = np.ones((1, 128), dtype=np.float32)
            v2 = np.arange(128, dtype=np.float32).reshape(1, 128)
            face_utils.save_embeddings({2: v2, 1: v1}, path=npz_path)

            labels, embeddings = face_utils.load_embeddings(path=npz_path)
            self.assertEqual(labels.tolist(), [1, 2])
            self.assertEqual(embeddings.shape, (2, 128))
            np.testing.assert_allclose(embeddings[0], v1[0])

    def test_format_confidence(self):
        self.assertEqual(face_utils.format_confidence(0.84, "sface"), "84% match")
        self.assertEqual(face_utils.format_confidence(52.34, "lbph"), "Dist 52.3")
        self.assertEqual(face_utils.format_confidence(None, "sface"), "—")

    def test_resize_max_dim_downscales_mobile_photos(self):
        huge = np.zeros((3000, 2000, 3), dtype=np.uint8)
        resized = face_utils.resize_max_dim(huge, max_dim=960)
        self.assertEqual(resized.shape, (960, 640, 3))

        small = np.zeros((480, 640, 3), dtype=np.uint8)
        untouched = face_utils.resize_max_dim(small, max_dim=960)
        self.assertEqual(untouched.shape, (480, 640, 3))

    def test_sface_models_and_matching_if_available(self):
        if not face_utils.sface_models_available():
            self.skipTest("ONNX models not downloaded in environment")

        sface = face_utils.create_sface_recognizer()
        rng = np.random.default_rng(42)
        emb1 = rng.normal(size=(1, 128)).astype(np.float32)
        emb1 /= np.linalg.norm(emb1)
        emb2 = rng.normal(size=(1, 128)).astype(np.float32)
        emb2 /= np.linalg.norm(emb2)

        gallery_labels = np.array([10, 20], dtype=np.int32)
        gallery_embs = np.vstack([emb1, emb2])

        matched_id, score = face_utils.match_sface_embedding(
            sface, emb1, gallery_labels, gallery_embs, threshold=0.45
        )
        self.assertEqual(matched_id, 10)
        self.assertGreater(score, 0.99)

    def test_recognize_and_save_handle_blank_frame(self):
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            ok, _ = face_utils.save_face_sample_from_frame(blank, tmp, 1)
            self.assertFalse(ok)

        if face_utils.sface_models_available():
            res = face_utils.recognize_face_in_frame(
                blank,
                gallery_labels=np.array([1], dtype=np.int32),
                gallery_embeddings=np.ones((1, 128), dtype=np.float32),
                label_map={1: "Test"},
            )
            self.assertEqual(res["status"], "no_face")


if __name__ == "__main__":
    unittest.main()
