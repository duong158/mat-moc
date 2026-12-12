from pathlib import Path
import unittest

import cv2
import numpy as np

from face_mesh import load_photo
from recognition import ARCFACE_DST, DetectedFace, FaceEncoder, _nms, _similarity_transform


class RecognitionTest(unittest.TestCase):
    def test_similarity_transform_recovers_known_2d_motion(self):
        angle = np.deg2rad(18.0)
        scale = 1.35
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        shift = np.array([24.5, -13.0])

        src = np.array(
            [[10.0, 20.0], [45.0, 18.0], [28.0, 40.0], [16.0, 58.0], [42.0, 56.0]],
            dtype=np.float32,
        )
        dst = (scale * (src @ rot.T) + shift).astype(np.float32)
        mat = _similarity_transform(src, dst)
        self.assertIsNotNone(mat)

        ones = np.ones((5, 1), dtype=np.float32)
        projected = np.hstack([src, ones]) @ mat.T
        np.testing.assert_allclose(projected, dst, atol=1e-4)

        degenerate = np.zeros((5, 2), dtype=np.float32)
        self.assertIsNone(_similarity_transform(degenerate, ARCFACE_DST))

    def test_nms_containment_suppresses_nested_crop(self):
        outer = DetectedFace(bbox=(10.0, 10.0, 110.0, 110.0), score=0.95, kps=np.zeros((5, 2), dtype=np.float32))
        nested = DetectedFace(bbox=(30.0, 30.0, 80.0, 80.0), score=0.80, kps=np.zeros((5, 2), dtype=np.float32))
        separate = DetectedFace(bbox=(200.0, 10.0, 290.0, 100.0), score=0.85, kps=np.zeros((5, 2), dtype=np.float32))

        kept = _nms([nested, outer, separate])
        self.assertEqual([d.score for d in kept], [0.95, 0.85])

    def test_batch_encoding_matches_single_and_flip_tta(self):
        encoder = FaceEncoder()
        portraits = [
            Path("examples/artemis-ii/christina-koch.jpg"),
            Path("examples/artemis-ii/jeremy-hansen.jpg"),
            Path("examples/artemis-ii/reid-wiseman.jpg"),
            Path("examples/artemis-ii/victor-glover.jpg"),
        ]
        aligned_faces = []
        for path in portraits:
            rgb = np.asarray(load_photo(path))
            faces = encoder.detector.detect(rgb, use_tiling=False, score_thresh=0.45)
            self.assertEqual(len(faces), 1)
            aligned_faces.append(encoder.align_face(rgb, faces[0].kps))

        batched = encoder.encode_aligned_batch(aligned_faces)
        self.assertEqual(len(batched), len(aligned_faces))
        for aligned, vec_batch in zip(aligned_faces, batched, strict=True):
            self.assertIsNotNone(vec_batch)
            vec_single = encoder.encode_aligned(aligned)
            self.assertAlmostEqual(float(np.linalg.norm(vec_batch)), 1.0, places=5)
            np.testing.assert_allclose(vec_batch, vec_single, atol=1e-5)

        photo = load_photo(portraits[0])
        vec_tta, landmarks = encoder.encode_photo(photo, flip_tta=True)
        vec_raw, _ = encoder.encode_photo(photo, flip_tta=False)
        self.assertIsNone(landmarks)
        self.assertEqual(vec_tta.shape, (512,))
        self.assertEqual(vec_tta.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(vec_tta)), 1.0, places=5)
        self.assertGreater(float(vec_tta @ vec_raw), 0.90)


if __name__ == "__main__":
    unittest.main()
