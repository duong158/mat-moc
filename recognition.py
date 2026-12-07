"""Closed-set identity classification from pretrained SFace embeddings."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from face_mesh import FaceDetectionError, create_landmarker, detect_landmarks, load_photo


SFACE_MODEL = Path(__file__).with_name("models") / "face_recognition_sface_2021dec.onnx"


class FaceEncoder:
    def __init__(self):
        if not SFACE_MODEL.is_file():
            raise FileNotFoundError(f"Thiếu model SFace tại {SFACE_MODEL}.")
        self.encoder = cv2.FaceRecognizerSF.create(str(SFACE_MODEL), "")

    def embedding(self, file, detector):
        return self.encode_photo(load_photo(file), detector)[0]

    def encode_photo(self, photo, detector):
        photo = ImageOps.contain(photo, (640, 640), Image.Resampling.LANCZOS)
        landmarks = detect_landmarks(detector, photo)
        points = np.array([(p.x * photo.width, p.y * photo.height) for p in landmarks])
        # OpenCV alignCrop uses the five landmarks in the YuNet detection row format.
        face = np.zeros(15, dtype=np.float32)
        face[4:14] = np.stack([
            points[[33, 133]].mean(axis=0), points[[362, 263]].mean(axis=0),
            points[1], points[61], points[291],
        ]).ravel()
        frame = cv2.cvtColor(np.asarray(photo), cv2.COLOR_RGB2BGR)
        aligned = self.encoder.alignCrop(frame, face)
        vector = self.encoder.feature(aligned).ravel()
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Model không tạo được vector khuôn mặt hợp lệ.")
        return vector / norm, landmarks


class Recognizer(FaceEncoder):
    def __init__(self, samples):
        super().__init__()
        features, labels = [], []
        with create_landmarker() as detector:
            for person, raw in samples:
                try:
                    features.append(self.embedding(io.BytesIO(raw), detector))
                except FaceDetectionError:
                    continue
                labels.append(person)
        self.people, indices = np.unique(labels, return_inverse=True)
        missing = {person for person, _ in samples} - set(self.people)
        if not len(self.people) or missing:
            raise ValueError("Không đủ ảnh hợp lệ để học toàn bộ danh tính trong SQLite.")
        self.training_count = len(labels)

        matrix = np.stack(features).astype(np.float64)
        targets = np.eye(len(self.people))[indices]
        self.feature_mean = matrix.mean(axis=0)
        self.class_mean = targets.mean(axis=0)
        matrix -= self.feature_mean
        # Ridge regularization stabilizes the fit with eight portraits per class.
        penalty = 0.1 * np.eye(matrix.shape[1])
        self.weights = np.linalg.solve(
            matrix.T @ matrix + penalty, matrix.T @ (targets - self.class_mean),
        )

    def predict(self, file, detector):
        vector = self.embedding(file, detector)
        scores = (vector - self.feature_mean) @ self.weights + self.class_mean
        return int(self.people[scores.argmax()])
