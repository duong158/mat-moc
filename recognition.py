"""Face detection (SCRFD with optional tiling) and 512-dim ArcFace recognition."""

from dataclasses import dataclass
import io
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort

from face_mesh import FaceDetectionError, detect_landmarks, load_photo


def _bundle_root() -> Path:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        if (exe_dir / "models").is_dir():
            return exe_dir
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return exe_dir
    return Path(__file__).resolve().parent


def _resolve_model(filename: str) -> Path:
    if getattr(sys, "frozen", False):
        exe_candidate = Path(sys.executable).resolve().parent / "models" / filename
        if exe_candidate.is_file():
            return exe_candidate
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            meipass_candidate = Path(meipass) / "models" / filename
            if meipass_candidate.is_file():
                return meipass_candidate
    return Path(__file__).resolve().parent / "models" / filename


MODELS_DIR = _bundle_root() / "models"
DET_MODEL = _resolve_model("det_10g.onnx")
REC_MODEL = _resolve_model("w600k_r50.onnx")


def _ort_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])

ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: tuple[float, float, float, float]
    score: float
    kps: np.ndarray  # shape (5, 2)


def _nms(dets: list[DetectedFace], iou_thresh: float = 0.4) -> list[DetectedFace]:
    if len(dets) <= 1:
        return dets
    dets = sorted(dets, key=lambda d: d.score, reverse=True)
    boxes = np.array([d.bbox for d in dets], dtype=np.float32)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1 + 1.0) * np.maximum(0.0, y2 - y1 + 1.0)
    order = np.arange(len(dets))
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(dets[i])
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1 + 1.0) * np.maximum(0.0, yy2 - yy1 + 1.0)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        order = rest[iou <= iou_thresh]
    return keep


class SCRFDDetector:
    """InsightFace SCRFD-10G ONNX detector with optional 2x2 overlapping tiling."""

    INPUT_SIZE = 640
    STRIDES = (8, 16, 32)
    NUM_ANCHORS = 2

    def __init__(self, model_path: Path = DET_MODEL):
        if not model_path.is_file():
            raise FileNotFoundError(f"Thiếu model SCRFD tại {model_path}.")
        self.session = _ort_session(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self._centers: dict[int, np.ndarray] = {}

    def _anchor_centers(self, stride: int) -> np.ndarray:
        if stride not in self._centers:
            grid = self.INPUT_SIZE // stride
            ys, xs = np.mgrid[:grid, :grid]
            centers = np.stack([xs, ys], axis=-1).astype(np.float32) * stride
            centers = np.repeat(centers.reshape(-1, 2), self.NUM_ANCHORS, axis=0)
            self._centers[stride] = centers
        return self._centers[stride]

    def _detect_single(
        self, rgb: np.ndarray, score_thresh: float = 0.5, iou_thresh: float = 0.4
    ) -> list[DetectedFace]:
        orig_h, orig_w = rgb.shape[:2]
        scale = min(self.INPUT_SIZE / orig_w, self.INPUT_SIZE / orig_h)
        new_w, new_h = max(1, int(round(orig_w * scale))), max(1, int(round(orig_h * scale)))
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((self.INPUT_SIZE, self.INPUT_SIZE, 3), dtype=np.uint8)
        canvas[:new_h, :new_w] = resized

        blob = (canvas.astype(np.float32) - 127.5) / 128.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        outputs = self.session.run(None, {self.input_name: blob})

        fmc = len(self.STRIDES)
        dets: list[DetectedFace] = []
        for idx, stride in enumerate(self.STRIDES):
            scores = outputs[idx].reshape(-1)
            keep = np.where(scores >= score_thresh)[0]
            if keep.size == 0:
                continue
            centers = self._anchor_centers(stride)[keep]
            bbox_preds = outputs[idx + fmc].reshape(-1, 4)[keep] * stride
            kps_preds = outputs[idx + 2 * fmc].reshape(-1, 10)[keep] * stride

            x1 = np.clip((centers[:, 0] - bbox_preds[:, 0]) / scale, 0.0, orig_w)
            y1 = np.clip((centers[:, 1] - bbox_preds[:, 1]) / scale, 0.0, orig_h)
            x2 = np.clip((centers[:, 0] + bbox_preds[:, 2]) / scale, 0.0, orig_w)
            y2 = np.clip((centers[:, 1] + bbox_preds[:, 3]) / scale, 0.0, orig_h)

            kps = kps_preds.reshape(-1, 5, 2)
            kps[..., 0] = (kps[..., 0] + centers[:, 0:1]) / scale
            kps[..., 1] = (kps[..., 1] + centers[:, 1:2]) / scale

            for j in range(keep.size):
                dets.append(
                    DetectedFace(
                        bbox=(float(x1[j]), float(y1[j]), float(x2[j]), float(y2[j])),
                        score=float(scores[keep[j]]),
                        kps=kps[j].astype(np.float32),
                    )
                )
        return _nms(dets, iou_thresh=iou_thresh)

    def detect(
        self,
        rgb: np.ndarray,
        *,
        use_tiling: bool = False,
        score_thresh: float = 0.5,
        iou_thresh: float = 0.4,
    ) -> list[DetectedFace]:
        h, w = rgb.shape[:2]
        # Tightly cropped small portraits (e.g. ORL 92x112) need a small border for SCRFD.
        if min(h, w) < 220:
            pad = max(24, min(h, w) // 3)
            padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            raw = self._detect_single(padded, score_thresh=score_thresh, iou_thresh=iou_thresh)
            adjusted = []
            for d in raw:
                x1 = float(np.clip(d.bbox[0] - pad, 0.0, w))
                y1 = float(np.clip(d.bbox[1] - pad, 0.0, h))
                x2 = float(np.clip(d.bbox[2] - pad, 0.0, w))
                y2 = float(np.clip(d.bbox[3] - pad, 0.0, h))
                adjusted.append(DetectedFace((x1, y1, x2, y2), d.score, d.kps - pad))
            return adjusted

        all_dets = self._detect_single(rgb, score_thresh=score_thresh, iou_thresh=iou_thresh)
        if use_tiling and (w >= 800 or h >= 600):
            tile_w = int(round(w * 0.6))
            tile_h = int(round(h * 0.6))
            xs = (0, max(0, w - tile_w))
            ys = (0, max(0, h - tile_h))
            for ty in ys:
                for tx in xs:
                    tile = rgb[ty : ty + tile_h, tx : tx + tile_w]
                    for d in self._detect_single(tile, score_thresh=score_thresh, iou_thresh=iou_thresh):
                        all_dets.append(
                            DetectedFace(
                                bbox=(d.bbox[0] + tx, d.bbox[1] + ty, d.bbox[2] + tx, d.bbox[3] + ty),
                                score=d.score,
                                kps=d.kps + np.array([tx, ty], dtype=np.float32),
                            )
                        )
            all_dets = _nms(all_dets, iou_thresh=iou_thresh)
        return all_dets


class FaceEncoder:
    """SCRFD face detector + ArcFace ResNet50 (512-dim) embedding extractor."""

    def __init__(self, det_model: Path = DET_MODEL, rec_model: Path = REC_MODEL):
        if not rec_model.is_file():
            raise FileNotFoundError(f"Thiếu model ArcFace tại {rec_model}.")
        self.detector = SCRFDDetector(det_model)
        self.rec_session = _ort_session(rec_model)
        self.rec_input = self.rec_session.get_inputs()[0].name

    @staticmethod
    def align_face(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
        matrix, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if matrix is None:
            raise ValueError("Không căn chỉnh được khuôn mặt.")
        return cv2.warpAffine(rgb, matrix, (112, 112), borderValue=0.0)

    def encode_aligned(self, aligned_rgb: np.ndarray) -> np.ndarray:
        blob = (aligned_rgb.astype(np.float32) - 127.5) / 127.5
        blob = np.transpose(blob, (2, 0, 1))[None, ...]
        vector = self.rec_session.run(None, {self.rec_input: blob})[0].ravel().astype(np.float32)
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Model không tạo được vector khuôn mặt hợp lệ.")
        return vector / norm

    def detect_and_encode(
        self, rgb: np.ndarray, *, use_tiling: bool = False, score_thresh: float = 0.5
    ) -> list[tuple[DetectedFace, np.ndarray]]:
        faces = self.detector.detect(rgb, use_tiling=use_tiling, score_thresh=score_thresh)
        results = []
        for face in faces:
            try:
                aligned = self.align_face(rgb, face.kps)
                vec = self.encode_aligned(aligned)
            except ValueError:
                continue
            results.append((face, vec))
        return results

    def embedding(self, file, detector=None):
        return self.encode_photo(load_photo(file), detector)[0]

    def encode_photo(self, photo, detector=None):
        rgb = np.asarray(photo.convert("RGB"))
        faces = self.detector.detect(rgb, use_tiling=False, score_thresh=0.45)
        if not faces:
            raise FaceDetectionError("Không tìm thấy khuôn mặt. Hãy thử ảnh chân dung rõ nét.")
        if len(faces) > 1:
            raise FaceDetectionError("Tìm thấy nhiều khuôn mặt. Hãy chọn ảnh chỉ có một người.")
        aligned = self.align_face(rgb, faces[0].kps)
        vector = self.encode_aligned(aligned)
        landmarks = None
        if detector is not None:
            try:
                landmarks = detect_landmarks(detector, photo)
            except FaceDetectionError:
                landmarks = None
        return vector, landmarks


class Recognizer(FaceEncoder):
    def __init__(self, samples):
        super().__init__()
        features, labels = [], []
        for person, raw in samples:
            try:
                features.append(self.embedding(io.BytesIO(raw)))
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
        penalty = 0.1 * np.eye(matrix.shape[1])
        self.weights = np.linalg.solve(
            matrix.T @ matrix + penalty, matrix.T @ (targets - self.class_mean),
        )

    def predict(self, file, detector=None):
        vector = self.embedding(file, detector)
        scores = (vector - self.feature_mean) @ self.weights + self.class_mean
        return int(self.people[scores.argmax()])
