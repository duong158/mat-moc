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


DET_MODEL = _resolve_model("det_10g.onnx")
REC_MODEL = _resolve_model("w600k_r50.onnx")


def _ort_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 4) // 2))
    opts.log_severity_level = 3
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


def _nms(
    dets: list[DetectedFace], iou_thresh: float = 0.4, contain_thresh: float = 0.75
) -> list[DetectedFace]:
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
        contain = inter / (np.minimum(areas[i], areas[rest]) + 1e-6)
        order = rest[(iou <= iou_thresh) & (contain <= contain_thresh)]
    return keep


def _similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Closed-form 2D Umeyama similarity transform mapping 5 source landmarks to dst."""
    src_f = np.asarray(src, dtype=np.float64)
    dst_f = np.asarray(dst, dtype=np.float64)
    src_mean = src_f.mean(axis=0)
    dst_mean = dst_f.mean(axis=0)
    src_c = src_f - src_mean
    dst_c = dst_f - dst_mean
    var = float((src_c ** 2).sum() / src_f.shape[0])
    if var <= 1e-12:
        return None
    cov = (dst_c.T @ src_c) / src_f.shape[0]
    u, s, vt = np.linalg.svd(cov)
    d = np.ones(2, dtype=np.float64)
    if np.linalg.det(cov) < 0:
        d[1] = -1.0
    r = u @ np.diag(d) @ vt
    scale = float((s * d).sum() / var)
    t = dst_mean - scale * (r @ src_mean)
    mat = np.zeros((2, 3), dtype=np.float32)
    mat[:, :2] = scale * r
    mat[:, 2] = t
    return mat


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

        blob = cv2.dnn.blobFromImage(
            canvas,
            1.0 / 128.0,
            (self.INPUT_SIZE, self.INPUT_SIZE),
            (127.5, 127.5, 127.5),
            swapRB=False,
            crop=False,
        )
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
            margin = 2.0
            for ty in ys:
                for tx in xs:
                    tile = rgb[ty : ty + tile_h, tx : tx + tile_w]
                    for d in self._detect_single(tile, score_thresh=score_thresh, iou_thresh=iou_thresh):
                        if (
                            (tx > 0 and d.bbox[0] < margin)
                            or (tx + tile_w < w and d.bbox[2] > tile_w - margin)
                            or (ty > 0 and d.bbox[1] < margin)
                            or (ty + tile_h < h and d.bbox[3] > tile_h - margin)
                        ):
                            continue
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
        matrix = _similarity_transform(kps, ARCFACE_DST)
        if matrix is None:
            raise ValueError("Không căn chỉnh được khuôn mặt.")
        return cv2.warpAffine(rgb, matrix, (112, 112), borderValue=0.0)

    def encode_aligned_batch(self, aligned_faces: list[np.ndarray]) -> list[np.ndarray | None]:
        if not aligned_faces:
            return []
        blob = cv2.dnn.blobFromImages(
            aligned_faces,
            1.0 / 127.5,
            (112, 112),
            (127.5, 127.5, 127.5),
            swapRB=False,
            crop=False,
        )
        raw = self.rec_session.run(None, {self.rec_input: blob})[0]
        vectors = np.asarray(raw, dtype=np.float32).reshape(len(aligned_faces), -1)
        norms = np.linalg.norm(vectors, axis=1)
        results: list[np.ndarray | None] = []
        for idx in range(len(aligned_faces)):
            norm = float(norms[idx])
            if not np.isfinite(norm) or norm <= 0:
                results.append(None)
            else:
                results.append(vectors[idx] / norm)
        return results

    def encode_aligned(self, aligned_rgb: np.ndarray) -> np.ndarray:
        vec = self.encode_aligned_batch([aligned_rgb])[0]
        if vec is None:
            raise ValueError("Model không tạo được vector khuôn mặt hợp lệ.")
        return vec

    def detect_and_encode(
        self, rgb: np.ndarray, *, use_tiling: bool = False, score_thresh: float = 0.5
    ) -> list[tuple[DetectedFace, np.ndarray]]:
        faces = self.detector.detect(rgb, use_tiling=use_tiling, score_thresh=score_thresh)
        valid_faces: list[DetectedFace] = []
        aligned_list: list[np.ndarray] = []
        for face in faces:
            try:
                aligned_list.append(self.align_face(rgb, face.kps))
                valid_faces.append(face)
            except ValueError:
                continue
        vectors = self.encode_aligned_batch(aligned_list)
        return [
            (face, vec)
            for face, vec in zip(valid_faces, vectors, strict=True)
            if vec is not None
        ]

    def embedding(self, file, detector=None):
        return self.encode_photo(load_photo(file), detector)[0]

    def encode_photo(self, photo, detector=None, *, flip_tta: bool = True):
        rgb = np.asarray(photo.convert("RGB"))
        faces = self.detector.detect(rgb, use_tiling=False, score_thresh=0.45)
        if not faces:
            raise FaceDetectionError("Không tìm thấy khuôn mặt. Hãy thử ảnh chân dung rõ nét.")
        if len(faces) > 1:
            raise FaceDetectionError("Tìm thấy nhiều khuôn mặt. Hãy chọn ảnh chỉ có một người.")
        aligned = self.align_face(rgb, faces[0].kps)
        if flip_tta:
            v1, v2 = self.encode_aligned_batch([aligned, cv2.flip(aligned, 1)])
            if v1 is None or v2 is None:
                raise ValueError("Model không tạo được vector khuôn mặt hợp lệ.")
            combined = v1 + v2
            norm = float(np.linalg.norm(combined))
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError("Model không tạo được vector khuôn mặt hợp lệ.")
            vector = combined / norm
        else:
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
        aligned_pairs: list[np.ndarray] = []
        labels: list[int] = []
        for person, raw in samples:
            photo = load_photo(io.BytesIO(raw))
            rgb = np.asarray(photo.convert("RGB"))
            faces = self.detector.detect(rgb, use_tiling=False, score_thresh=0.45)
            if len(faces) != 1:
                continue
            try:
                aligned = self.align_face(rgb, faces[0].kps)
            except ValueError:
                continue
            aligned_pairs.append(aligned)
            aligned_pairs.append(cv2.flip(aligned, 1))
            labels.append(person)

        features: list[np.ndarray] = []
        valid_labels: list[int] = []
        chunk_pairs = 16
        for start in range(0, len(labels), chunk_pairs):
            end = min(len(labels), start + chunk_pairs)
            vecs = self.encode_aligned_batch(aligned_pairs[2 * start : 2 * end])
            for offset, label in enumerate(labels[start:end]):
                v1, v2 = vecs[2 * offset], vecs[2 * offset + 1]
                if v1 is None or v2 is None:
                    continue
                combined = v1 + v2
                norm = float(np.linalg.norm(combined))
                if np.isfinite(norm) and norm > 0:
                    features.append(combined / norm)
                    valid_labels.append(label)

        self.people, indices = np.unique(valid_labels, return_inverse=True)
        missing = {person for person, _ in samples} - set(self.people)
        if not len(self.people) or missing:
            raise ValueError("Không đủ ảnh hợp lệ để học toàn bộ danh tính trong SQLite.")
        self.training_count = len(valid_labels)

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
