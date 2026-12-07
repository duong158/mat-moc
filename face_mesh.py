"""Render the MediaPipe landmark graph of a portrait."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps


MODEL_PATH = Path(__file__).with_name("face_landmarker.task")


def create_landmarker(model_path=MODEL_PATH):
    import mediapipe as mp
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        num_faces=2,
    )
    return vision.FaceLandmarker.create_from_options(options)


class FaceDetectionError(ValueError):
    pass


def detect_landmarks(model, photo):
    import mediapipe as mp
    import numpy as np

    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(photo))
    faces = model.detect(image).face_landmarks
    if len(faces) != 1:
        raise FaceDetectionError(
            "Không tìm thấy khuôn mặt. Hãy thử ảnh chân dung rõ nét."
            if not faces else "Tìm thấy nhiều khuôn mặt. Hãy chọn ảnh chỉ có một người."
        )
    return faces[0]


def analyze_face(image_path, model_path=MODEL_PATH):
    photo = load_photo(image_path)
    with create_landmarker(model_path) as model:
        landmarks = detect_landmarks(model, photo)
    return render_mesh(photo, landmarks)


def load_photo(file):
    with Image.open(file) as source:
        if source.width * source.height > 25_000_000:
            raise ValueError("Ảnh vượt quá giới hạn 25 megapixel.")
        return ImageOps.exif_transpose(source).convert("RGB")


def render_mesh(photo, landmarks):
    from mediapipe.tasks.python import vision

    connections = vision.FaceLandmarksConnections
    mesh = connections.FACE_LANDMARKS_TESSELATION
    features = (connections.FACE_LANDMARKS_CONTOURS
                + connections.FACE_LANDMARKS_LEFT_IRIS
                + connections.FACE_LANDMARKS_RIGHT_IRIS)
    edges = sorted({tuple(sorted((edge.start, edge.end))) for edge in mesh + features})

    preview = ImageOps.contain(photo, (650, 650), Image.Resampling.LANCZOS)
    width, height = preview.size
    vertices = [(point.x * width, point.y * height) for point in landmarks]
    overlay = preview.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    for edge in mesh:
        draw.line((vertices[edge.start], vertices[edge.end]), fill=(53, 225, 214, 145))
    for edge in features:
        draw.line((vertices[edge.start], vertices[edge.end]), fill=(255, 215, 105, 255), width=2)
    for x, y in vertices:
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(234, 255, 252, 220))

    graph = {
        "model": "MediaPipe Face Landmarker",
        "nodes": [{"x": p.x, "y": p.y, "z": p.z} for p in landmarks],
        "edges": edges,
    }
    return preview, overlay, graph


def save_comparison(output, preview, overlay):
    width, height = preview.size
    comparison = Image.new("RGB", (2 * width + 12, height), "#162832")
    comparison.paste(preview, (0, 0))
    comparison.paste(overlay, (width + 12, 0))
    comparison.save(output, format="PNG")


def save_graph(output, graph):
    output.write_text(json.dumps(graph, separators=(",", ":")), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="Output PNG")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--graph", type=Path, help="Optional graph JSON")
    args = parser.parse_args()
    try:
        preview, overlay, graph = analyze_face(args.image, args.model)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    save_comparison(args.output, preview, overlay)
    if args.graph:
        save_graph(args.graph, graph)
    print(f"{len(graph['nodes'])} diem, {len(graph['edges'])} canh: {args.output}")


if __name__ == "__main__":
    main()
