"""Render the MediaPipe landmark graph of a portrait."""

import argparse
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageOps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path, help="Output PNG")
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).with_name("face_landmarker.task"))
    parser.add_argument("--graph", type=Path, help="Optional graph JSON")
    args = parser.parse_args()

    with Image.open(args.image) as source:
        photo = ImageOps.exif_transpose(source).convert("RGB")
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        num_faces=2,
    )
    with vision.FaceLandmarker.create_from_options(options) as model:
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(photo))
        faces = model.detect(image).face_landmarks
    if len(faces) != 1:
        parser.error(f"Can anh co dung mot khuon mat. Tim thay {len(faces)}.")

    landmarks = faces[0]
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

    comparison = Image.new("RGB", (2 * width + 12, height), "#162832")
    comparison.paste(preview, (0, 0))
    comparison.paste(overlay, (width + 12, 0))
    comparison.save(args.output, format="PNG")
    if args.graph:
        graph = {
            "model": "MediaPipe Face Landmarker",
            "nodes": [{"x": p.x, "y": p.y, "z": p.z} for p in landmarks],
            "edges": edges,
        }
        args.graph.write_text(json.dumps(graph, separators=(",", ":")), encoding="utf-8")
    print(f"{len(landmarks)} diem, {len(edges)} canh: {args.output}")


if __name__ == "__main__":
    main()
