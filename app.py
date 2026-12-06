"""Closed-set recognition of cropped portraits from the Cambridge ORL dataset."""
import argparse
import hashlib
import io
from pathlib import Path
import sqlite3
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
DB = ROOT / "faces.sqlite3"
URL = "https://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip"
SHA256 = "509d763bd2276aa054d260d7f1000e8be212738134f2f83d8ff13bc2adf1c8ec"


def prepare(archive):
    if archive:
        data = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Sai SHA-256 cua bo anh ORL.")
    with ZipFile(io.BytesIO(data)) as source, sqlite3.connect(DB) as db:
        db.execute("BEGIN")
        db.execute("""CREATE TABLE IF NOT EXISTS samples (
            person INTEGER NOT NULL, shot INTEGER NOT NULL,
            split TEXT NOT NULL CHECK(split IN ('gallery','test')),
            pgm BLOB NOT NULL, PRIMARY KEY(person, shot))""")
        for person in range(1, 41):
            for shot in range(1, 11):
                raw = source.read(f"s{person}/{shot}.pgm")
                split = "gallery" if shot <= 8 else "test"
                db.execute("INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?)",
                           (person, shot, split, raw))
    print("SQLite: 320 gallery + 80 test.")


def descriptor(file):
    with Image.open(file) as im:
        gray = ImageOps.exif_transpose(im).convert("L").resize((32, 40), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float32).ravel()
    centered = pixels - pixels.mean()
    norm = np.linalg.norm(centered)
    if norm == 0:
        raise ValueError("Anh mot mau, khong the doi chieu.")
    return centered / norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("--archive", type=Path)
    commands.add_parser("test")
    commands.add_parser("predict").add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive)
        return
    if not DB.is_file():
        parser.error("Chay python app.py prepare truoc.")
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT person, pgm FROM samples WHERE split='gallery' ORDER BY person, shot").fetchall()
        labels = [person for person, _ in rows]
        gallery = np.stack([descriptor(io.BytesIO(raw)) for _, raw in rows])

        def predict(file):
            scores = np.einsum("ij,j->i", gallery, descriptor(file))
            return labels[int(scores.argmax())]

        if args.command == "predict":
            print(f"Mau gan nhat: s{predict(args.image)}")
        else:
            tests = db.execute("SELECT person, pgm FROM samples WHERE split='test'").fetchall()
            correct = sum(predict(io.BytesIO(raw)) == person for person, raw in tests)
            print(f"Dung {correct}/{len(tests)} ({correct / len(tests):.2%})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sqlite3.Error) as error:
        raise SystemExit(str(error))
