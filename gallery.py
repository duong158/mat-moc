"""Persist personal face samples separately from the bundled ORL dataset."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import io
import os
from pathlib import Path
import sqlite3
from threading import Lock
from typing import Literal
import unicodedata

import numpy as np
from PIL import Image

from face_mesh import create_landmarker, load_photo
from recognition import FaceEncoder


MATCH_THRESHOLD = 0.45
MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_BATCH = 8
VECTOR_SIZE = 128
VECTOR_TYPE = np.dtype("<f4")


@dataclass
class Profile:
    id: int
    name: str
    sample_count: int


@dataclass
class Match:
    status: Literal["empty", "unknown", "matched"]
    score: float | None = None
    profile: Profile | None = None


class PhotoAlreadySaved(ValueError):
    pass


class ProfileNotFound(LookupError):
    pass


def read_photo_bytes(file):
    data = file.read(MAX_PHOTO_BYTES + 1)
    if len(data) > MAX_PHOTO_BYTES:
        raise ValueError("Mỗi ảnh tối đa 10 MB.")
    return data


def read_photo_path(path):
    with path.open("rb") as file:
        return read_photo_bytes(file)


def normalize_name(name):
    name = unicodedata.normalize("NFC", " ".join(name.split()))
    if not 1 <= len(name) <= 100:
        raise ValueError("Tên phải có từ 1 đến 100 ký tự.")
    return name


def find_match(vector, samples, threshold=MATCH_THRESHOLD):
    if not samples:
        return Match("empty")
    matrix = np.stack([sample for _, sample in samples])
    scores = np.clip(matrix @ vector, -1.0, 1.0)
    best = int(scores.argmax())
    score = float(scores[best])
    if score < threshold:
        return Match("unknown", score)
    return Match("matched", score, samples[best][0])


class FaceDirectory:
    def __init__(self, path=None):
        self.path = path or os.environ.get("MATMOC_DB") or Path(__file__).with_name(
            "face_profiles.sqlite3"
        )
        self.encoder = None
        self.encoder_lock = Lock()
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 100)
            )""")
            db.execute("""CREATE TABLE IF NOT EXISTS face_samples (
                photo_hash BLOB NOT NULL PRIMARY KEY CHECK(length(photo_hash) = 32),
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                sface_2021dec BLOB NOT NULL CHECK(length(sface_2021dec) = 512)
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS samples_by_profile ON face_samples(profile_id)")

    def connect(self):
        db = sqlite3.connect(self.path)
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def profiles(self):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT p.id, p.name, COUNT(s.photo_hash)
                FROM profiles p LEFT JOIN face_samples s ON p.id = s.profile_id
                GROUP BY p.id ORDER BY p.name COLLATE NOCASE, p.id""").fetchall()
        return [Profile(*row) for row in rows]

    def encode(self, photos):
        if not 1 <= len(photos) <= MAX_BATCH:
            raise ValueError(f"Chọn từ 1 đến {MAX_BATCH} ảnh.")
        with self.encoder_lock:
            if self.encoder is None:
                self.encoder = FaceEncoder()
            with create_landmarker() as detector:
                for filename, data in photos:
                    try:
                        if len(data) > MAX_PHOTO_BYTES:
                            raise ValueError("Mỗi ảnh tối đa 10 MB.")
                        photo = load_photo(io.BytesIO(data))
                        vector, landmarks = self.encoder.encode_photo(photo, detector)
                    except (OSError, Image.DecompressionBombError) as error:
                        raise ValueError(f"{filename} · Không đọc được ảnh.") from error
                    except ValueError as error:
                        raise ValueError(f"{filename} · {error}") from error
                    yield photo, vector, landmarks

    def search(self, vector):
        with closing(self.connect()) as db:
            rows = db.execute("""SELECT p.id, p.name, COUNT(*) OVER (PARTITION BY p.id),
                s.sface_2021dec FROM face_samples s JOIN profiles p ON p.id = s.profile_id
                ORDER BY p.id, s.photo_hash""").fetchall()
        samples = [(Profile(*row[:3]), np.frombuffer(row[3], dtype=VECTOR_TYPE)) for row in rows]
        return find_match(vector, samples)

    def enroll(self, photos, *, name=None, profile_id=None):
        if profile_id is None:
            name = normalize_name(name or "")
        samples = [
            (sha256(data).digest(), np.asarray(vector, dtype=VECTOR_TYPE).tobytes(), filename)
            for (filename, data), (_, vector, _) in zip(photos, self.encode(photos), strict=True)
        ]
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if profile_id is None:
                profile_id = db.execute("INSERT INTO profiles(name) VALUES (?)", (name,)).lastrowid
            else:
                self._get_profile(db, profile_id)
            for digest, vector, filename in samples:
                inserted = db.execute("""INSERT INTO face_samples VALUES (?, ?, ?)
                    ON CONFLICT(photo_hash) DO NOTHING""", (digest, profile_id, vector))
                if not inserted.rowcount:
                    raise PhotoAlreadySaved(f"{filename} · Ảnh này đã có trong hồ sơ.")
            return self._get_profile(db, profile_id)

    def _get_profile(self, db, profile_id):
        row = db.execute("""SELECT p.id, p.name, COUNT(s.photo_hash)
            FROM profiles p LEFT JOIN face_samples s ON p.id = s.profile_id
            WHERE p.id = ? GROUP BY p.id""", (profile_id,)).fetchone()
        if row is None:
            raise ProfileNotFound("Hồ sơ không còn tồn tại.")
        return Profile(*row)

    def rename(self, profile_id, name):
        with closing(self.connect()) as db, db:
            db.execute("UPDATE profiles SET name = ? WHERE id = ?", (normalize_name(name), profile_id))
            return self._get_profile(db, profile_id)

    def delete(self, profile_id):
        with closing(self.connect()) as db, db:
            deleted = db.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
            if not deleted.rowcount:
                raise ProfileNotFound("Hồ sơ không còn tồn tại.")
