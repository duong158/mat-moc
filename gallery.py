"""Persist personal face samples separately from the bundled ORL dataset."""
from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import io
import os
from pathlib import Path
import sqlite3
import sys
from threading import Lock
from typing import Literal
import unicodedata

import numpy as np
from PIL import Image

from face_mesh import create_landmarker, load_photo
from recognition import FaceEncoder


MATCH_THRESHOLD = 0.35
MAX_PHOTO_BYTES = 10 * 1024 * 1024
MAX_BATCH = 8
VECTOR_SIZE = 512
VECTOR_BYTES = VECTOR_SIZE * 4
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


def _is_dir_writable(directory: Path) -> bool:
    try:
        probe = directory / f".matmoc_write_test_{os.getpid()}"
        probe.write_bytes(b"")
        probe.unlink()
        return True
    except OSError:
        return False


def _default_db_path() -> Path:
    env_db = os.environ.get("MATMOC_DB")
    if env_db:
        return Path(env_db)
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidate = exe_dir / "face_profiles.sqlite3"
        if candidate.exists():
            if os.access(candidate, os.W_OK) and _is_dir_writable(exe_dir):
                return candidate
        elif _is_dir_writable(exe_dir):
            return candidate
        local_app = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Matmoc"
        local_app.mkdir(parents=True, exist_ok=True)
        return local_app / "face_profiles.sqlite3"
    return Path(__file__).resolve().parent / "face_profiles.sqlite3"


class FaceDirectory:
    def __init__(self, path=None):
        self.path = Path(path) if path else _default_db_path()
        self.encoder = None
        self.encoder_lock = Lock()
        self._cache_lock = Lock()
        self._cache_sig = None
        self._cached_profiles: list[Profile] = []
        self._cached_matrix: np.ndarray | None = None
        self._version = 0
        with closing(self.connect()) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            existing_cols = {row[1] for row in db.execute("PRAGMA table_info(face_samples)")}
            if existing_cols and "embedding" not in existing_cols:
                # Old 128-dim SFace schema is incompatible with 512-dim ArcFace embeddings.
                db.execute("DROP TABLE face_samples")
                db.execute("DROP TABLE IF EXISTS profiles")
            db.execute("""CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 100)
            )""")
            db.execute(f"""CREATE TABLE IF NOT EXISTS face_samples (
                photo_hash BLOB NOT NULL PRIMARY KEY CHECK(length(photo_hash) = 32),
                profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
                embedding BLOB NOT NULL CHECK(length(embedding) = {VECTOR_BYTES}),
                thumbnail BLOB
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

    def get_encoder(self) -> FaceEncoder:
        with self.encoder_lock:
            if self.encoder is None:
                self.encoder = FaceEncoder()
            return self.encoder

    def encode(self, photos, *, with_landmarks: bool = False):
        if not 1 <= len(photos) <= MAX_BATCH:
            raise ValueError(f"Chọn từ 1 đến {MAX_BATCH} ảnh.")
        with self.encoder_lock:
            if self.encoder is None:
                self.encoder = FaceEncoder()
            if with_landmarks:
                with create_landmarker() as detector:
                    yield from self._encode_batch(photos, detector)
            else:
                yield from self._encode_batch(photos, None)

    def _encode_batch(self, photos, detector):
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

    def _db_signature(self):
        db_path = Path(self.path)
        wal_path = Path(f"{db_path}-wal")
        sig = [self._version]
        for target in (db_path, wal_path):
            try:
                st = target.stat()
                sig.append((st.st_mtime_ns, st.st_size))
            except OSError:
                sig.append(None)
        return tuple(sig)

    def _load_matrix(self):
        with self._cache_lock:
            sig = self._db_signature()
            if sig == self._cache_sig:
                return self._cached_profiles, self._cached_matrix
            with closing(self.connect()) as db:
                rows = db.execute("""SELECT p.id, p.name, COUNT(*) OVER (PARTITION BY p.id),
                    s.embedding FROM face_samples s JOIN profiles p ON p.id = s.profile_id
                    ORDER BY p.id, s.photo_hash""").fetchall()
            if rows:
                profiles = [Profile(*row[:3]) for row in rows]
                matrix = np.stack([np.frombuffer(row[3], dtype=VECTOR_TYPE) for row in rows])
            else:
                profiles = []
                matrix = None
            self._cached_profiles = profiles
            self._cached_matrix = matrix
            self._cache_sig = self._db_signature()
            return profiles, matrix

    def _invalidate_cache(self):
        with self._cache_lock:
            self._version += 1
            self._cache_sig = None

    def search(self, vector, threshold=MATCH_THRESHOLD):
        profiles, matrix = self._load_matrix()
        if matrix is None:
            return Match("empty")
        vec = np.asarray(vector, dtype=np.float32)
        scores = np.clip(matrix @ vec, -1.0, 1.0)
        best = int(scores.argmax())
        score = float(scores[best])
        if score < threshold:
            return Match("unknown", score)
        return Match("matched", score, profiles[best])

    def search_many(self, vectors, threshold=MATCH_THRESHOLD):
        if not vectors:
            return []
        profiles, matrix = self._load_matrix()
        if matrix is None:
            return [Match("empty") for _ in vectors]
        queries = np.stack([np.asarray(v, dtype=np.float32) for v in vectors])
        scores_mat = np.clip(queries @ matrix.T, -1.0, 1.0)
        best_indices = scores_mat.argmax(axis=1)
        results = []
        for row_idx, best in enumerate(best_indices):
            score = float(scores_mat[row_idx, int(best)])
            if score < threshold:
                results.append(Match("unknown", score))
            else:
                results.append(Match("matched", score, profiles[int(best)]))
        return results

    def profile_photo(self, profile_id):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT thumbnail FROM face_samples WHERE profile_id = ? AND thumbnail IS NOT NULL LIMIT 1",
                (profile_id,),
            ).fetchone()
        if not row or not row[0]:
            return None
        return Image.open(io.BytesIO(row[0])).convert("RGB")

    @staticmethod
    def _make_thumbnail(photo):
        thumb = photo.copy()
        thumb.thumbnail((360, 360), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="JPEG", quality=88)
        return buf.getvalue()

    def enroll(self, photos, *, name=None, profile_id=None):
        if profile_id is None:
            name = normalize_name(name or "")
        samples = [
            (
                sha256(data).digest(),
                np.asarray(vector, dtype=VECTOR_TYPE).tobytes(),
                self._make_thumbnail(photo),
                filename,
            )
            for (filename, data), (photo, vector, _) in zip(photos, self.encode(photos), strict=True)
        ]
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if profile_id is None:
                profile_id = db.execute("INSERT INTO profiles(name) VALUES (?)", (name,)).lastrowid
            else:
                self._get_profile(db, profile_id)
            for digest, vector, thumbnail, filename in samples:
                inserted = db.execute("""INSERT INTO face_samples(photo_hash, profile_id, embedding, thumbnail)
                    VALUES (?, ?, ?, ?) ON CONFLICT(photo_hash) DO NOTHING""",
                    (digest, profile_id, vector, thumbnail))
                if not inserted.rowcount:
                    raise PhotoAlreadySaved(f"{filename} · Ảnh này đã có trong hồ sơ.")
            profile = self._get_profile(db, profile_id)
        self._invalidate_cache()
        return profile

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
            profile = self._get_profile(db, profile_id)
        self._invalidate_cache()
        return profile

    def delete(self, profile_id):
        with closing(self.connect()) as db, db:
            deleted = db.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
            if not deleted.rowcount:
                raise ProfileNotFound("Hồ sơ không còn tồn tại.")
        self._invalidate_cache()

    def profile_samples(self, profile_id):
        with closing(self.connect()) as db:
            rows = db.execute(
                "SELECT hex(photo_hash), thumbnail FROM face_samples WHERE profile_id = ? ORDER BY photo_hash",
                (profile_id,),
            ).fetchall()
        result = []
        for hash_hex, thumb_bytes in rows:
            img = Image.open(io.BytesIO(thumb_bytes)).convert("RGB") if thumb_bytes else None
            result.append((hash_hex, img))
        return result

    def delete_sample(self, photo_hash_hex):
        with closing(self.connect()) as db, db:
            deleted = db.execute(
                "DELETE FROM face_samples WHERE photo_hash = ?",
                (bytes.fromhex(photo_hash_hex),),
            )
            if not deleted.rowcount:
                raise ProfileNotFound("Mẫu ảnh không còn tồn tại.")
        self._invalidate_cache()

    def stats(self):
        db_path = Path(self.path)
        size_bytes = db_path.stat().st_size if db_path.is_file() else 0
        with closing(self.connect()) as db:
            profile_count = db.execute("SELECT COUNT(*) FROM profiles").fetchone()[0]
            sample_count = db.execute("SELECT COUNT(*) FROM face_samples").fetchone()[0]
        return {
            "path": db_path,
            "size_bytes": size_bytes,
            "profiles": int(profile_count),
            "samples": int(sample_count),
            "vector_dim": VECTOR_SIZE,
        }
