"""Closed-set recognition of cropped portraits from the Cambridge ORL dataset."""
import argparse
import hashlib
import io
from pathlib import Path
import sqlite3
from urllib.request import urlopen
from zipfile import ZipFile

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


def load_recognizer():
    from recognition import Recognizer

    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        samples = db.execute(
            "SELECT person, pgm FROM samples WHERE split='gallery' ORDER BY person, shot"
        ).fetchall()
    return Recognizer(samples)


def evaluate_search():
    from contextlib import closing
    from face_mesh import FaceDetectionError, create_landmarker
    from gallery import MATCH_THRESHOLD, Profile, find_match
    from recognition import FaceEncoder

    # Register s1 through s20. Test images from s21 through s40 simulate unseen identities.
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT person, split, pgm FROM samples
            WHERE split = 'test' OR person <= 20 ORDER BY split, person, shot""").fetchall()
    encoder = FaceEncoder()
    samples, queries = [], []
    with create_landmarker() as detector:
        for person, split, raw in rows:
            try:
                vector = encoder.embedding(io.BytesIO(raw), detector)
            except FaceDetectionError:
                vector = None
            if split == "test":
                queries.append((person, vector))
            elif vector is not None:
                samples.append((Profile(person, f"s{person}", 0), vector))

    if {profile.id for profile, _ in samples} != set(range(1, 21)):
        raise ValueError("Không đủ mẫu hợp lệ để đánh giá 20 danh tính đăng ký.")
    known_total = sum(person <= 20 for person, _ in queries)
    unknown_total = len(queries) - known_total
    if not known_total or not unknown_total:
        raise ValueError("SQLite thiếu ảnh truy vấn của người đã đăng ký hoặc người lạ.")

    correct = wrong_known = missed_known = false_accept = rejected_unknown = invalid = 0
    for person, vector in queries:
        if vector is None:
            invalid += 1
            missed_known += person <= 20
            continue
        match = find_match(vector, samples)
        if person <= 20:
            if match.profile is None:
                missed_known += 1
            elif match.profile.id == person:
                correct += 1
            else:
                wrong_known += 1
        elif match.profile is None:
            rejected_unknown += 1
        else:
            false_accept += 1

    print(f"Nguong cosine: {MATCH_THRESHOLD:.2f} | {len(samples)} mau dang ky")
    print(f"Nguoi da dang ky: dung {correct}/{known_total}, nham {wrong_known}, bo sot {missed_known}")
    print(f"Nguoi la: nhan nham {false_accept}/{unknown_total} ({false_accept / unknown_total:.1%}), "
          f"tu choi theo diem {rejected_unknown}")
    print(f"Anh truy van khong co dung mot mat: {invalid}")


def seed_demo(directory=None):
    from contextlib import closing
    from PIL import Image
    from gallery import FaceDirectory, PhotoAlreadySaved

    directory = directory or FaceDirectory()
    examples_dir = ROOT / "examples"
    examples_dir.mkdir(exist_ok=True)
    with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
        enroll_rows = db.execute(
            "SELECT person, shot, pgm FROM samples WHERE person IN (1, 2, 3) AND shot <= 3 ORDER BY person, shot"
        ).fetchall()
        probe_rows = db.execute(
            "SELECT person, shot, pgm FROM samples WHERE (person = 2 AND shot = 9) OR (person = 20 AND shot = 9)"
        ).fetchall()

    by_person = {}
    for person, shot, raw in enroll_rows:
        by_person.setdefault(person, []).append((f"s{person}-{shot}.pgm", raw))

    added = 0
    for person, photos in by_person.items():
        try:
            directory.enroll(photos, name=f"Mẫu ORL s{person}")
            added += 1
        except PhotoAlreadySaved:
            pass

    probe_names = {(2, 9): "s2-9.png", (20, 9): "stranger-s20-9.png"}
    for person, shot, raw in probe_rows:
        target = examples_dir / probe_names[(person, shot)]
        if not target.exists():
            Image.open(io.BytesIO(raw)).save(target, format="PNG")
    return added


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("--archive", type=Path)
    commands.add_parser("test")
    commands.add_parser("evaluate-search", help="Measure ORL search for enrolled and unseen identities")
    commands.add_parser("seed-demo", help="Enroll sample ORL profiles and export demo probe images")
    commands.add_parser("predict").add_argument("image", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.archive)
        return
    if not DB.is_file():
        parser.error("Chay python app.py prepare truoc.")
    if args.command == "evaluate-search":
        evaluate_search()
        return
    if args.command == "seed-demo":
        added = seed_demo()
        print(f"Da nap {added} ho so mau vao co so du lieu va anh thu trong examples/.")
        return
    from face_mesh import FaceDetectionError, create_landmarker

    classifier = load_recognizer()
    if args.command == "predict":
        with create_landmarker() as detector:
            print(f"Nhan dien: s{classifier.predict(args.image, detector)}")
        return

    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as db:
        tests = db.execute("SELECT person, pgm FROM samples WHERE split='test'").fetchall()
    if not tests:
        parser.error("SQLite không có ảnh kiểm thử.")
    correct, no_face = 0, 0
    with create_landmarker() as detector:
        for person, raw in tests:
            try:
                correct += classifier.predict(io.BytesIO(raw), detector) == person
            except FaceDetectionError:
                no_face += 1
    print(f"Anh huan luyen hop le: {classifier.training_count}")
    print(f"Anh kiem thu khong co dung mot mat: {no_face}")
    print(f"Dung {correct}/{len(tests)} ({correct / len(tests):.2%})")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, sqlite3.Error) as error:
        raise SystemExit(str(error))
