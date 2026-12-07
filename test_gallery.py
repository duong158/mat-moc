from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from app import DB
from gallery import FaceDirectory, PhotoAlreadySaved, ProfileNotFound


class GalleryTest(unittest.TestCase):
    def test_profile_lifecycle_and_search_from_different_photos(self):
        with closing(sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True)) as db:
            photos = dict(db.execute("""SELECT printf('s%d-%d.pgm', person, shot), pgm FROM samples
                WHERE (person = 1 AND shot IN (1, 2, 9)) OR (person = 20 AND shot = 9)"""))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "gallery.sqlite3"
            directory = FaceDirectory(path)
            self.assertEqual(directory.search(None).status, "empty")

            originals = [(name, photos[name]) for name in ("s1-1.pgm", "s1-2.pgm")]
            with self.assertRaises(ValueError):
                directory.enroll([originals[0], ("broken.jpg", b"bad")], name="Ảnh lỗi")
            self.assertEqual(directory.profiles(), [])
            profile = directory.enroll(originals, name="  Minh   Anh  ")
            self.assertEqual((profile.name, profile.sample_count), ("Minh Anh", 2))

            reopened = FaceDirectory(path)
            with self.assertRaises(PhotoAlreadySaved):
                reopened.enroll([originals[0]], name="Hồ sơ trùng")
            self.assertEqual(reopened.profiles(), [profile])
            probe, stranger = [
                vector for _, vector, _ in reopened.encode(
                    [(name, photos[name]) for name in ("s1-9.pgm", "s20-9.pgm")]
                )
            ]
            self.assertEqual(reopened.search(probe).profile, profile)
            self.assertEqual(reopened.search(stranger).status, "unknown")
            updated = reopened.enroll([("s1-9.pgm", photos["s1-9.pgm"])], profile_id=profile.id)
            self.assertEqual(updated.sample_count, 3)
            renamed = reopened.rename(profile.id, "Nguyễn Minh Anh")
            self.assertEqual(reopened.search(probe).profile, renamed)
            reopened.delete(profile.id)
            self.assertEqual(reopened.profiles(), [])
            self.assertEqual(reopened.search(probe).status, "empty")
            with self.assertRaises(ProfileNotFound):
                reopened.rename(profile.id, "Không còn hồ sơ")


if __name__ == "__main__":
    unittest.main()
