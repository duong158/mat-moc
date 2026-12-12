from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from auth import AdminAuth, AdminAuthError, MAX_FAILED_ATTEMPTS


class AdminAuthTest(unittest.TestCase):
    def test_setup_verify_no_plaintext_lockout_and_change_password(self):
        with TemporaryDirectory() as folder:
            db_path = Path(folder) / "auth.sqlite3"
            auth = AdminAuth(db_path)
            self.assertFalse(auth.is_configured())

            with self.assertRaises(ValueError):
                auth.setup("ab", "12345678")
            with self.assertRaises(ValueError):
                auth.setup("admin_root", "short")

            auth.setup("Admin_Root", "SuperSecret!2026")
            self.assertTrue(auth.is_configured())

            # Verify neither username nor password appears in plaintext in the SQLite file.
            raw = db_path.read_bytes()
            self.assertNotIn(b"admin_root", raw.lower())
            self.assertNotIn(b"SuperSecret!2026", raw)

            self.assertTrue(auth.verify("admin_root", "SuperSecret!2026"))
            self.assertFalse(auth.verify("admin_root", "WrongPassword"))
            self.assertFalse(auth.verify("other_user", "SuperSecret!2026"))

            # Trigger lockout after MAX_FAILED_ATTEMPTS consecutive failures.
            for _ in range(MAX_FAILED_ATTEMPTS - 3):
                self.assertFalse(auth.verify("admin_root", "bad"))
            with self.assertRaises(AdminAuthError):
                auth.verify("admin_root", "bad")
            self.assertGreater(auth.lockout_remaining(), 0)

            # Password rotation
            auth2 = AdminAuth(db_path)
            with self.assertRaises(AdminAuthError):
                auth2.change_password("WrongCurrent", "NewSecret!2026")
            auth2.change_password("SuperSecret!2026", "NewSecret!2026")
            self.assertFalse(auth2.verify("admin_root", "SuperSecret!2026"))
            self.assertTrue(auth2.verify("admin_root", "NewSecret!2026"))


if __name__ == "__main__":
    unittest.main()
