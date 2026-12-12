"""Encrypted admin authentication backed by SQLite (scrypt + salted hashes, no plaintext)."""

from contextlib import closing
from hashlib import scrypt
import hmac
from pathlib import Path
import secrets
import sqlite3
from time import monotonic


SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
KEY_LEN = 32
MIN_PASSWORD_LEN = 8
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_SECONDS = 30.0


def _derive(secret_text: str, salt: bytes) -> bytes:
    return scrypt(
        secret_text.encode("utf-8"),
        salt=salt,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
        dklen=KEY_LEN,
    )


def _normalize_username(username: str) -> str:
    clean = username.strip().lower()
    if not 3 <= len(clean) <= 64 or any(c.isspace() for c in clean):
        raise ValueError("Tên đăng nhập phải từ 3 đến 64 ký tự và không chứa khoảng trắng.")
    return clean


def _validate_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Mật khẩu phải có ít nhất {MIN_PASSWORD_LEN} ký tự.")
    return password


class AdminAuthError(ValueError):
    pass


class AdminAuth:
    """Stores admin credentials using per-record random salts and scrypt key derivation."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._failed_attempts = 0
        self._locked_until = 0.0
        with closing(self._connect()) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute(
                """CREATE TABLE IF NOT EXISTS admin_accounts (
                    id INTEGER PRIMARY KEY CHECK(id = 1),
                    user_salt BLOB NOT NULL CHECK(length(user_salt) = 16),
                    user_hash BLOB NOT NULL CHECK(length(user_hash) = 32),
                    pass_salt BLOB NOT NULL CHECK(length(pass_salt) = 16),
                    pass_hash BLOB NOT NULL CHECK(length(pass_hash) = 32)
                )"""
            )

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def is_configured(self) -> bool:
        with closing(self._connect()) as db:
            row = db.execute("SELECT 1 FROM admin_accounts WHERE id = 1").fetchone()
        return row is not None

    def lockout_remaining(self) -> int:
        rem = self._locked_until - monotonic()
        return int(rem) + 1 if rem > 0 else 0

    def setup(self, username: str, password: str) -> None:
        if self.is_configured():
            raise AdminAuthError("Tài khoản quản trị đã được thiết lập.")
        norm_user = _normalize_username(username)
        valid_pass = _validate_password(password)
        u_salt = secrets.token_bytes(16)
        p_salt = secrets.token_bytes(16)
        u_hash = _derive(norm_user, u_salt)
        p_hash = _derive(valid_pass, p_salt)
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO admin_accounts(id, user_salt, user_hash, pass_salt, pass_hash)
                   VALUES (1, ?, ?, ?, ?)""",
                (u_salt, u_hash, p_salt, p_hash),
            )

    def verify(self, username: str, password: str) -> bool:
        rem = self.lockout_remaining()
        if rem > 0:
            raise AdminAuthError(f"Nhập sai quá nhiều lần. Vui lòng thử lại sau {rem} giây.")

        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT user_salt, user_hash, pass_salt, pass_hash FROM admin_accounts WHERE id = 1"
            ).fetchone()
        if row is None:
            raise AdminAuthError("Chưa thiết lập tài khoản quản trị.")

        u_salt, u_hash, p_salt, p_hash = row
        norm_user = username.strip().lower()
        # Always compute both derivations to avoid timing leaks on username vs password.
        u_ok = hmac.compare_digest(_derive(norm_user, u_salt), u_hash)
        p_ok = hmac.compare_digest(_derive(password, p_salt), p_hash)
        if u_ok and p_ok:
            self._failed_attempts = 0
            self._locked_until = 0.0
            return True

        self._failed_attempts += 1
        if self._failed_attempts >= MAX_FAILED_ATTEMPTS:
            self._locked_until = monotonic() + LOCKOUT_SECONDS
            self._failed_attempts = 0
            raise AdminAuthError(
                f"Sai thông tin {MAX_FAILED_ATTEMPTS} lần liên tiếp. Tạm khóa {int(LOCKOUT_SECONDS)} giây."
            )
        return False

    def change_password(self, current_password: str, new_password: str) -> None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT pass_salt, pass_hash FROM admin_accounts WHERE id = 1"
            ).fetchone()
        if row is None:
            raise AdminAuthError("Chưa thiết lập tài khoản quản trị.")
        p_salt, p_hash = row
        if not hmac.compare_digest(_derive(current_password, p_salt), p_hash):
            raise AdminAuthError("Mật khẩu hiện tại không đúng.")
        valid_new = _validate_password(new_password)
        new_salt = secrets.token_bytes(16)
        new_hash = _derive(valid_new, new_salt)
        with closing(self._connect()) as db, db:
            db.execute(
                "UPDATE admin_accounts SET pass_salt = ?, pass_hash = ? WHERE id = 1",
                (new_salt, new_hash),
            )
