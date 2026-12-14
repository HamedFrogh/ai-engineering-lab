"""Passwords, random tokens, and encryption for ID photos waiting for review."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

from cryptography.fernet import Fernet, InvalidToken

_N, _R, _P = 2**14, 8, 1


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=_N, r=_R, p=_P, dklen=32)
    return f"scrypt${_N}${_R}${_P}${salt.hex()}${digest.hex()}"


def check_password(password: str, stored: str) -> bool:
    try:
        _, n, r, p, salt, digest = stored.split("$")
    except ValueError:
        return False
    test = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=int(n), r=int(r), p=int(p), dklen=32)
    return hmac.compare_digest(test.hex(), digest)


# A real hash of a random password, so a login for an unknown email takes as long as a real one.
DUMMY_HASH = hash_password(secrets.token_hex(8))


def new_token() -> str:
    return secrets.token_urlsafe(32)


def sha256(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def keyed_hash(secret_key: str, value: str) -> str:
    """For short codes: a plain hash of a 6-digit code is trivial to reverse, a keyed one is not."""
    return hmac.new(secret_key.encode(), value.encode(), hashlib.sha256).hexdigest()


class PhotoBox:
    """Encrypts ID photos at rest with a key derived from the app secret."""

    def __init__(self, secret_key: str):
        key = hashlib.sha256(("quad-id-photos:" + secret_key).encode()).digest()
        self._fernet = Fernet(base64.urlsafe_b64encode(key))

    def seal(self, data: bytes) -> bytes:
        return self._fernet.encrypt(data)

    def open(self, data: bytes) -> bytes | None:
        try:
            return self._fernet.decrypt(data)
        except InvalidToken:
            return None


def sniff_image(data: bytes) -> str | None:
    """Accept only real JPEG, PNG or WebP files, whatever the upload claims to be."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None
