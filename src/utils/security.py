"""
src/utils/security.py

Password hashing for local authentication (Section 9 / 35).
Uses PBKDF2-HMAC-SHA256 from the standard library only — no extra dependency
is required for something this security-critical, and it keeps the
requirements list to what's specified in Section 2.

Stored format (single string, safe to put in users.password_hash):
    pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>

Never store or log plaintext passwords anywhere in the application.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import string

_ALGO = "pbkdf2_sha256"
_ITERATIONS = 260_000  # OWASP-recommended minimum ballpark for PBKDF2-SHA256
_SALT_BYTES = 16


def hash_password(plain_password: str) -> str:
    """Hash a plaintext password for storage. Never store the plaintext itself."""
    if not plain_password:
        raise ValueError("Password must not be empty.")

    salt = os.urandom(_SALT_BYTES)
    digest = hashlib.pbkdf2_hmac(
        "sha256", plain_password.encode("utf-8"), salt, _ITERATIONS
    )
    return f"{_ALGO}${_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Check a plaintext password attempt against a stored hash.

    Returns False (never raises) for malformed/legacy hashes so a corrupted
    row can't crash the login screen — it just fails to authenticate.
    """
    try:
        algo, iterations_str, salt_hex, hash_hex = stored_hash.split("$")
        if algo != _ALGO:
            return False
        iterations = int(iterations_str)
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except (ValueError, AttributeError):
        return False

    candidate = hashlib.pbkdf2_hmac(
        "sha256", plain_password.encode("utf-8"), salt, iterations
    )
    return hmac.compare_digest(candidate, expected)


def generate_temp_password(length: int = 10) -> str:
    """A random temporary password (letters + digits, always at least one of each)
    for an administrator to hand to a new user, who must change it at first login."""
    alphabet = string.ascii_letters + string.digits
    while True:
        pwd = "".join(secrets.choice(alphabet) for _ in range(max(length, 8)))
        if any(c.isalpha() for c in pwd) and any(c.isdigit() for c in pwd):
            return pwd
