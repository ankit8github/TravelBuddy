"""Password hashing and opaque authentication-token handling.

Two SEPARATE secrets are handled here, deliberately never conflated:

  1. A user's PASSWORD - never stored, logged, or transmitted after
     registration/login. hash_password()/verify_password() wrap `bcrypt`
     (a real, purpose-built password-hashing library - never a plain
     hashlib.sha256(password) one-liner, which is fast-to-compute and
     therefore fast-to-brute-force; bcrypt is deliberately slow and
     salts automatically per-call).

  2. An opaque, server-issued AUTHENTICATION SESSION TOKEN (the random
     string put in the HttpOnly cookie - see services/auth_service.py and
     main.py's cookie wiring). This is NOT a password and does not need
     bcrypt's deliberate slowness (the token already has ~256 bits of
     entropy from secrets.token_urlsafe - brute-forcing it is infeasible
     regardless of hash speed). What it DOES need is: never store the
     token itself in the database (a DB read/leak must not hand out a
     usable cookie value, same principle as never storing a plaintext
     password) - hash_auth_token() is a fast, deterministic one-way hash
     used purely as a lookup key, mirroring how API keys/refresh tokens
     are conventionally stored ("hash of a random token", not "encrypted
     password").

Never import FastAPI, SQLAlchemy, or anything web/DB-specific here - this
module is pure Python so it can be unit tested in complete isolation (see
tests/test_auth_security.py).
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

import bcrypt

# bcrypt silently truncates any input past 72 bytes - a real, if obscure,
# limitation of the algorithm itself (not this wrapper). Long passwords are
# rejected outright at the schema layer (schemas/auth.py caps password
# length well under this) so this is a defensive assertion, not the primary
# guard - it exists so a future caller that skips schema validation gets a
# loud, immediate error instead of a silently-truncated (and therefore
# weaker-than-intended) hash.
_BCRYPT_MAX_PASSWORD_BYTES = 72

AUTH_TOKEN_BYTES = 32  # secrets.token_urlsafe(32) -> 256 bits of entropy


def hash_password(password: str) -> str:
    """Hash `password` with bcrypt (automatic per-call salt). Returns the
    bcrypt-encoded hash string (algorithm + cost + salt + hash, all in one
    self-describing string) - this is what gets stored in
    UserRecord.password_hash. The plaintext password is never retained
    anywhere after this call returns.
    """
    encoded = password.encode("utf-8")
    if len(encoded) > _BCRYPT_MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password is too long for bcrypt ({len(encoded)} bytes > {_BCRYPT_MAX_PASSWORD_BYTES}) - "
            "this should have been rejected by schemas.auth.RegisterRequest's max_length first."
        )
    return bcrypt.hashpw(encoded, bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    """True if `password` matches `password_hash` (a value previously
    produced by hash_password()). Never raises on a malformed/corrupt hash
    (e.g. legacy data, or a hash produced by a different scheme entirely) -
    that must be treated as "does not match", never as a 500 error that
    could leak information about which failure mode occurred.
    """
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def generate_auth_token() -> str:
    """A fresh, unguessable opaque token for a new authentication session -
    this exact string is what goes in the HttpOnly cookie (see
    services/auth_service.py.create_auth_session and main.py's
    _set_auth_cookie). Returned in plaintext exactly ONCE, at creation time;
    only its hash (see hash_auth_token) is ever persisted.
    """
    return secrets.token_urlsafe(AUTH_TOKEN_BYTES)


def hash_auth_token(token: str) -> str:
    """A fast, deterministic one-way hash of an auth token, used as the
    database lookup key (AuthSessionRecord.token_hash) - see this module's
    docstring for why this doesn't need bcrypt's deliberate slowness.
    """
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def constant_time_equals(a: str, b: str) -> bool:
    """Timing-safe string comparison - used nowhere critical yet (token
    lookup goes through a hash + database equality, not a direct string
    compare), kept here as the one place a future direct-comparison need
    would reach for instead of `==`.
    """
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))
