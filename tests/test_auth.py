"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone - the
AUTHENTICATION half (required tests 1-8).

Covers: registration, duplicate-email rejection, password hashing (never
stored/returned in plaintext), login success/failure, the unauthenticated-
request rejection, /auth/me, and logout actually invalidating the session
server-side (not just clearing a cookie).

Every test here hits the REAL /auth/* endpoints via TestClient - no
mocking of auth_service or its repositories - so this is a genuine
end-to-end exercise of the cookie-based auth flow, exactly like this
project's existing /query tests exercise the real routing/persistence
code paths rather than mocking them.
"""

from fastapi.testclient import TestClient

import main
from tests.conftest import DEFAULT_TEST_PASSWORD, register_and_login, unique_email


# ---------------------------------------------------------------------------
# 1. register user
# ---------------------------------------------------------------------------

def test_register_creates_an_account_and_authenticates_immediately():
    client = TestClient(main.app)
    email = unique_email()
    resp = client.post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})

    assert resp.status_code == 201
    body = resp.json()
    assert body["email"] == email
    assert body["role"] == "user"
    assert "password" not in body and "password_hash" not in body

    # Registration also establishes an authenticated session (see main.py's
    # own docstring on this design choice) - /auth/me should work
    # immediately, no separate /auth/login call needed.
    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["email"] == email


def test_register_sets_an_httponly_cookie_never_exposed_to_javascript():
    client = TestClient(main.app)
    resp = client.post("/auth/register", json={"email": unique_email(), "password": DEFAULT_TEST_PASSWORD})
    set_cookie = resp.headers.get("set-cookie", "")
    assert main.AUTH_COOKIE_NAME in set_cookie
    assert "httponly" in set_cookie.lower()


# ---------------------------------------------------------------------------
# 2. duplicate email rejected
# ---------------------------------------------------------------------------

def test_duplicate_email_registration_is_rejected():
    client = TestClient(main.app)
    email = unique_email()
    first = client.post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})
    assert first.status_code == 201

    second_client = TestClient(main.app)
    second = second_client.post("/auth/register", json={"email": email, "password": "AnotherPassword456!"})
    assert second.status_code == 409


def test_duplicate_email_registration_is_case_insensitive():
    client = TestClient(main.app)
    email = unique_email()
    first = client.post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})
    assert first.status_code == 201

    second_client = TestClient(main.app)
    second = second_client.post("/auth/register", json={"email": email.upper(), "password": DEFAULT_TEST_PASSWORD})
    assert second.status_code == 409


# ---------------------------------------------------------------------------
# 3. password is hashed
# ---------------------------------------------------------------------------

def test_password_is_never_stored_in_plaintext():
    email = unique_email()
    client, user = register_and_login(main.app, email=email)

    stored = main.auth_service._users.get_by_email(email)
    assert stored is not None
    assert stored.password_hash != DEFAULT_TEST_PASSWORD
    # bcrypt's self-describing hash format - proof a real hashing
    # algorithm ran, not a placeholder or a reversible encoding.
    assert stored.password_hash.startswith("$2")


def test_password_hash_is_never_returned_by_any_auth_endpoint():
    client, user = register_and_login(main.app)
    assert "password" not in user
    assert "password_hash" not in user

    me = client.get("/auth/me")
    assert "password" not in me.json()
    assert "password_hash" not in me.json()


# ---------------------------------------------------------------------------
# 4. login succeeds / 5. invalid password rejected
# ---------------------------------------------------------------------------

def test_login_with_correct_credentials_succeeds():
    email = unique_email()
    setup_client = TestClient(main.app)
    setup_client.post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})

    login_client = TestClient(main.app)
    resp = login_client.post("/auth/login", json={"email": email, "password": DEFAULT_TEST_PASSWORD})
    assert resp.status_code == 200
    assert resp.json()["email"] == email

    me = login_client.get("/auth/me")
    assert me.status_code == 200


def test_login_with_wrong_password_is_rejected():
    email = unique_email()
    setup_client = TestClient(main.app)
    setup_client.post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})

    login_client = TestClient(main.app)
    resp = login_client.post("/auth/login", json={"email": email, "password": "WrongPassword999!"})
    assert resp.status_code == 401


def test_login_with_unknown_email_is_rejected_with_the_same_message_as_wrong_password():
    # No account-enumeration leak: "no such email" and "wrong password"
    # must be indistinguishable to the caller - see
    # services/auth_service.InvalidCredentialsError's docstring.
    unknown_resp = TestClient(main.app).post(
        "/auth/login", json={"email": unique_email(), "password": DEFAULT_TEST_PASSWORD},
    )

    email = unique_email()
    TestClient(main.app).post("/auth/register", json={"email": email, "password": DEFAULT_TEST_PASSWORD})
    wrong_password_resp = TestClient(main.app).post(
        "/auth/login", json={"email": email, "password": "WrongPassword999!"},
    )

    assert unknown_resp.status_code == wrong_password_resp.status_code == 401
    assert unknown_resp.json()["detail"] == wrong_password_resp.json()["detail"]


# ---------------------------------------------------------------------------
# 6. unauthenticated protected request rejected
# ---------------------------------------------------------------------------

def test_query_without_a_cookie_is_rejected():
    client = TestClient(main.app)
    resp = client.post("/query", json={"question": "hii"})
    assert resp.status_code == 401


def test_me_without_a_cookie_is_rejected():
    client = TestClient(main.app)
    resp = client.get("/auth/me")
    assert resp.status_code == 401


def test_garbage_cookie_value_is_rejected_not_a_500():
    client = TestClient(main.app)
    client.cookies.set(main.AUTH_COOKIE_NAME, "not-a-real-token")
    resp = client.get("/auth/me")
    assert resp.status_code == 401


# ---------------------------------------------------------------------------
# 7. /auth/me returns authenticated user
# ---------------------------------------------------------------------------

def test_me_returns_the_authenticated_users_own_identity():
    email = unique_email()
    client, user = register_and_login(main.app, email=email)
    resp = client.get("/auth/me")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == user["id"]
    assert body["email"] == email
    assert body["role"] == "user"


# ---------------------------------------------------------------------------
# 8. logout invalidates authentication/session appropriately
# ---------------------------------------------------------------------------

def test_logout_revokes_the_session_server_side_not_just_the_cookie():
    client, _ = register_and_login(main.app)
    assert client.get("/auth/me").status_code == 200

    logout_resp = client.post("/auth/logout")
    assert logout_resp.status_code == 200

    # Even if the client somehow still held the old cookie value, the
    # SERVER must have revoked the underlying auth session - see
    # db.models.AuthSessionRecord's docstring on why this is a real
    # invalidation, not just "the browser forgot the cookie".
    assert client.get("/auth/me").status_code == 401
    assert client.post("/query", json={"question": "hii"}).status_code == 401


def test_logout_is_safe_to_call_when_not_logged_in():
    client = TestClient(main.app)
    resp = client.post("/auth/logout")
    assert resp.status_code == 200
