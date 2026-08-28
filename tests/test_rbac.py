"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone - RBAC
(required tests 31-34).

RBAC answers "what category of actions may this role perform?" - a
SEPARATE question from resource ownership (see repositories/
trip_plan_repository.py and services/trip_plan_service.py, where every
trip operation is still checked by OWNERSHIP regardless of role: an admin
has NO special access to another user's trips anywhere in this codebase -
GET /admin/users is the only admin-only surface, and it returns account
metadata, never trip data).
"""

from fastapi.testclient import TestClient

import main
from tests.conftest import register_and_login, unique_email, user_uuid

def promote_user_to_admin(user: dict) -> None:
    """Test-only equivalent of an operator promoting an account.

    The production SQLAlchemy repository returns detached domain objects,
    so mutating `user.role` does not persist to PostgreSQL. Perform the
    operator-style update directly against the real database instead.
    """
    from db.base import get_session_factory
    from db.models import UserRecord

    session_factory = get_session_factory()

    with session_factory() as session:
        record = session.get(UserRecord, user_uuid(user))
        assert record is not None
        record.role = "admin"
        session.commit()

# ---------------------------------------------------------------------------
# 31. default role is user
# ---------------------------------------------------------------------------

def test_a_newly_registered_account_defaults_to_the_user_role():
    client, user = register_and_login(main.app)
    assert user["role"] == "user"

    me = client.get("/auth/me")
    assert me.json()["role"] == "user"


def test_there_is_no_way_to_self_register_as_admin():
    # RegisterRequest has no `role` field at all - even attempting to smuggle
    # one into the request body is silently ignored by Pydantic (extra
    # fields aren't accepted into the model), never granted.
    client = TestClient(main.app)
    resp = client.post(
        "/auth/register", json={"email": unique_email(), "password": "TestPassword123!", "role": "admin"},
    )
    assert resp.status_code == 201
    assert resp.json()["role"] == "user"


# ---------------------------------------------------------------------------
# 32. admin role is persisted
# ---------------------------------------------------------------------------

def test_admin_role_is_persisted_and_reflected_in_me():
    # No self-service admin promotion path exists (see the test above) -
    # this simulates what a real operator would do out-of-band (a direct
    # database update / an admin seeding script), then verifies the role
    # actually persists and is reflected back through the API.
    client, user = register_and_login(main.app)
    promote_user_to_admin(user)

    me = client.get("/auth/me")
    assert me.json()["role"] == "admin"


# ---------------------------------------------------------------------------
# 33. admin-only dependency works if introduced / 34. ordinary user cannot
# access admin-only operation
# ---------------------------------------------------------------------------

def test_ordinary_user_cannot_access_the_admin_only_endpoint():
    client, _ = register_and_login(main.app)
    resp = client.get("/admin/users")
    assert resp.status_code == 403


def test_unauthenticated_caller_gets_401_not_403_from_the_admin_endpoint():
    # 401 ("who are you") takes priority over 403 ("you're not allowed") -
    # get_current_user() rejects a missing/invalid cookie before
    # require_admin() ever gets to check the role.
    client = TestClient(main.app)
    resp = client.get("/admin/users")
    assert resp.status_code == 401


def test_admin_can_access_the_admin_only_endpoint_and_it_lists_accounts_not_trip_data():
    admin_client, admin_user = register_and_login(main.app)
    promote_user_to_admin(admin_user)

    other_client, other_user = register_and_login(main.app)

    resp = admin_client.get("/admin/users")
    assert resp.status_code == 200
    emails = {u["email"] for u in resp.json()}
    assert admin_user["email"] in emails
    assert other_user["email"] in emails
    # Account metadata only - no trip/session data, no password hashes.
    for u in resp.json():
        assert set(u.keys()) == {"id", "email", "role", "created_at"}


def test_admin_role_does_not_grant_access_to_another_users_trip(monkeypatch):
    # The explicit "RBAC does not solve ownership" requirement: being an
    # admin must NOT be a backdoor around the ownership check anywhere a
    # trip is actually accessed.
    admin_client, admin_user = register_and_login(main.app)
    promote_user_to_admin(admin_user)

    other_client, _ = register_and_login(main.app)
    other_resp = other_client.post("/query", json={"question": "hii"})
    other_session_id = other_resp.json()["session_id"]

    resp = admin_client.post("/query", json={"question": "show my itinerary", "session_id": other_session_id})
    assert resp.status_code == 403
