"""Request/response schemas for the /auth/* endpoints (main.py).

Kept separate from schemas/trip.py because these describe the
AUTHENTICATION surface, not trip data - a reader looking for "what does the
API accept/return for login" should not have to wade through TripPlan's
much larger schema module to find it.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class RegisterRequest(BaseModel):
    email: EmailStr
    # A minimal length floor, not a full complexity policy (uppercase/digit/
    # symbol rules) - appropriate for a first-party auth system built for an
    # interview project, not a production consumer product. See README's
    # security-model section for this explicitly documented as a known,
    # deliberate limitation.
    password: str = Field(..., min_length=8, max_length=72)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=72)


class UserPublic(BaseModel):
    """What the API ever returns about a user - deliberately excludes
    password_hash (and anything else secret) at the SCHEMA level, so
    forgetting to redact it in a handler is structurally impossible: a
    handler can only return the fields this model declares.
    """

    id: uuid.UUID
    email: str
    role: str
    created_at: datetime

    model_config = {"from_attributes": True}
