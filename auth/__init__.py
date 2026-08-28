"""AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone.

This package holds the pure, dependency-free cryptographic primitives
(auth/security.py) that services/auth_service.py builds on. It deliberately
contains NO FastAPI, NO SQLAlchemy, and NO business logic - just password
hashing and opaque-token generation/hashing, so it can be unit tested (and
reasoned about) in complete isolation from the web framework and the
database, exactly like this project's existing utils/ modules.
"""
