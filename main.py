import logging
import os
import random
import re
import threading
import time
import traceback
import uuid
from collections import deque

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from Agent.Agentic_Workflow import GraphBuilder
from Agent.deterministic_planner import (
    build_deterministic_plan,
    extract_trip_request,
    gather_trip_data,
    needs_full_planning,
    planning_result_from_trip_plan,
    render_trip_plan_markdown,
    replan_if_needed,
    resolve_trip_destination,
    synthesize_markdown,
    validate_trip_plan,
)
from repositories import trip_plan_repository
from repositories.trip_plan_repository import StaleTripPlanError
from repositories.user_repository import User
from schemas.auth import LoginRequest, RegisterRequest, UserPublic
from services.auth_service import (
    EmailAlreadyRegisteredError,
    InvalidCredentialsError,
    build_default_auth_service,
)
from services.session_service import ForeignSessionError, build_default_conversation_session_service
from services.conversation_message_service import (
    build_default_conversation_message_service,
)
from services.trip_plan_service import build_default_trip_plan_service
from utils.geocoding import DestinationClarificationNeeded, clarification_message, resolve_destination
from utils.instrumentation import MetricsCallbackHandler, install_rate_limit_instrumentation, track_metrics
from utils.intent_router import DirectCurrencyRequest, match_direct_currency, match_direct_weather
from utils.redaction import redact_secrets
from utils.text import extract_text as _extract_text
from utils.text import sanitize_answer
from utils.trip_modification import (
    DayNotFoundError,
    apply_trip_modification,
    match_itinerary_retrieval,
    match_itinerary_retrieval_destination,
    match_trip_modification,
)
from utils.weather_info import describe_current_weather


class _RedactingLogFilter(logging.Filter):
    """Global safety net: redact API keys/secrets out of every log record
    before it's emitted, on top of the targeted redaction already applied
    at each known leak site (HTTP error messages that embed a request URL
    with an api key in it - see utils/redaction.py's module docstring).
    Never raises - a bug here must never take down real logging.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            if record.args:
                args = record.args if isinstance(record.args, tuple) else (record.args,)
                record.args = tuple(
                    redact_secrets(a) if isinstance(a, (str, BaseException)) else a for a in args
                )
            elif isinstance(record.msg, str):
                record.msg = redact_secrets(record.msg)
        except Exception:
            pass
        return True


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("travelbuddy")
logger.addFilter(_RedactingLogFilter())

load_dotenv()
install_rate_limit_instrumentation()

app = FastAPI(title="TravelBuddy API", version="2.0.0")

# CORS origins are configurable via env (comma-separated) so this isn't
# hardcoded to one hostname - defaults to the local Vite dev server.
#
# allow_credentials=True is REQUIRED for the HttpOnly auth cookie (see the
# AUTHENTICATION section below) to be sent on cross-origin requests from the
# frontend at all - and per the CORS spec, a server that sends
# Access-Control-Allow-Credentials: true can never also send
# Access-Control-Allow-Origin: * (browsers reject that combination
# outright). CORS_ORIGINS must therefore always be one or more explicit
# origins, never "*" - _cors_origins below is never allowed to end up as a
# wildcard.
_cors_origins = [
    o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()
]
if "*" in _cors_origins:
    raise RuntimeError(
        "CORS_ORIGINS must not be '*' - cookie-based authentication requires allow_credentials=True, "
        "which browsers refuse to honor together with a wildcard origin. List explicit origin(s) instead."
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------------
# Request Schema
# -------------------------------

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    session_id: str | None = None  # groups a conversation for memory; frontend echoes back what we return
    force_react: bool = Field(
        default=False,
        description="Debug/benchmark flag only - NOT for normal frontend use. When true, skips the "
        "deterministic pre-fetch pipeline entirely and forces the original ReAct agent path, even for a "
        "fresh multi-day request that would otherwise qualify for it. Exists so the exact same question "
        "can be run both ways for an old-vs-new A/B benchmark (see scripts/benchmark_goa_trip.md).",
    )


# -------------------------------
# Initialize Graph Once (Startup)
# -------------------------------
#
# Provider is env-driven (LLM_PROVIDER: ollama | groq | gemini) rather than
# hardcoded, so switching providers doesn't require a code change. See
# .env.example. Whichever providers ARE configured (have a working API key /
# reachable endpoint) become the automatic fallback chain, in priority order
# groq -> gemini -> ollama, skipping the primary and anything unconfigured -
# see Agent/Agentic_Workflow.py.

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()

try:
    print(f"Initializing Graph at startup (LLM_PROVIDER={LLM_PROVIDER})...")
    graph_builder = GraphBuilder(model_provider=LLM_PROVIDER)
    react_app = graph_builder()
    print("Graph initialized successfully ✅")

except Exception as e:
    print("Graph initialization failed ❌")
    print(str(e))
    react_app = None


# -------------------------------
# Trip persistence (PERSISTENT STRUCTURED TRIP STATE milestone)
# -------------------------------
#
# Real PostgreSQL when DATABASE_URL is configured and reachable (see
# .env.example / the README's setup section); an in-memory fallback
# otherwise. Either way, main.py only ever talks to this one
# TripPlanService instance - see services/trip_plan_service.py for why its
# own construction can never raise or block startup.

trip_plan_service = build_default_trip_plan_service()


# -------------------------------
# AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS
# -------------------------------
#
# Two more services, wired the exact same way as trip_plan_service above
# (real PostgreSQL when reachable, in-memory fallback otherwise, never
# raising at startup either way):
#
#   auth_service                  - "who is this user?" (register/login/
#                                    logout/current-user - services/auth_service.py)
#   conversation_session_service  - "does this session_id belong to them?"
#                                    (services/session_service.py)
#
# Authentication establishes the user's identity. Sessions represent
# conversations. TripPlans belong to both a user and a conversation. Every
# trip operation below is authorized against the authenticated user, so
# knowing a TripPlan id or session_id is never, by itself, sufficient to
# access it - see get_current_user()/query_travel_agent() below for where
# that boundary is actually enforced.

auth_service = build_default_auth_service()
conversation_session_service = build_default_conversation_session_service()
conversation_message_service = (
    build_default_conversation_message_service()
)

AUTH_COOKIE_NAME = "tb_auth"
# Secure=True requires HTTPS - correct and required in any real deployment,
# but would silently break the cookie entirely on plain-HTTP local
# development (`npm run dev` + `uvicorn main:app` over http://localhost).
# Configurable via env rather than hardcoded either way; the README's local
# setup section documents setting COOKIE_SECURE=true for any non-localhost
# deployment.
COOKIE_SECURE = os.getenv("COOKIE_SECURE", "false").strip().lower() in ("1", "true", "yes")
# SameSite=Lax (the default here) is sent on same-site navigations AND on
# same-site fetch/XHR requests (which is what the frontend actually makes) -
# "same-site" is judged by registrable domain, not port, so
# localhost:3000 -> localhost:8000 IS same-site and Lax cookies flow
# normally for local dev. SameSite=None (needed for a frontend and backend
# on genuinely different domains) additionally REQUIRES Secure=True - the
# browser drops None cookies over plain HTTP outright.
COOKIE_SAMESITE = os.getenv("COOKIE_SAMESITE", "lax").strip().lower()
AUTH_SESSION_TTL_HOURS = int(os.getenv("AUTH_SESSION_TTL_HOURS", "168"))  # 7 days


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,  # never readable by frontend JavaScript - see README security-model section
        secure=COOKIE_SECURE,
        samesite=COOKIE_SAMESITE,
        max_age=AUTH_SESSION_TTL_HOURS * 3600,
        path="/",
    )


def get_current_user(tb_auth: str | None = Cookie(default=None)) -> User:
    """The FastAPI dependency that establishes "who is making this
    request" on the SERVER, from the HttpOnly cookie alone - never from any
    field the client puts in a request body (see QueryRequest, which
    deliberately has no user_id field at all - there is nothing for a
    client to submit even if it tried). Raises 401 if there's no valid,
    non-expired, non-revoked authentication session behind the cookie.

    This is the ONLY function in the codebase that decides user identity.
    The LLM/agent layer never sees this cookie and is never consulted about
    who the user is - see the README's architectural-constraint section.
    """
    user = auth_service.get_user_for_token(tb_auth)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    """RBAC dependency: answers "may this role perform admin-only
    actions?" - a SEPARATE question from resource ownership (see
    GET /admin/users below, and the README's "RBAC vs ownership" section).
    Raises 403 for an authenticated non-admin user (401 is reserved for "not
    authenticated at all", which get_current_user above already handles).
    """
    if current_user.role != "admin":
        raise HTTPException(status_code=403, detail="Admin privileges required")
    return current_user


# -------------------------------
# Auth endpoints
# -------------------------------

@app.post("/auth/register", response_model=UserPublic, status_code=201)
def register(payload: RegisterRequest, response: Response):
    """Create a new account (always role="user" - see AuthService.register)
    and immediately establish an authenticated session for it - see
    services/auth_service.py's module docstring for why this minimal
    first-party auth system auto-authenticates on registration rather than
    requiring a separate login call right after.
    """
    try:
        user = auth_service.register(payload.email, payload.password)
    except EmailAlreadyRegisteredError:
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    token = auth_service.create_auth_session(user.id)
    _set_auth_cookie(response, token)
    return UserPublic(id=user.id, email=user.email, role=user.role, created_at=user.created_at)


@app.post("/auth/login", response_model=UserPublic)
def login(payload: LoginRequest, response: Response):
    try:
        user = auth_service.authenticate(payload.email, payload.password)
    except InvalidCredentialsError:
        # Deliberately the SAME message/status for "no such account" and
        # "wrong password" - see InvalidCredentialsError's own docstring.
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = auth_service.create_auth_session(user.id)
    _set_auth_cookie(response, token)
    return UserPublic(id=user.id, email=user.email, role=user.role, created_at=user.created_at)


@app.post("/auth/logout")
def logout(response: Response, tb_auth: str | None = Cookie(default=None)):
    """Revokes the auth session server-side (see AuthService.logout - a
    REAL invalidation, not just clearing the cookie) and clears the cookie.
    Safe to call even when already logged out - never errors."""
    auth_service.logout(tb_auth)
    response.delete_cookie(AUTH_COOKIE_NAME, path="/")
    return {"status": "logged_out"}


@app.get("/auth/me", response_model=UserPublic)
def me(current_user: User = Depends(get_current_user)):
    """The frontend calls this on load to recover "am I logged in, and as
    whom" after a page refresh - the HttpOnly cookie itself already
    survived the refresh; this is just how JavaScript (which can't read the
    cookie directly) finds out what it says."""
    return UserPublic(id=current_user.id, email=current_user.email, role=current_user.role, created_at=current_user.created_at)
@app.get("/sessions")
def list_my_sessions(
    current_user: User = Depends(get_current_user),
):
    """Return the authenticated user's conversations with trip metadata."""

    sessions = conversation_session_service.list_for_user(current_user.id)

    result = []

    for conversation in sessions:
        plan = trip_plan_service.load_active_trip(
            current_user.id,
            conversation.id,
        )

        result.append(
            {
                "id": str(conversation.id),
                "destination": (
                    plan.request.destination
                    if plan is not None
                    else None
                ),
                "duration_days": (
                    plan.request.duration_days
                    if plan is not None
                    else None
                ),
                "version": (
                    plan.version
                    if plan is not None
                    else None
                ),
                "is_active": plan is not None,
                "created_at": conversation.created_at.isoformat(),
                "last_active_at": conversation.last_active_at.isoformat(),
            }
        )

    return result
@app.get("/sessions/{session_id}/messages")
def list_my_session_messages(
    session_id: str,
    current_user: User = Depends(get_current_user),
):
    """Return visible conversation history for an owned session."""

    try:
        real_session_id = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid session id",
        )

    try:
        resolved_session_id = (
            conversation_session_service.resolve(
                current_user.id,
                str(real_session_id),
            )
        )
    except ForeignSessionError:
        raise HTTPException(
            status_code=403,
            detail=(
                "This session does not belong to "
                "the authenticated user."
            ),
        )

    messages = (
        conversation_message_service.list_for_session(
            resolved_session_id
        )
    )

    return [
        {
            "id": str(message.id),
            "role": message.role,
            "content": message.content,
            "created_at": message.created_at.isoformat(),
        }
        for message in messages
    ]

# -------------------------------
# Minimal RBAC example (section 11 - "role exists and is enforced where an
# admin-only endpoint is introduced"). Deliberately small: this does NOT
# attempt to build out real admin functionality (user management, trip
# moderation, etc.) - it exists purely to prove the role field is real and
# enforced, not just a column nobody reads. See the README's "RBAC vs
# ownership" section: this endpoint answers "may an admin list accounts",
# a role-based question - it is NOT how any trip is ever accessed (trip
# access is always ownership-checked, never role-checked - an admin has NO
# special access to another user's trips anywhere in this codebase).
# -------------------------------

@app.get("/admin/users", response_model=list[UserPublic])
def list_users(admin: User = Depends(require_admin)):
    users = auth_service._users.list_all()  # noqa: SLF001 - deliberately minimal, no separate admin service layer for one read-only endpoint
    return [UserPublic(id=u.id, email=u.email, role=u.role, created_at=u.created_at) for u in users]


# -------------------------------
# Fast-path for small talk (no LLM call at all)
# -------------------------------
#
# A plain "hii" or "thanks" doesn't need an LLM round-trip (real latency,
# real free-tier quota) just to get a friendly reply. These patterns match
# the WHOLE trimmed message (not a substring), so a real request like
# "hi, plan a trip to Paris" still falls through to the agent untouched -
# this only ever intercepts messages that are nothing but small talk.

_GREETING_RE = re.compile(
    r"^(hi+|hello+|hey+|yo+|sup|namaste|good\s*(morning|afternoon|evening))[\s!?.,]*$",
    re.IGNORECASE,
)
_THANKS_RE = re.compile(r"^(thanks?( you)?|thx|ty|cheers|awesome|great|nice)[\s!?.,]*$", re.IGNORECASE)
_BYE_RE = re.compile(r"^(bye|goodbye|see\s*ya|see\s*you|later|cya)[\s!?.,]*$", re.IGNORECASE)
_CAPABILITY_RE = re.compile(
    r"^(what can you do|who are you|what are you|help|what is this)[\s!?.,]*$",
    re.IGNORECASE,
)

_GREETING_REPLIES = [
    "Hey! I'm TravelBuddy, your AI trip planner. Where would you like to go, for how many days, "
    "and what's your budget style (budget / mid-range / luxury)?",
    "Hi there! Give me a destination, trip length, and budget, and I'll put together a full plan "
    "with an itinerary, hotels, food, and costs.",
]
_THANKS_REPLIES = [
    "You're welcome! Let me know if you'd like to tweak anything or plan another trip.",
]
_BYE_REPLIES = [
    "Safe travels! Come back anytime you want to plan or adjust a trip.",
]
_CAPABILITY_REPLY = (
    "I'm TravelBuddy - I plan trips end-to-end: day-by-day itineraries, hotel and restaurant picks, "
    "attractions, transportation, weather, currency conversion, and a full cost breakdown. Just tell me "
    "a destination, trip length, and budget to get started."
)


def _fast_path_reply(question: str) -> str | None:
    """Return a canned reply for pure small talk, or None if the LLM/agent is actually needed."""
    q = question.strip()
    if not q:
        return None
    if _GREETING_RE.match(q):
        return random.choice(_GREETING_REPLIES)
    if _THANKS_RE.match(q):
        return random.choice(_THANKS_REPLIES)
    if _BYE_RE.match(q):
        return random.choice(_BYE_REPLIES)
    if _CAPABILITY_RE.match(q):
        return _CAPABILITY_REPLY
    return None


# -------------------------------
# Lightweight in-process rate limiting
# -------------------------------
#
# A simple fixed-window-per-IP limiter - no Redis/new dependency needed for
# a local single-process demo. Phase 9 (Redis) will make this shared across
# multiple worker processes if that's ever needed; for `uvicorn main:app`
# (one process) this is genuinely sufficient and avoids adding
# infrastructure this project doesn't need yet.

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
_rate_limit_lock = threading.Lock()
_rate_limit_hits: dict[str, deque] = {}


def _is_rate_limited(client_id: str) -> tuple[bool, float]:
    now = time.monotonic()
    window = 60.0
    with _rate_limit_lock:
        hits = _rate_limit_hits.setdefault(client_id, deque())
        while hits and now - hits[0] > window:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MINUTE:
            retry_after = window - (now - hits[0])
            return True, max(retry_after, 1.0)
        hits.append(now)
        return False, 0.0


# -------------------------------
# Structured error helper
# -------------------------------

def _error_response(status_code: int, code: str, message: str, request_id: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": message, "request_id": request_id}},
    )


# -------------------------------
# Health / readiness
# -------------------------------

@app.get("/health")
def health():
    """Liveness - the process is up and serving requests."""
    return {"status": "ok"}


@app.get("/ready")
def ready():
    """Readiness - the agent graph actually initialized and can serve real queries."""
    if react_app is None:
        return JSONResponse(status_code=503, content={"status": "not_ready", "reason": "graph not initialized"})
    return {"status": "ready", "llm_provider": LLM_PROVIDER}


# -------------------------------
# Deterministic pre-fetch pipeline routing
# -------------------------------
#
# For a FRESH, self-contained multi-day trip request ("Plan a trip to Goa
# for 5 days"), the ReAct agent below used to take 5-7 sequential
# tool-calling round trips to gather the same weather/places/currency data
# it could fetch once, upfront, without asking an LLM's permission each
# time. On Groq's free tier that round-trip count is what was exhausting
# the 8000 TPM budget mid-request (live-confirmed - see
# Agent/deterministic_planner.py's module docstring for the full incident).
# This tries that deterministic path FIRST for a fresh planning request; a
# follow-up ("make day 3 cheaper") or a simple single-fact question
# ("weather in Goa") - or any hard failure in the new pipeline - falls
# straight through to the unchanged ReAct agent, which still has full
# conversation memory via the checkpointer below.

def _try_deterministic_pipeline(question: str, user_id, session_id: str, request_id: str, metrics) -> str | None:
    """Returns the final Markdown answer if this message qualified for and
    completed the deterministic pipeline, or None if it should instead go
    through the existing ReAct agent - either because this isn't a fresh
    multi-day trip request, or because something in the pipeline failed.
    Never raises: any exception here is logged and treated as "use the
    ReAct agent instead", so this pipeline can only ever add a path, never
    take one away.
    """
    if graph_builder is None:
        return None
    try:
        extraction = extract_trip_request(graph_builder.extraction_llm, question)
        if not needs_full_planning(extraction):
            return None

        trip_request = extraction.to_trip_request(raw_question=question)

        # P0 fix: resolve the raw destination text to ONE canonical place
        # before any downstream call touches it - see
        # Agent/deterministic_planner.resolve_trip_destination() and
        # utils/geocoding.py for why (a typo or an ambiguous name could
        # otherwise reach weather/places calls inconsistently). This can
        # short-circuit with a clarification question, which IS the final
        # answer for this turn - not a fallback signal.
        trip_request, resolved, clarification = resolve_trip_destination(
            graph_builder.place_search_tools.geocoder, trip_request,
        )
        if clarification is not None:
            logger.info("request_id=%s destination needs clarification: %r", request_id, trip_request.destination)
            return clarification

        logger.info(
            "request_id=%s routing to deterministic pipeline: destination=%r (resolved=%s) duration_days=%s",
            request_id, trip_request.destination, bool(resolved), trip_request.duration_days,
        )

        gathered = gather_trip_data(
            graph_builder.weather_tools.weather_service,
            graph_builder.place_search_tools.geoapify_search,
            graph_builder.place_search_tools.tavily_search,
            graph_builder.currency_converter_tools.currency_service,
            trip_request,
            resolved_destination=resolved,
        )

        planning_result = build_deterministic_plan(
            trip_request, gathered, resolved_destination=resolved, session_id=session_id,
        )
        issues = validate_trip_plan(trip_request, planning_result)
        planning_result, issues = replan_if_needed(trip_request, gathered, planning_result, issues)
        if metrics is not None:
            metrics.validation_issues = issues

        answer = synthesize_markdown(graph_builder.synthesis_llm, trip_request, planning_result, issues)

        # Requirement 7 of the PERSISTENT STRUCTURED TRIP STATE milestone:
        # save the TripPlan, but the RESPONSE FORMAT stays exactly what it
        # has always been - a save failure (e.g. Postgres unreachable) is
        # logged and swallowed, never allowed to turn an otherwise-
        # successful trip request into an error.
        try:
            trip_plan_service.create_trip(user_id, session_id, planning_result.plan)
        except Exception as e:
            logger.warning(
                "request_id=%s failed to persist the new TripPlan (answer is still returned normally): %s",
                request_id, redact_secrets(str(e)),
            )

        return answer
    except Exception as e:
        logger.error(
            "request_id=%s deterministic pipeline failed, falling back to ReAct agent: %s",
            request_id, redact_secrets(str(e)),
        )
        logger.error(redact_secrets(traceback.format_exc()))
        return None


# -------------------------------
# Lightweight deterministic intent routing (P1 fix)
# -------------------------------
#
# Before this fix, EVERY non-greeting message paid for at least the
# structured-extraction LLM call, and anything that didn't qualify as a
# fresh multi-day trip fell all the way through to the full ReAct agent -
# a second LLM call plus tool round trips - even for a single-fact
# question with an obvious answer ("what's the weather in Goa?", "convert
# 500 USD to INR"). utils/intent_router.py matches ONLY those narrow,
# unambiguous cases; a match here means the answer is produced with ZERO
# LLM calls, going straight to the same tool/service objects the ReAct
# agent would otherwise have called through an LLM's tool-calling turn.

def _handle_direct_weather(place_text: str, request_id: str, metrics) -> str:
    """Answer a bare "what's the weather in X" question directly. Reuses
    the same geocoding used by the trip pipeline (utils/geocoding.py) for
    the same Gao/Goa-style consistency, then formats the reading through
    utils.weather_info.describe_current_weather() - which already
    guarantees a unit-validated, physically plausible temperature. Never
    routes an unvalidated raw value, or a "please fix the units" prompt,
    through an LLM - there is no LLM in this path at all.
    """
    place = place_text
    geocoder = graph_builder.place_search_tools.geocoder
    if geocoder is not None:
        try:
            resolved = resolve_destination(geocoder, place_text)
        except Exception as e:
            logger.warning(
                "request_id=%s direct-weather geocoding crashed, using raw text: %s",
                request_id, redact_secrets(str(e)),
            )
            resolved = None
        if isinstance(resolved, DestinationClarificationNeeded):
            if resolved.reason != "lookup_failed":
                return clarification_message(resolved)
            # lookup_failed fails open - same behavior as
            # Agent.deterministic_planner.resolve_trip_destination().
        elif resolved is not None:
            place = resolved.name
    if metrics is not None:
        metrics.tool_calls += 1
    return describe_current_weather(graph_builder.weather_tools.weather_service, place)


def _handle_direct_currency(req: DirectCurrencyRequest, request_id: str, metrics) -> str:
    """Answer a bare "convert X CUR1 to CUR2" question directly against the
    currency tool's own service object - no LLM involved."""
    if metrics is not None:
        metrics.tool_calls += 1
    try:
        rate = graph_builder.currency_converter_tools.currency_service.convert(
            req.amount, req.from_currency, req.to_currency,
        )
    except Exception as e:
        logger.warning(
            "request_id=%s direct currency conversion failed: %s", request_id, redact_secrets(str(e)),
        )
        return (
            f"I couldn't convert {req.amount:g} {req.from_currency} to {req.to_currency} right now "
            "(the currency service is unavailable) - please try again shortly."
        )
    return f"{req.amount:g} {req.from_currency} ≈ {rate:.2f} {req.to_currency}"


# -------------------------------
# Conversational trip modification (PERSISTENT STRUCTURED TRIP STATE milestone)
# -------------------------------
#
# A message like "make day 3 cheaper" used to fall straight through to the
# ReAct agent, which had no persistent trip state to act on at all - it
# could only say so (see the live verification that motivated this
# milestone). Now that a fresh trip's TripPlan is actually saved (see
# _try_deterministic_pipeline above), this recognizes the small set of
# supported edits (utils/trip_modification.match_trip_modification) BEFORE
# falling to ReAct, loads the session's active TripPlan, applies the edit
# as a plain-code mutation of that structured plan (never a from-scratch
# regeneration), and renders the result through the SAME final-LLM-
# renders-only synthesis step a fresh plan uses. If this message doesn't
# match one of the supported edits at all, match_trip_modification returns
# None and behavior is unchanged - this only ever intercepts a request
# that would otherwise reach ReAct with no useful memory of the plan
# anyway.

def _try_trip_modification(user_id, session_id: str, question: str, intent, request_id: str, metrics) -> str:
    """Always returns a final, user-facing answer once `intent` is
    non-None from match_trip_modification() - including "there's no active
    trip" and "that day doesn't exist" cases. Never falls through to
    ReAct: the ReAct agent has no more access to persistent trip state
    than this function does, so letting it guess would risk exactly the
    "invented itinerary state" this milestone explicitly rules out.

    Ownership note: `session_id` reaching this function has ALREADY been
    verified (by services/session_service.ConversationSessionService, in
    query_travel_agent() below) to belong to `user_id` - a modification
    request can therefore never reach another user's trip via session_id
    alone. `user_id` is passed into load_active_trip()/save_new_version()
    anyway, as defense-in-depth at the persistence layer itself (see
    repositories/trip_plan_repository.py's docstring) - never trusting a
    single check, however solid, to be the only thing standing between a
    request and someone else's data.
    """
    metrics.path = "modification"
    active_plan = trip_plan_service.load_active_trip(user_id, session_id)
    if active_plan is None:
        logger.info("request_id=%s modification request but no active TripPlan for session=%s", request_id, session_id)
        return (
            "There's no active trip for this conversation to modify yet - plan a trip first "
            "(e.g. \"Plan a trip to Goa for 5 days\"), then ask me to adjust it."
        )

    new_activity_candidates: list[dict] = []
    if intent.kind in {"add_activities_to_day", "day_focus"}:
        try:
            if metrics is not None:
                metrics.tool_calls += 1

            if intent.kind == "day_focus":
                from utils.trip_modification import _normalize_focus

                normalized_focus = _normalize_focus(intent.focus)

                new_activity_candidates = (
                    graph_builder.place_search_tools.geoapify_search.search_activities_by_focus(
                        active_plan.request.destination,
                        normalized_focus,
                        active_plan.destination_latitude,
                        active_plan.destination_longitude,
                    )
                    if normalized_focus
                    else []
                ) or []
            else:
                new_activity_candidates = (
                    graph_builder.place_search_tools.geoapify_search.search_activities(
                        active_plan.request.destination,
                        active_plan.destination_latitude,
                        active_plan.destination_longitude,
                    )
                    or []
                )
        except Exception as e:
            logger.warning(
                "request_id=%s fetching new activities for modification failed, proceeding with none: %s",
                request_id,
                redact_secrets(str(e)),
            )

    try:
        updated_plan, change_summary = apply_trip_modification(
            active_plan, intent, new_activity_candidates=new_activity_candidates,
        )
    except DayNotFoundError as e:
        return f"{e} - this trip only has {e.plan_day_count} day(s)."

    planning_result = planning_result_from_trip_plan(updated_plan)
    issues = validate_trip_plan(updated_plan.request, planning_result)
    if metrics is not None:
        metrics.validation_issues = issues

    try:
        trip_plan_service.save_new_version(updated_plan, expected_version=active_plan.version, user_id=user_id)
    except StaleTripPlanError:
        logger.warning("request_id=%s stale TripPlan version for session=%s, not overwriting", request_id, session_id)
        return "This trip was just updated elsewhere - please try your request again on the latest version."

    # apply_trip_modification() already built the COMPLETE, concise,
    # exact-before/after-numbers response - no second (synthesis) LLM call
    # and no full itinerary re-render here. This intentionally changes prior
    # behavior (which appended a full synthesize_markdown() re-render of the
    # whole itinerary after every modification): a modification response
    # should primarily be a change summary, not a re-print of the entire
    # trip. See utils/trip_modification.py:apply_trip_modification.
    if issues:
        change_summary += "\n\n**Note:** " + "; ".join(issues)
    return change_summary


# -------------------------------
# Read-only itinerary retrieval ("show my itinerary")
# -------------------------------
#
# Real-machine finding: a request that clearly just wants to SEE the
# already-persisted trip ("give me the updated itinerary") used to fall
# through to the full ReAct agent, which has no access to the persisted
# TripPlan at all (same root problem trip modification had before the
# PERSISTENT STRUCTURED TRIP STATE milestone). This is deliberately the
# simplest possible handler: load the plan, render it with the SAME
# LLM-free renderer synthesize_markdown() itself falls back to
# (render_trip_plan_markdown - see Agent/deterministic_planner.py), and
# return it. No structured extraction, no synthesis call, no external
# weather/places/currency API call - the plan is already fully formed and
# persisted, there is nothing left to fetch or ask an LLM to compose.
#
# AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone (section 7,
# MULTIPLE TRIPS): a user can have more than one trip at once (one per
# conversation session). `destination_filter`, when given (from
# utils.trip_modification.match_itinerary_retrieval_destination -
# "show my Goa itinerary"), asks to disambiguate AMONG all of this user's
# trips rather than just the current conversation's. Resolution order,
# entirely deterministic, no LLM involved anywhere in this function:
#
#   1. No destination named -> exactly the pre-milestone behavior: the
#      CURRENT session's active trip, or "no active trip" if none.
#   2. Destination named, AND the current session's active trip already
#      matches it -> use that (current session takes precedence when it's
#      unambiguous - the user is almost certainly asking about the trip
#      they're already discussing).
#   3. Destination named, current session doesn't match (or has no active
#      trip) -> search ALL of this user's active trips for that
#      destination:
#        - none found -> a clear "couldn't find that trip" message.
#        - exactly one -> use it.
#        - more than one -> a concise numbered clarification listing each
#          candidate (destination, duration, creation date) and ask which
#          one - NEVER silently pick one, per this milestone's explicit
#          requirement.

def _try_itinerary_retrieval(user_id, session_id: str, destination_filter: str | None, request_id: str, metrics) -> str:
    """Always returns a final, user-facing answer - the rendered
    itinerary, a disambiguation prompt, or a clear "no trip found" message.
    Never falls through to ReAct, for the same reason
    _try_trip_modification() doesn't: the ReAct agent has no more access to
    persisted trip state than this function does, so letting it guess
    would risk inventing itinerary content this milestone explicitly rules
    out. Zero LLM calls, zero tool calls, zero external API calls in every
    branch - only deterministic code plus TripPlanService.
    """
    metrics.path = "itinerary_retrieval"
    current_session_plan = trip_plan_service.load_active_trip(user_id, session_id)

    active_plan = None
    if destination_filter:
        needle = destination_filter.lower()
        if current_session_plan is not None and needle in current_session_plan.request.destination.lower():
            logger.info(
                "request_id=%s itinerary retrieval: destination=%r matches the CURRENT session's trip - using it "
                "without searching other sessions", request_id, destination_filter,
            )
            active_plan = current_session_plan
        else:
            candidates = trip_plan_service.find_trips_by_destination(user_id, destination_filter)
            if not candidates:
                return (
                    f"I couldn't find a {destination_filter.title()} trip for you yet. "
                    "Plan one first, then I can show or modify it."
                )
            if len(candidates) > 1:
                lines = [f"I found {len(candidates)} {destination_filter.title()} itineraries:"]
                for i, candidate in enumerate(candidates, start=1):
                    duration = candidate.request.duration_days or len(candidate.days) or "an unknown number of"
                    lines.append(
                        f"{i}. {candidate.request.destination} — {duration} days — created "
                        f"{candidate.created_at.strftime('%b %d')}"
                    )
                lines.append("Which one would you like? Tell me the number or a date to narrow it down.")
                return "\n".join(lines)
            active_plan = candidates[0]
    else:
        active_plan = current_session_plan

    if active_plan is None:
        logger.info(
            "request_id=%s itinerary retrieval requested but no active TripPlan for user=%s session=%s",
            request_id, user_id, session_id,
        )
        return "No active trip found for this conversation. Plan a trip first, then I can show or modify it."

    planning_result = planning_result_from_trip_plan(active_plan)
    issues = validate_trip_plan(active_plan.request, planning_result)
    if metrics is not None:
        metrics.validation_issues = issues
    return render_trip_plan_markdown(active_plan.request, planning_result, issues)


# -------------------------------
# API Endpoint
# -------------------------------

# Note: this is a plain `def` route, not `async def`. Everything inside
# (react_app.invoke(), the tool calls it triggers) is synchronous, blocking
# I/O. FastAPI runs sync `def` routes in a worker thread pool automatically;
# an `async def` route with no `await` inside instead runs directly on the
# event loop and blocks every other concurrent request until it returns.
# This one-line change is what fixes that (see the Engineering Audit,
# Finding D1) without needing to rewrite the LangGraph/tool call chain to be
# async end-to-end.
@app.post("/query")
def query_travel_agent(query: QueryRequest, request: Request, current_user: User = Depends(get_current_user)):
    """AUTHENTICATION, USER OWNERSHIP & SECURE TRIP ACCESS milestone: this
    route is now authenticated (`current_user` - a 401 is raised by
    get_current_user() before this function body ever runs, for a missing/
    invalid/expired/revoked auth cookie). `query.session_id`, if given, is
    resolved and ownership-checked against `current_user` by
    conversation_session_service BELOW - a client-supplied session_id is
    NEVER trusted outright, and QueryRequest has no user_id field at all
    (there is nothing for a client to submit even if it tried; the
    authenticated identity always comes from the cookie, never the body).
    """
    request_id = str(uuid.uuid4())
    client_id = request.client.host if request.client else "unknown"

    limited, retry_after = _is_rate_limited(client_id)
    if limited:
        logger.warning("Rate limit hit for client=%s request_id=%s", client_id, request_id)
        resp = _error_response(429, "rate_limited", "Too many requests - please slow down.", request_id)
        resp.headers["Retry-After"] = str(int(retry_after))
        return resp

    with track_metrics(request_id) as metrics:
        try:
            if react_app is None:
                result = _error_response(503, "not_ready", "The agent failed to initialize - check server logs.", request_id)
                session_resolution_failed = False
            else:
                session_resolution_failed = False
                try:
                    # session_id resolution/ownership check - see
                    # services/session_service.ConversationSessionService's
                    # own docstring for the full resolution rules (new
                    # session, reused session, foreign session, non-UUID
                    # label). This ALWAYS returns the real internal session
                    # id; a client that sent its own (non-UUID) label gets
                    # that exact label echoed back in the response below
                    # instead, purely for request/response symmetry - the
                    # internal id is what every downstream lookup actually
                    # uses.
                    session_id = conversation_session_service.resolve(current_user.id, query.session_id)
                except ForeignSessionError:
                    logger.warning(
                        "request_id=%s user=%s attempted to use a session_id that belongs to a different user",
                        request_id, current_user.id,
                    )
                    result = _error_response(
                        403, "forbidden_session",
                        "This session does not belong to the authenticated user.", request_id,
                    )
                    session_resolution_failed = True

            if react_app is not None and not session_resolution_failed:
                response_session_id = query.session_id or session_id

                logger.info(
                    "request_id=%s user=%s session=%s question=%r",
                    request_id, current_user.id, session_id, query.question,
                )

                fast_reply = _fast_path_reply(query.question)
                direct_weather_place = None if (fast_reply or query.force_react) else match_direct_weather(query.question)
                direct_currency_req = (
                    None if (fast_reply or query.force_react or direct_weather_place)
                    else match_direct_currency(query.question)
                )

                if fast_reply is not None:
                    metrics.path = "fast_path"
                    logger.info("request_id=%s fast-path reply, no LLM call made", request_id)
                    result = {"answer": fast_reply, "session_id": response_session_id}
                elif direct_weather_place is not None:
                    metrics.path = "direct_weather"
                    logger.info("request_id=%s direct-weather match: place=%r, no LLM call made", request_id, direct_weather_place)
                    answer = _handle_direct_weather(direct_weather_place, request_id, metrics)
                    result = {"answer": sanitize_answer(answer), "session_id": response_session_id}
                elif direct_currency_req is not None:
                    metrics.path = "direct_currency"
                    logger.info(
                        "request_id=%s direct-currency match: %s %s -> %s, no LLM call made",
                        request_id, direct_currency_req.amount, direct_currency_req.from_currency,
                        direct_currency_req.to_currency,
                    )
                    answer = _handle_direct_currency(direct_currency_req, request_id, metrics)
                    result = {"answer": sanitize_answer(answer), "session_id": response_session_id}
                else:
                    # Routing-order fix (real-machine finding): a
                    # recognized modification or itinerary-retrieval
                    # request must be detected BEFORE structured
                    # extraction runs at all, not just before the
                    # deterministic pipeline COMPLETES. The old ordering
                    # called _try_deterministic_pipeline() first for every
                    # message, which unconditionally makes one structured-
                    # extraction LLM call up front (see
                    # Agent/deterministic_planner.extract_trip_request) -
                    # even for a message like "Make Day 1 cheaper" that was
                    # always going to fail needs_full_planning() and fall
                    # through to modification handling anyway. On a real
                    # run that wasted call cost ~16s (Groq 400 -> Ollama
                    # connection refused -> Gemini succeeds) before the
                    # modification even started. Both matchers below are
                    # plain-code/regex - detecting them costs nothing, so
                    # checking them first can only ever SKIP LLM work, never
                    # add any. A genuinely fresh trip request never also
                    # looks like one of these narrow patterns, so this
                    # ordering never misroutes a real "plan a trip" message.
                    modification_intent = None if query.force_react else match_trip_modification(query.question)
                    destination_filter = None
                    itinerary_retrieval_requested = False
                    if not query.force_react and modification_intent is None:
                        # Destination-scoped retrieval ("show my Goa
                        # itinerary") is checked first - a match there
                        # narrows WHICH trip; falling through to the plain
                        # matcher means "the current conversation's trip,
                        # whichever that is" (see utils/trip_modification.py).
                        destination_filter = match_itinerary_retrieval_destination(query.question)
                        itinerary_retrieval_requested = (
                            destination_filter is not None or match_itinerary_retrieval(query.question)
                        )

                    if modification_intent is not None:
                        logger.info(
                            "request_id=%s recognized modification request (kind=%s), skipping structured "
                            "extraction entirely - 0 LLM calls expected", request_id, modification_intent.kind,
                        )
                        answer = _try_trip_modification(
                            current_user.id, session_id, query.question, modification_intent, request_id, metrics,
                        )
                        result = {"answer": sanitize_answer(answer), "session_id": response_session_id}
                    elif itinerary_retrieval_requested:
                        logger.info(
                            "request_id=%s recognized itinerary-retrieval request (destination_filter=%r), "
                            "skipping structured extraction entirely - 0 LLM calls expected",
                            request_id, destination_filter,
                        )
                        answer = _try_itinerary_retrieval(current_user.id, session_id, destination_filter, request_id, metrics)
                        result = {"answer": sanitize_answer(answer), "session_id": response_session_id}
                    else:
                        deterministic_answer = (
                            None if query.force_react
                            else _try_deterministic_pipeline(query.question, current_user.id, session_id, request_id, metrics)
                        )
                        if deterministic_answer is not None:
                            metrics.path = "deterministic"
                            # provider_used is recorded automatically by
                            # utils.llm_fallback.FallbackLLM as each LLM call
                            # in the pipeline actually completes - see
                            # Agent/Agentic_Workflow.py's
                            # _build_fallback_chain(). Never hardcoded to the
                            # CONFIGURED provider here anymore: a request
                            # answered via a fallback used to be misreported
                            # as having used the primary.
                            result = {"answer": sanitize_answer(deterministic_answer), "session_id": response_session_id}
                        else:
                            metrics.path = "react"

                            messages = {"messages": [{"role": "user", "content": query.question}]}
                            # Only the new message is sent in - the checkpointer (keyed
                            # by thread_id) merges it onto whatever history already
                            # exists for this session_id and gives the agent the full
                            # conversation automatically.
                            config = {"configurable": {"thread_id": session_id}}
                            if MetricsCallbackHandler is not None:
                                config["callbacks"] = [MetricsCallbackHandler()]
                            output = react_app.invoke(messages, config=config)

                            if isinstance(output, dict) and "messages" in output:
                                raw_content = output["messages"][-1].content
                            else:
                                raw_content = output

                            # P0 fix: sanitize BEFORE logging, not after - the
                            # raw content from a reasoning-capable model can
                            # contain a <think>...</think> block, and logging it
                            # verbatim would be "storing reasoning content" just
                            # as much as returning it to the user would. Only the
                            # already-sanitized text is ever logged or returned.
                            final_output = sanitize_answer(_extract_text(raw_content))

                            logger.info(
                                "request_id=%s final message content type=%s sanitized_value=%r",
                                request_id, type(raw_content).__name__, final_output,
                            )

                            result = {"answer": final_output, "session_id": response_session_id}

        except Exception as e:
            logger.error(
                "request_id=%s error handling /query for question=%r: %s",
                request_id, query.question, redact_secrets(str(e)),
            )
            logger.error(redact_secrets(traceback.format_exc()))
            # Redacted even though this text is returned to the CALLER, not
            # just logged - an unhandled exception from an HTTP tool call
            # can embed a request URL with an API key in it (see
            # utils/redaction.py), and that must never reach an API
            # response body either.
            result = _error_response(500, "internal_error", redact_secrets(str(e)), request_id)
            
    # Persist only the user-visible conversation turn.
    #
    # Internal LangGraph messages, tool calls, and reasoning content are
    # intentionally NOT stored. The final sanitized answer returned to the
    # frontend is the only assistant content persisted.
    if (
        not session_resolution_failed
        and isinstance(result, dict)
        and isinstance(result.get("answer"), str)
        and session_id is not None
    ):
        try:
            conversation_message_service.record_turn(
                session_id=session_id,
                question=query.question,
                answer=result["answer"],
            )
        except Exception as e:
            # Conversation-history persistence is best effort.
            # A database/history failure must never turn a successful
            # /query response into a 500 error.
            logger.warning(
                "request_id=%s failed to persist conversation history: %s",
                request_id,
                redact_secrets(str(e)),
            )

    logger.info("request_id=%s metrics=%s", request_id, metrics.as_log_fields())
    return result
