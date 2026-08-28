# TravelBuddy

**AI-powered travel planning from natural language to personalized itinerary.**

TravelBuddy turns a simple travel idea into a structured trip plan. Describe where you want to go, how long you want to stay, your budget and preferences, and TravelBuddy combines AI reasoning with live travel data to build and refine an itinerary.

The project is designed around a simple principle:

> **Natural language → AI planning → live travel data → personalized itinerary**

---

## What is TravelBuddy?

TravelBuddy is an AI travel-planning application built to handle more than a simple chatbot conversation.

A user can ask:

- "Plan a 5-day trip to Goa."
- "Make Day 2 cheaper."
- "Change Day 1 to focus on nature."
- "Remove the restaurant from Day 3."
- "Show my updated itinerary."
- "What's the weather in Delhi?"
- "Convert 500 USD to INR."

The application determines how each request should be handled and uses the least expensive / most appropriate execution path available.

Simple deterministic requests can bypass the LLM entirely, while more complex planning requests can use the agentic LangGraph workflow.

---

## Product Vision

Travel planning normally requires switching between search engines, maps, weather services, currency converters, restaurant research and spreadsheets.

TravelBuddy brings those steps into a conversational interface.

The goal is not simply to generate text about travel.

The goal is to produce a **structured, persistent and modifiable trip plan**.

---

## Core Capabilities

### AI Trip Planning

Convert natural-language travel requests into structured itineraries containing:

- destinations
- day-by-day activities
- restaurants
- estimated costs
- accommodation
- travel information
- itinerary-level budget summaries

### Conversational Trip Modification

Existing trips can be modified using natural language.

Examples:

```text
Make Day 2 cheaper
Remove the restaurant from Day 3
Add more activities to Day 4
Change Day 1 to focus on nature
Change Day 2 to focus on food and cuisine
```

The modification layer is intentionally deterministic for recognized operations, avoiding unnecessary LLM calls.

### Itinerary Retrieval

Users can retrieve the current itinerary without asking the LLM to regenerate it.

Examples:

```text
Show my itinerary
Show my updated itinerary
What's my current trip?
Show my Goa itinerary
```

### Live Travel Data

The planner integrates external travel-data tools for:

* weather
* place discovery
* expense calculations
* currency conversion
* broader travel search

### Budget Awareness

Trip plans contain structured budget information including:

* accommodation
* activities and food
* total estimated cost
* daily average

Budget-oriented modifications can update the affected activities and recompute the overall trip cost.

---

# Architecture

```text
                         ┌──────────────────────┐
                         │   React / Vite UI    │
                         └──────────┬───────────┘
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │      FastAPI         │
                         │   authenticated API  │
                         └──────────┬───────────┘
                                    │
                           Request Routing
                                    │
             ┌──────────────────────┼──────────────────────┐
             │                      │                      │
             ▼                      ▼                      ▼
      Fast / Direct          Deterministic           ReAct Agent
        Paths                  Planning              LangGraph
             │                      │                      │
             │                      │                      ▼
             │                      │                 Tool Calling
             │                      │                      │
             │                      │          ┌───────────┼───────────┐
             │                      │          │           │           │
             │                      │       Weather      Places     Currency
             │                      │          │           │           │
             │                      │          └───────────┼───────────┘
             │                      │                      │
             └──────────────────────┴──────────────────────┘
                                    │
                                    ▼
                              Structured TripPlan
                                    │
                                    ▼
                         ┌──────────────────────┐
                         │ Trip Plan Services  │
                         │ & Repositories      │
                         └──────────┬───────────┘
                                    │
                                    ▼
                              PostgreSQL
```

---

# Intelligent Request Routing

One of the key engineering decisions in TravelBuddy is **deterministic-first routing**.

The application does not send every message to an LLM.

Requests are progressively checked for specialized handling.

```text
User request
     │
     ▼
Fast-path response?
     │
     ├── yes ──► direct response
     │
     ▼
Direct weather request?
     │
     ├── yes ──► weather tool
     │
     ▼
Direct currency request?
     │
     ├── yes ──► currency conversion
     │
     ▼
Recognized trip modification?
     │
     ├── yes ──► deterministic modification
     │
     ▼
Itinerary retrieval?
     │
     ├── yes ──► persisted itinerary
     │
     ▼
Deterministic planning pipeline?
     │
     ├── yes ──► structured planning
     │
     ▼
LangGraph ReAct agent
```

This reduces unnecessary model calls and makes common operations faster and more predictable.

---

# Agentic Planning

For requests that require broader reasoning, TravelBuddy uses a LangGraph-based ReAct workflow.

The graph contains:

```text
START
  │
  ▼
Agent
  │
  ├── tool calls? ──► Tools ──► Agent
  │
  └── final response ──► END
```

The agent can use the application's travel tools to gather information before producing its answer.

The implementation also maintains conversational state through a LangGraph checkpointer so follow-up requests can refer to the existing conversation context.

---

# LLM Fallback Architecture

TravelBuddy does not depend on a single LLM provider.

The system supports:

* Groq
* Ollama
* Gemini

Provider selection is environment-driven.

Separate fallback chains are used for different model requirements:

1. Tool-calling
2. Structured extraction
3. Final synthesis

The fallback system also tracks the provider that actually served a request and supports provider failure handling / circuit-breaking behavior.

This means an unavailable provider does not necessarily make the complete application unavailable.

---

# Structured Trip State

TravelBuddy represents trips using structured models rather than treating the generated itinerary as an arbitrary block of text.

The core domain contains concepts such as:

```text
TripRequest
TripPlan
TripDay
Activity
Place
Budget
Source
```

This enables deterministic operations such as:

```text
Make Day 2 cheaper
Remove the restaurant from Day 3
Add more activities
Change the focus of a day
```

without regenerating the entire trip from scratch.

---

# Persistence

The application separates persistence concerns into services and repositories.

Important persisted concepts include:

* users
* authentication sessions
* conversation sessions
* conversation messages
* trip plans
* trip-plan versions

PostgreSQL is the intended persistent storage backend.

The project also contains an in-memory fallback for environments where PostgreSQL is not configured, which is useful for quick local development but does not survive a server restart.

---

# Authentication & Security

The API requires authentication for protected operations.

The authenticated user is derived from the server-side authentication context rather than accepting a client-supplied `user_id` in the query body.

Session ownership is checked before a conversation is accessed.

The application also includes:

* HTTP-only authentication cookies
* explicit CORS configuration
* rate limiting
* API-key / secret redaction
* log sanitization
* protected session access
* trip ownership checks
* role-based access control
* stale-version protection for trip updates

The API refuses wildcard CORS origins because credentialed cookie requests require explicit origins.

---

# External Tools

TravelBuddy currently organizes travel tools around several domains.

| Tool                | Purpose                                        |
| ------------------- | ---------------------------------------------- |
| Weather             | Current travel weather information             |
| Place Search        | Attractions, activities and location discovery |
| Expense Calculator  | Trip cost calculations                         |
| Currency Conversion | Currency conversion                            |
| Travel Search       | Broader travel information                     |

External API credentials are configured through environment variables and are never intended to be committed to Git.

---

# Frontend

The frontend is built with:

* React
* TypeScript
* Vite
* CSS

The UI intentionally uses a minimal editorial travel aesthetic rather than a conventional AI-dashboard design.

The homepage communicates the product through:

> **YOUR TRIP. PLANNED BY AI.**

and:

> **FROM IDEA TO ITINERARY.**

The planner itself provides a conversational interface for creating and modifying trips.

---

# Tech Stack

### Backend

* Python
* FastAPI
* Pydantic
* SQLAlchemy
* PostgreSQL
* Uvicorn

### AI / Agent Framework

* LangChain
* LangGraph
* Groq
* Ollama
* Gemini

### Travel Data

* Geoapify
* OpenWeather
* Tavily
* ExchangeRate API

### Frontend

* React
* TypeScript
* Vite
* CSS

### Testing

* pytest
* FastAPI TestClient
* asyncio / anyio test infrastructure

### Package Management

* uv

---

# Project Structure

```text
AI_Trip_Planner/
│
├── Agent/
│   ├── Agentic_Workflow.py
│   └── deterministic_planner.py
│
├── Tools/
│   ├── weather_info_Tool.py
│   ├── place_search_Tool.py
│   ├── expense_calculator_Tool.py
│   └── currency_conversion_Tool.py
│
├── services/
│   ├── auth_service.py
│   ├── conversation_message_service.py
│   ├── session_service.py
│   └── trip_plan_service.py
│
├── repositories/
│   ├── user_repository.py
│   ├── auth_session_repository.py
│   ├── conversation_session_repository.py
│   ├── conversation_message_repository.py
│   └── trip_plan_repository.py
│
├── schemas/
│   ├── auth.py
│   └── trip.py
│
├── utils/
│   ├── llm_fallback.py
│   ├── intent_router.py
│   ├── instrumentation.py
│   ├── redaction.py
│   ├── geocoding.py
│   ├── weather_info.py
│   └── trip_modification.py
│
├── db/
│
├── tests/
│
├── frontend/
│   ├── public/
│   └── src/
│
├── main.py
├── pyproject.toml
├── uv.lock
└── .env.example
```

---

# Getting Started

## Prerequisites

Install:

* Python 3.13+
* uv
* Node.js / npm
* PostgreSQL for persistent local storage
* Ollama if using the local Ollama provider

At least one supported LLM provider must be configured.

---

## Backend Setup

Create the environment and install dependencies:

```powershell
uv sync
```

Create the environment file:

```powershell
Copy-Item .env.example .env
```

Then configure the required credentials in `.env`.

---

# Environment Variables

The project uses environment variables for provider credentials and application configuration.

Important variables include:

```text
GROQ_API_KEY
GEMINI_API_KEY

LLM_PROVIDER

OLLAMA_BASE_URL
OLLAMA_MODEL

GEOAPIFY_API_KEY
OPEN_WEATHER_API_KEY
TAVILY_API_KEY
EXCHANGE_RATE_API_KEY

DATABASE_URL
```

Never commit `.env` or real API credentials.

---

# PostgreSQL Setup

For persistent local trip storage, configure:

```text
DATABASE_URL=postgresql+psycopg2://<user>:<password>@localhost:5432/<database>
```

The exact database setup should follow the project's current migration/database configuration.

If `DATABASE_URL` is not configured, the application can fall back to in-memory trip storage for local experimentation, but that data will not survive a server restart.

---

# Run the Backend

From the project root:

```powershell
uv run uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

---

# Run the Frontend

From another terminal:

```powershell
cd frontend
npm install
npm run dev
```

The Vite development server runs on the configured frontend port, typically:

```text
http://localhost:3000
```

---

# Example Conversations

### Create a trip

```text
Plan a 5-day trip to Goa with a moderate budget.
```

### Modify a trip

```text
Make Day 2 cheaper.
```

### Change the focus

```text
Change Day 1 to focus on nature and outdoors.
```

### Add activities

```text
Add more activities to Day 4.
```

### Remove a restaurant

```text
Remove the restaurant from Day 3.
```

### Retrieve the current itinerary

```text
Show my updated itinerary.
```

### Direct travel information

```text
What's the weather in Delhi?
```

```text
Convert 500 USD to INR.
```

---

# Testing

The project has a broad automated test suite covering the major application layers.

The latest full validation run:

```text
434 passed
1 warning
```

The suite covers areas including:

* authentication
* authorization
* RBAC
* trip ownership
* session handling
* conversation persistence
* deterministic planning
* trip modification
* itinerary retrieval
* query routing
* LLM bypass paths
* LLM fallback behavior
* agent graph construction
* tool integration
* weather handling
* schema validation
* repository behavior
* service behavior
* instrumentation
* secret redaction

Run the full suite with:

```powershell
uv run pytest -q
```

---

# Frontend Validation

Build the production frontend with:

```powershell
cd frontend
npm run build
```

The current production build completes successfully.

---

# Engineering Highlights

### Deterministic-first execution

Recognized operations such as direct weather, currency conversion, itinerary retrieval and trip modifications can avoid unnecessary LLM calls.

### Structured state instead of text-only responses

Trips are represented as structured domain objects, allowing individual days and activities to be modified safely.

### Provider resilience

LLM providers are configured through fallback chains rather than assuming a single provider is always available.

### Persistence and ownership

Trip plans and conversations are associated with authenticated users and protected against cross-user access.

### Safe logging

Secrets are redacted before they can reach logs or user-visible error responses.

### Concurrency-aware API routing

The main query endpoint uses a synchronous FastAPI route because the current LangGraph/tool pipeline performs synchronous I/O; FastAPI can execute the route in its worker pool rather than blocking the event loop.

### Comprehensive testing

The application is backed by a large integration/unit test suite rather than relying solely on manual UI testing.

---

# Current Limitations

TravelBuddy is a portfolio/engineering project and should not be represented as a fully production-deployed commercial travel service.

Current limitations include:

* external API availability can affect travel-data features
* estimated activity costs are not guaranteed live prices
* local in-memory storage does not survive backend restarts
* LLM provider availability depends on configured credentials/endpoints
* external travel data may vary in completeness and freshness
* the application still requires careful production deployment configuration before public internet exposure

---

# Future Improvements

Potential future directions include:

* richer travel preference modeling
* stronger geographic itinerary optimization
* improved transportation planning
* additional travel-data providers
* richer map integration
* persistent long-term user preferences
* production-grade distributed background processing
* expanded observability
* deployment automation
* additional AI evaluation benchmarks
* more sophisticated cost optimization

---

# Philosophy

TravelBuddy is intentionally designed around a hybrid architecture.

Not every problem needs an LLM.

Not every problem should be solved with deterministic rules either.

The application combines both:

Deterministic logic
        +
Structured data
        +
Live external tools
        +
Agentic reasoning
        +
Persistent state
        =
TravelBuddy

The result is a travel planner that aims to be conversational without giving up predictability, structure and engineering control.

---

# Author

**Ankit Kashyap**

AI Engineer

- GitHub: https://github.com/ankit8github
- LinkedIn: https://www.linkedin.com/in/ankitkashyap01/

---

## License

License information has not yet been specified for this repository.
