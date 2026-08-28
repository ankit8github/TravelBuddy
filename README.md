
---

# 🌍 TravelBuddy - AI Trip Planner

An AI-powered travel planning application that generates personalized, day-by-day travel itineraries using an **agentic AI workflow**.

Built with **FastAPI + LangGraph (backend)** and **React + TypeScript (frontend)**, the system integrates real-time data sources such as weather, places, currency conversion, and expense calculation.

---

## 🚀 Features

* 🧠 **Agentic AI Workflow** (LangGraph-based multi-tool reasoning)
* 📅 **Detailed Day-by-Day Itineraries**
* 🗺 **Mainstream + Offbeat Recommendations**
* 🌦 **Real-Time Weather Insights**
* 🍽 **Restaurant & Hotel Suggestions**
* 🚌 **Transportation Guidance**
* 💰 **Automated Expense Calculation**
* 💱 **Live Currency Conversion**
* 💬 **Modern Chat-Based UI**
* 📝 **Markdown-formatted responses**

---

## 🏗 Architecture Overview

```
User (React UI)
      ↓
FastAPI Backend (/query)
      ↓
LangGraph Agent
      ↓
LLM (Groq Llama 3.1)
      ↓
Tool Calls:
   • Weather API
   • Geoapify Place Search
   • Tavily Search (fallback)
   • Expense Calculator
   • Currency Converter
      ↓
Final AI Response
      ↓
Rendered in Chat UI
```

---

## 🛠 Tech Stack

### 🔹 Backend

* **FastAPI**
* **LangChain + LangGraph**
* **Groq (Llama 3.1 models)**
* **Geoapify API**
* **OpenWeather API**
* **Tavily Search API**
* Python 3.13+

### 🔹 Frontend

* React 18 + TypeScript
* Vite
* Tailwind CSS
* React Markdown

---

## 📂 Project Structure

```
AI_Trip_Planner/
│
├── main.py                     # FastAPI entry point
├── requirements.txt
├── config/
│   └── config.yaml
│
├── Agent/
│   └── Agentic_Workflow.py     # LangGraph agent orchestration
│
├── Tools/
│   ├── weather_info_Tool.py
│   ├── place_search_Tool.py
│   ├── expense_calculator_Tool.py
│   ├── currency_conversion_Tool.py
│   └── arithmetic_operation_Tool.py
│
├── utils/
│   ├── model_loader.py
│   ├── place_info_search.py
│   ├── weather_info.py
│   ├── expense_calculator.py
│   ├── currency_conversion.py
│   └── trip_modification.py    # conversational edits to an existing TripPlan
│
├── db/                          # SQLAlchemy engine/session + ORM models
├── repositories/                # TripPlan persistence interface (SQL + in-memory)
├── services/                    # TripPlanService - business logic over the repository
├── migrations/                  # Alembic migrations (`alembic upgrade head`)
│
├── prompt_library/
│   └── prompt.py
│
└── frontend/
    ├── src/
    │   ├── App.tsx
    │   ├── api.ts
    │   └── main.tsx
    ├── package.json
    └── vite.config.ts
```

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/AI_Trip_Planner.git
cd AI_Trip_Planner
```

---

## 🔧 Backend Setup

### Install Dependencies

Using [uv](https://docs.astral.sh/uv/) (recommended - this project ships a `uv.lock`):

```bash
uv sync
```

Or with plain pip:

```bash
python -m venv env
source env/bin/activate        # macOS/Linux
env\Scripts\Activate.ps1       # Windows
pip install -r requirements.txt
```

### Create `.env` in Project Root

Variable names must match exactly - the app reads these via `os.getenv(...)`:

```
GROQ_API_KEY=your_groq_api_key
GEOAPIFY_API_KEY=your_geoapify_key
OPEN_WEATHER_API_KEY=your_weather_key
TAVILY_API_KEY=your_tavily_key
EXCHANGE_RATE_API_KEY=your_exchangerate_key
GEMINI_API_KEY=your_gemini_key   # optional - only needed if you pass model_provider="gemini"
```

### PostgreSQL Setup (Trip Persistence)

Trip plans (see "Persistent Structured Trip State" below) are stored in
PostgreSQL, running directly on your machine - **no Docker required**.
This is optional: if `DATABASE_URL` is left unset, the app falls back to
an in-memory trip store (fine for quick local testing, but trips don't
survive a restart and aren't shared across worker processes).

**1. Install PostgreSQL** (skip if you already have it):

- **Windows**: download and run the installer from
  [postgresql.org/download/windows](https://www.postgresql.org/download/windows/)
  (or `winget install PostgreSQL.PostgreSQL`). Accept the defaults; note
  the port (default `5432`) and the password you set for the `postgres`
  superuser.
- **macOS**: `brew install postgresql@16 && brew services start postgresql@16`
- **Linux**: `sudo apt install postgresql && sudo systemctl start postgresql`

**2. Create the app's database and user** (run once, using `psql` -
included with the installer; on Windows this is "SQL Shell (psql)" in the
Start menu, or `psql -U postgres` from a regular terminal):

```sql
CREATE USER travelbuddy WITH PASSWORD 'travelbuddy';
CREATE DATABASE travelbuddy OWNER travelbuddy;
```

**3. Set `DATABASE_URL` in your `.env`** (see `.env.example`):

```
DATABASE_URL=postgresql+psycopg2://travelbuddy:travelbuddy@localhost:5432/travelbuddy
```

**4. Run the migration** to create the `trip_plans` table:

```bash
# with uv:
uv run alembic upgrade head

# or, with your virtualenv active:
alembic upgrade head
```

That's it - `uvicorn main:app` (below) will now persist every trip
automatically. To verify it's connected, check the startup log line: it
either says nothing unusual (persistence is active) or logs a warning
that it's falling back to the in-memory store (check `DATABASE_URL` and
that PostgreSQL is running).

To reset the database during development (drops all saved trips):

```bash
alembic downgrade base && alembic upgrade head
```

### Persistent Structured Trip State

Once a fresh trip is planned (e.g. "Plan a trip to Goa for 4 days"), it's saved as a
`TripPlan` row keyed by `session_id`. Later messages in the same conversation that
match a supported edit - "make day N cheaper", "remove the restaurant from day N",
"add (more) activities to day N", "make the whole trip cheaper" - load that saved
plan, apply the change deterministically (no LLM involved in the edit itself, see
`utils/trip_modification.py`), and save it back. This works across a server
restart: the trip lives in PostgreSQL (or the in-memory fallback, which does not
survive a restart), not in server process memory.

**Versioning is single-row, in-place, optimistic concurrency - not a per-edit
history table.** Concretely:

* A **modification** ("make day 3 cheaper") goes through `update()`
  (`repositories/trip_plan_repository.py`), which does one conditional
  `UPDATE ... WHERE id = :id AND version = :expected`. It overwrites the SAME
  row and increments `version` by 1 - it never inserts a new row. So after a
  modification you'll always see: the same `id`, `version` bumped by exactly 1,
  `is_active` unchanged (still `true`), and exactly one row for that trip. If two
  requests race on the same stale version, the loser gets a clear
  `StaleTripPlanError` (surfaced to the user as "this trip was just updated
  elsewhere") instead of silently clobbering the winner's change.
* A brand-new **fresh trip request** for a session that already has an active
  trip goes through `create()`, which flips the old trip's `is_active` to
  `false` (kept, not deleted) and inserts a new row for the new trip. This is
  the *only* way this table ever accumulates more than one row per session -
  it's an incidental audit trail of past trips for a session, not a version
  history of edits to one trip.

This is the intended design, not a shortcut: this project has no requirement for
point-in-time recovery of a trip's edit history, so a single authoritative row per
trip (protected by optimistic concurrency) is the simplest correct
implementation. See `repositories/trip_plan_repository.py`'s module docstring and
`tests/test_trip_plan_repository.py` for the tests that lock this behavior in.

### Run Server

With `uv`:

```bash
uv run uvicorn main:app --reload
```

Or, with your virtualenv active:

```bash
uvicorn main:app --reload
```

Backend runs at:

```
http://localhost:8000
```

API Docs:

```
http://localhost:8000/docs
```

---

## 🎨 Frontend Setup

### Navigate to Frontend

```bash
cd frontend
```

### Install Dependencies

```bash
npm install
```

### Create `.env`

```
VITE_API_URL=http://localhost:8000
```

### Start Dev Server

```bash
npm run dev
```

Frontend runs at:

```
http://localhost:3000
```

---

## 📡 API Endpoint

### `POST /query`

**Request**

```json
{
  "question": "Plan a 5-day trip to Bali with a $1500 budget"
}
```

**Response**

```json
{
  "answer": "Detailed itinerary with daily plan, cost breakdown, weather insights..."
}
```

---

## 🧠 Agentic Workflow

The system uses **LangGraph** to implement:

* State-based agent flow
* Tool calling with structured inputs
* Conditional branching
* Multi-step reasoning
* Tool result feedback loop

This enables:

* Real-time weather fetching
* Place discovery via Geoapify
* Web fallback via Tavily
* Expense calculations
* Currency conversions

---

## 🔑 API Keys Required

| Service     | Required | Purpose       |
| ----------- | -------- | ------------- |
| Groq        | ✅        | LLM inference |
| Geoapify    | ✅        | Place search  |
| OpenWeather | Optional | Weather data  |
| Tavily      | Optional | Web fallback  |

---

## 🚀 Production Deployment

### Backend

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Frontend

```bash
npm run build
```

Deploy `dist/` to any static hosting (Vercel, Netlify, etc.).

---

## 🧩 Adding New Tools

1. Create new tool inside `Tools/`
2. Register it in `Agentic_Workflow.py`
3. Bind it to the LLM
4. Update system prompt if needed

---

## 📈 Why This Project Stands Out

* Demonstrates real **agent-based AI architecture**
* Multi-tool orchestration with fallback logic
* Production-style FastAPI backend
* Strong separation of concerns
* Real-world API integration
* Modern frontend stack

This is not just an LLM wrapper — it’s a structured AI system.

---

## 📄 License

MIT License

---

## 👨‍💻 Author

Ankit Kashyap
AI & Data Science Engineer

---