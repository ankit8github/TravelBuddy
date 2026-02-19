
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
│   └── currency_conversion.py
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

### Create Virtual Environment

```bash
python -m venv env
source env/bin/activate        # macOS/Linux
env\Scripts\Activate.ps1       # Windows
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Create `.env` in Project Root

```
GROQ_API_KEY=your_groq_api_key
GEOAPIFY_API_KEY=your_geoapify_key
OPENWEATHER_API_KEY=your_weather_key
TAVILY_API_KEY=your_tavily_key
```

### Run Server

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