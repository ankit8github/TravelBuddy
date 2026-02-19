# TravelBuddy – React frontend

Responsive React (Vite + TypeScript + Tailwind) UI for the AI Trip Planner. It talks to the FastAPI backend at `http://localhost:8000`.

## Run locally

1. **Backend** (from project root):
   ```bash
   uvicorn main:app --reload --port 8000
   ```

2. **Frontend** (from this folder):
   ```bash
   npm install
   npm run dev
   ```

   Open [http://localhost:3000](http://localhost:3000). The dev server proxies `/api/*` to the backend.

## Build for production

```bash
npm run build
npm run preview   # optional: serve dist/
```

Set `VITE_API_URL` to your backend URL when building if the API is not on the same origin.
