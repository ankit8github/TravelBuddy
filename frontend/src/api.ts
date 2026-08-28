const API_BASE = import.meta.env.VITE_API_URL;

if (!API_BASE) {
  throw new Error("VITE_API_URL is not defined in .env");
}

export interface User {
  id: string;
  email: string;
  role: string;
  created_at: string;
}
export interface ConversationSession {
  id: string;
  destination: string | null;
  duration_days: number | null;
  version: number | null;
  is_active: boolean;
  created_at: string;
  last_active_at: string;
}
export async function getSessions(): Promise<ConversationSession[]> {
  return request<ConversationSession[]>("/sessions", {
    method: "GET",
  });
}
export interface QueryResponse {
  answer: string;
  session_id: string;
}
export interface ConversationMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at: string;
}
export async function getSessionMessages(
  sessionId: string,
): Promise<ConversationMessage[]> {
  return request<ConversationMessage[]>(
    `/sessions/${sessionId}/messages`,
    {
      method: "GET",
    },
  );
}

async function parseError(res: Response): Promise<Error> {
  const text = await res.text();

  try {
    const body = JSON.parse(text);

    const detail =
      typeof body?.detail === "string"
        ? body.detail
        : typeof body?.error?.message === "string"
          ? body.error.message
          : `Request failed: ${res.status}`;

    return new Error(detail);
  } catch {
    return new Error(text || `Request failed: ${res.status}`);
  }
}

async function request<T>(
  path: string,
  init: RequestInit = {},
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,

    // IMPORTANT:
    // Backend authentication uses the HttpOnly tb_auth cookie.
    credentials: "include",

    headers: {
      "Content-Type": "application/json",
      ...(init.headers ?? {}),
    },
  });

  if (!res.ok) {
    throw await parseError(res);
  }

  return res.json();
}

export async function getCurrentUser(): Promise<User | null> {
  const res = await fetch(`${API_BASE}/auth/me`, {
    credentials: "include",
  });

  if (res.status === 401) {
    return null;
  }

  if (!res.ok) {
    throw await parseError(res);
  }

  return res.json();
}

export async function register(
  email: string,
  password: string,
): Promise<User> {
  return request<User>("/auth/register", {
    method: "POST",
    body: JSON.stringify({
      email,
      password,
    }),
  });
}

export async function login(
  email: string,
  password: string,
): Promise<User> {
  return request<User>("/auth/login", {
    method: "POST",
    body: JSON.stringify({
      email,
      password,
    }),
  });
}

export async function logout(): Promise<void> {
  await request<{ status: string }>("/auth/logout", {
    method: "POST",
  });
}

export async function sendQuery(
  question: string,
  sessionId?: string | null,
): Promise<QueryResponse> {
  return request<QueryResponse>("/query", {
    method: "POST",
    body: JSON.stringify({
      question,
      session_id: sessionId ?? null,
    }),
  });
}