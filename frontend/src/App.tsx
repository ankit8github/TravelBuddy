import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";

import {
  getCurrentUser,
  getSessions,
  getSessionMessages,
  login,
  logout,
  register,
  sendQuery,
  type ConversationSession,
  type User,
} from "./api";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  timestamp: Date;
}

function AuthScreen({
  onAuthenticated,
}: {
  onAuthenticated: (user: User) => void;
}) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();

    if (!email.trim() || !password || loading) {
      return;
    }

    setError(null);
    setLoading(true);

    try {
      const user =
        mode === "login"
          ? await login(email.trim(), password)
          : await register(email.trim(), password);

      onAuthenticated(user);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Authentication failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-b from-slate-900 via-slate-800 to-slate-900 px-4">
      <div className="w-full max-w-md rounded-2xl bg-slate-800/80 border border-slate-600/50 p-7 shadow-xl">
        <div className="mb-7 text-center">
          <h1 className="font-display font-bold text-3xl text-white tracking-tight">
            TravelBuddy
          </h1>

          <p className="text-sand-400 mt-1">
            Your AI Travel Planner
          </p>
        </div>

        <div className="flex rounded-xl bg-slate-900/60 p-1 mb-6">
          <button
            type="button"
            onClick={() => {
              setMode("login");
              setError(null);
            }}
            className={`flex-1 rounded-lg py-2 text-sm font-medium transition-colors ${
              mode === "login"
                ? "bg-slate-700 text-white"
                : "text-sand-400"
            }`}
          >
            Login
          </button>

          <button
            type="button"
            onClick={() => {
              setMode("register");
              setError(null);
            }}
            className={`flex-1 rounded-lg py-2 text-sm font-medium transition-colors ${
              mode === "register"
                ? "bg-slate-700 text-white"
                : "text-sand-400"
            }`}
          >
            Create account
          </button>
        </div>

        <form onSubmit={submit} className="space-y-4">
          <div>
            <label className="block text-sm text-sand-300 mb-1.5">
              Email
            </label>

            <input
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-xl bg-slate-900/70 border border-slate-600/60 text-white px-3 py-3 outline-none focus:ring-2 focus:ring-wander-500/50"
              placeholder="you@example.com"
              disabled={loading}
            />
          </div>

          <div>
            <label className="block text-sm text-sand-300 mb-1.5">
              Password
            </label>

            <input
              type="password"
              autoComplete={
                mode === "login"
                  ? "current-password"
                  : "new-password"
              }
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-xl bg-slate-900/70 border border-slate-600/60 text-white px-3 py-3 outline-none focus:ring-2 focus:ring-wander-500/50"
              placeholder={
                mode === "register"
                  ? "At least 8 characters"
                  : "Your password"
              }
              disabled={loading}
            />
          </div>

          {error && (
            <div className="rounded-xl bg-red-900/30 border border-red-500/50 text-red-200 px-4 py-3 text-sm">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={!email.trim() || !password || loading}
            className="w-full rounded-xl bg-wander-500 hover:bg-wander-400 disabled:opacity-50 disabled:cursor-not-allowed text-white font-medium py-3 transition-colors"
          >
            {loading
              ? "Please wait…"
              : mode === "login"
                ? "Login"
                : "Create account"}
          </button>
        </form>
      </div>
    </div>
  );
}

function formatSessionLabel(
  session: ConversationSession,
): string {
  if (session.destination && session.duration_days) {
    return `${session.destination} · ${session.duration_days} days`;
  }

  if (session.destination) {
    return session.destination;
  }

  return "New conversation";
}

function App() {
  const [user, setUser] = useState<User | null>(null);

  const [authChecking, setAuthChecking] = useState(true);

  const [messages, setMessages] = useState<Message[]>([]);

  const [input, setInput] = useState("");

  const [loading, setLoading] = useState(false);

  const [error, setError] = useState<string | null>(null);

  const [sessions, setSessions] = useState<
    ConversationSession[]
  >([]);

  const [sessionsLoading, setSessionsLoading] =
    useState(false);

  const [selectedSessionId, setSelectedSessionId] = useState<
    string | null
  >(null);

  const bottomRef = useRef<HTMLDivElement>(null);

  const inputRef = useRef<HTMLTextAreaElement>(null);
  const loadSessionMessages = async (
    sessionId: string,
  ) => {
    try {
      const loadedMessages =
        await getSessionMessages(sessionId);

      setMessages(
        loadedMessages.map((message) => ({
          id: message.id,
          role: message.role,
          content: message.content,
          timestamp: new Date(message.created_at),
        })),
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Could not load conversation history.",
      );
    }
  };

  const getSessionStorageKey = (userId: string) =>
    `travelbuddy_session_${userId}`;

  /*
   * Load the authenticated user's conversations from the
   * backend. PostgreSQL is the source of truth.
   */
  const refreshSessions = async (
    userId: string,
    preferredSessionId?: string | null,
  ) => {
    setSessionsLoading(true);

    try {
      const loadedSessions = await getSessions();

      setSessions(loadedSessions);

      const storageKey = getSessionStorageKey(userId);

      const storedSessionId =
        localStorage.getItem(storageKey);

      const desiredSessionId =
        preferredSessionId ??
        storedSessionId ??
        null;

      const matchingSession = desiredSessionId
        ? loadedSessions.find(
            (session) => session.id === desiredSessionId,
          )
        : undefined;

      /*
       * If the previously selected session still belongs to
       * this authenticated user, restore it.
       *
       * Otherwise select the most recently active session.
       */
      const nextSession =
        matchingSession ??
        loadedSessions[0] ??
        null;

      const nextSessionId = nextSession?.id ?? null;

      setSelectedSessionId(nextSessionId);

      if (nextSessionId) {
        localStorage.setItem(
          storageKey,
          nextSessionId,
        );
        await loadSessionMessages(nextSessionId);
      } else {
        localStorage.removeItem(storageKey);
        setMessages([]);
      }

      return nextSessionId;
    } finally {
      setSessionsLoading(false);
    }
  };

  /*
   * Authentication bootstrap.
   *
   * The HttpOnly tb_auth cookie is the authentication source.
   * We then retrieve this user's sessions from PostgreSQL.
   */
  useEffect(() => {
    let cancelled = false;

    getCurrentUser()
      .then(async (currentUser) => {
        if (cancelled) {
          return;
        }

        setUser(currentUser);

        if (currentUser) {
          try {
            await refreshSessions(currentUser.id);
          } catch (err) {
            if (!cancelled) {
              setError(
                err instanceof Error
                  ? err.message
                  : "Could not load your trips.",
              );
            }
          }
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setError(
            err instanceof Error
              ? err.message
              : "Could not check login state.",
          );
        }
      })
      .finally(() => {
        if (!cancelled) {
          setAuthChecking(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({
      behavior: "smooth",
    });
  }, [messages, loading]);

  /*
   * Select an existing conversation.
   *
   * Messages belong to the previously selected conversation,
   * so clear the visible chat when switching sessions.
   */
  const handleSessionChange = async (
    nextSessionId: string,
  ) => {
    if (!user || loading) {
      return;
    }

    setSelectedSessionId(nextSessionId);

    localStorage.setItem(
      getSessionStorageKey(user.id),
      nextSessionId,
    );

    setMessages([]);
    setError(null);
    setInput("");

    await loadSessionMessages(nextSessionId);

    inputRef.current?.focus();
  }; 

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();

    const trimmed = input.trim();

    if (!trimmed || loading) {
      return;
    }

    setError(null);

    setMessages((m) => [
      ...m,
      {
        id: crypto.randomUUID(),
        role: "user",
        content: trimmed,
        timestamp: new Date(),
      },
    ]);

    setInput("");
    setLoading(true);

    try {
      const { answer, session_id } = await sendQuery(
        trimmed,
        selectedSessionId,
      );

      /*
       * The backend may create a new session when this was
       * a brand-new trip. The returned session_id therefore
       * becomes the canonical selected conversation.
       */
      setSelectedSessionId(session_id);

      if (user) {
        localStorage.setItem(
          getSessionStorageKey(user.id),
          session_id,
        );

        /*
         * Refresh metadata so a newly-created trip appears
         * immediately in the trip selector and an updated
         * version is reflected after modifications.
         *
         * refreshSessions() also reloads the persisted
         * conversation history from PostgreSQL.
         */
        await refreshSessions(user.id, session_id);
      } else {
        setMessages((m) => [
          ...m,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            content:
              typeof answer === "string"
                ? answer
                : JSON.stringify(answer, null, 2),
            timestamp: new Date(),
          },
        ]);
      }
    } catch (err) {
      const message =
        err instanceof Error
          ? err.message
          : "Something went wrong.";

      if (/not authenticated/i.test(message)) {
        if (user) {
          localStorage.removeItem(
            getSessionStorageKey(user.id),
          );
        }

        setUser(null);
        setSessions([]);
        setSelectedSessionId(null);
        setMessages([]);

        setError(
          "Your login session has expired. Please log in again.",
        );
      } else {
        setError(message);
      }
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  /*
   * New trip does NOT delete the old trip.
   *
   * It simply starts a new conversation. The next /query
   * request is sent with session_id = null, causing the
   * backend to create a new session.
   */
  const handleNewTrip = () => {
    if (!user || loading) {
      return;
    }

    localStorage.removeItem(
      getSessionStorageKey(user.id),
    );

    setSelectedSessionId(null);
    setMessages([]);
    setError(null);
    setInput("");

    inputRef.current?.focus();
  };

  const handleLogout = async () => {
    if (loading) {
      return;
    }

    try {
      await logout();
    } finally {
      if (user) {
        localStorage.removeItem(
          getSessionStorageKey(user.id),
        );
      }

      setUser(null);
      setSessions([]);
      setSelectedSessionId(null);
      setMessages([]);
      setError(null);
    }
  };

  if (authChecking) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-slate-900 text-sand-300">
        Checking your session…
      </div>
    );
  }

  if (!user) {
    return (
      <AuthScreen
        onAuthenticated={async (authenticatedUser) => {
          setUser(authenticatedUser);
          setMessages([]);
          setError(null);

          try {
            await refreshSessions(
              authenticatedUser.id,
            );
          } catch (err) {
            setError(
              err instanceof Error
                ? err.message
                : "Could not load your trips.",
            );
          }
        }}
      />
    );
  }

  const selectedSession = sessions.find(
    (session) => session.id === selectedSessionId,
  );

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-slate-900 via-slate-800 to-slate-900">
      <header className="flex-shrink-0 border-b border-slate-700/50 bg-slate-900/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-3xl mx-auto px-4 sm:px-6 py-4">
          <div className="flex items-center justify-between gap-4">
            <div>
              <h1 className="font-display font-bold text-2xl sm:text-3xl text-white tracking-tight">
                TravelBuddy
              </h1>

              <p className="text-sand-400 text-sm sm:text-base mt-0.5">
                Your AI Travel Planner
              </p>
            </div>

            <div className="flex items-center gap-2">
              <span className="hidden sm:block text-xs text-sand-500 truncate max-w-48">
                {user.email}
              </span>

              <button
                onClick={handleNewTrip}
                disabled={loading}
                className="flex-shrink-0 text-sm px-3 py-1.5 rounded-lg border border-slate-600/50 text-sand-300 hover:text-white hover:border-slate-500 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
              >
                New conversation
              </button>

              <button
                onClick={handleLogout}
                disabled={loading}
                className="flex-shrink-0 text-sm px-3 py-1.5 rounded-lg border border-slate-600/50 text-sand-300 hover:text-white hover:border-slate-500 disabled:opacity-50 transition-colors"
              >
                Logout
              </button>
            </div>
          </div>

          {sessions.length > 0 && (
            <div className="mt-4">
              <label className="block text-xs text-sand-500 mb-1.5">
                My trips
              </label>

              <select
                value={selectedSessionId ?? ""}
                onChange={(e) =>
                  handleSessionChange(e.target.value)
                }
                disabled={loading || sessionsLoading}
                className="w-full rounded-xl bg-slate-800 border border-slate-600/60 text-white px-3 py-2.5 outline-none focus:ring-2 focus:ring-wander-500/50 disabled:opacity-50"
              >
                {sessions.map((session) => (
                  <option
                    key={session.id}
                    value={session.id}
                  >
                    {formatSessionLabel(session)}
                    {session.version
                      ? ` · v${session.version}`
                      : ""}
                  </option>
                ))}
              </select>

              {selectedSession && (
                <p className="text-xs text-sand-500 mt-1.5">
                  {selectedSession.is_active
                    ? "Active trip"
                    : "Conversation without an active trip"}
                </p>
              )}
            </div>
          )}

          {sessions.length === 0 && (
            <div className="mt-4 rounded-xl bg-slate-800/60 border border-slate-700/50 px-3 py-2.5 text-sm text-sand-400">
              No trips yet. Plan your first trip below.
            </div>
          )}
        </div>
      </header>

      <main className="flex-1 flex flex-col max-w-3xl w-full mx-auto px-4 sm:px-6 py-6">
        {messages.length === 0 &&
          !loading &&
          !selectedSession && (
            <p className="text-sand-400 text-center text-base sm:text-lg mb-4">
              Welcome back. Where would you like to travel?
            </p>
          )}

        {messages.length === 0 &&
          !loading &&
          selectedSession && (
            <p className="text-sand-400 text-center text-sm sm:text-base mb-4">
              {formatSessionLabel(selectedSession)}
              {" · "}
              Ask me to show or modify this trip.
            </p>
          )}

        <div className="flex-1 space-y-6 pb-4">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${
                msg.role === "user"
                  ? "justify-end"
                  : "justify-start"
              }`}
            >
              <div
                className={`max-w-[90%] sm:max-w-[85%] rounded-2xl px-4 py-3 ${
                  msg.role === "user"
                    ? "bg-wander-600 text-white"
                    : "bg-slate-700/60 text-sand-200 border border-slate-600/50"
                }`}
              >
                {msg.role === "user" ? (
                  <p className="whitespace-pre-wrap break-words">
                    {msg.content}
                  </p>
                ) : (
                  <div className="chat-markdown prose prose-invert max-w-none">
                    <ReactMarkdown>
                      {msg.content}
                    </ReactMarkdown>
                  </div>
                )}
              </div>
            </div>
          ))}

          {loading && (
            <div className="flex justify-start">
              <div className="bg-slate-700/60 border border-slate-600/50 rounded-2xl px-4 py-3 flex items-center gap-2 text-sand-400">
                <span className="inline-block w-2 h-2 rounded-full bg-wander-400 animate-pulse" />

                <span className="inline-block w-2 h-2 rounded-full bg-wander-400 animate-pulse [animation-delay:0.2s]" />

                <span className="inline-block w-2 h-2 rounded-full bg-wander-400 animate-pulse [animation-delay:0.4s]" />

                <span className="ml-1 text-sm">
                  Planning your trip…
                </span>
              </div>
            </div>
          )}
        </div>

        {error && (
          <div className="rounded-xl bg-red-900/30 border border-red-500/50 text-red-200 px-4 py-3 text-sm mb-4">
            {error}
          </div>
        )}

        <form
          onSubmit={handleSubmit}
          className="flex-shrink-0"
        >
          <div className="flex gap-2 items-end rounded-2xl bg-slate-800/80 border border-slate-600/50 p-2 focus-within:ring-2 focus-within:ring-wander-500/50 focus-within:border-wander-500/50 transition-all">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (
                  e.key === "Enter" &&
                  !e.shiftKey
                ) {
                  e.preventDefault();
                  handleSubmit(e);
                }
              }}
              placeholder={
                selectedSession
                  ? "e.g. Show my itinerary or make Day 1 cheaper"
                  : "e.g. Plan a trip to Goa for 5 days"
              }
              rows={1}
              className="flex-1 min-h-[44px] max-h-32 resize-none bg-transparent text-white placeholder-sand-500 px-3 py-2.5 outline-none rounded-xl"
              disabled={loading}
            />

            <button
              type="submit"
              disabled={!input.trim() || loading}
              className="flex-shrink-0 h-11 px-5 rounded-xl bg-wander-500 hover:bg-wander-400 disabled:opacity-50 disabled:cursor-not-allowed text-white font-medium transition-colors"
            >
              Send
            </button>
          </div>
        </form>
      </main>

      <div ref={bottomRef} />
    </div>
  );
}

export default App;