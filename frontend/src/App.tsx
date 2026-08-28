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

type View = "home" | "planner";

const stories = [
  {
    category: "SLOW TRAVEL",
    title: "The quiet side of Goa",
    description:
      "Beyond the beaches: old villages, Portuguese architecture and long afternoons by the coast.",
    image:
      "https://images.unsplash.com/photo-1512343879784-a960bf40e7f2?auto=format&fit=crop&w=1400&q=85",
  },
  {
    category: "ESCAPES",
    title: "Three days somewhere beautiful",
    description:
      "A little time away can change the way you see a place — and yourself.",
    image:
      "https://images.unsplash.com/photo-1469474968028-56623f02e42e?auto=format&fit=crop&w=1200&q=85",
  },
  {
    category: "TRAVEL NOTES",
    title: "Leave room for the unexpected",
    description:
      "The best journeys are rarely the ones planned down to the last minute.",
    image:
      "https://images.unsplash.com/photo-1500530855697-b586d89ba3ee?auto=format&fit=crop&w=1200&q=85",
  },
];

const destinations = [
  {
    name: "Goa",
    country: "India",
    image:
      "https://images.unsplash.com/photo-1512343879784-a960bf40e7f2?auto=format&fit=crop&w=900&q=85",
  },
  {
    name: "Rajasthan",
    country: "India",
    image:
      "https://images.unsplash.com/photo-1477587458883-47145ed94245?auto=format&fit=crop&w=900&q=85",
  },
  {
    name: "Kerala",
    country: "India",
    image:
      "https://images.unsplash.com/photo-1602216056096-3b40cc0c9944?auto=format&fit=crop&w=900&q=85",
  },
  {
    name: "Japan",
    country: "Asia",
    image:
      "https://images.unsplash.com/photo-1493976040374-85c8e12f0c0e?auto=format&fit=crop&w=900&q=85",
  },
  {
    name: "Portugal",
    country: "Europe",
    image:
      "https://images.unsplash.com/photo-1555881400-74d7acaacd8b?auto=format&fit=crop&w=900&q=85",
  },
  {
    name: "Vietnam",
    country: "Asia",
    image:
      "https://images.unsplash.com/photo-1528127269322-539801943592?auto=format&fit=crop&w=900&q=85",
  },
];

function Header({
  user,
  onPlan,
  onSignIn,
  onLogout,
}: {
  user: User | null;
  onPlan: () => void;
  onSignIn: () => void;
  onLogout: () => void;
}) {
  return (
    <header className="editorial-header">
      <div className="editorial-header-inner">
        <button
          type="button"
          className="brand"
          onClick={() => window.scrollTo({ top: 0, behavior: "smooth" })}
        >
          <img
            className="brand-logo"
            src="/travelbuddy-logo.png"
            alt="TRAVELBUDDY"
          />
        </button>

        <nav className="desktop-nav" aria-label="Main navigation">
          <a href="#journal">Journal</a>
          <a href="#destinations">Destinations</a>
          <button type="button" className="primary-button header-plan" onClick={onPlan}>
            PLAN YOUR TRIP
          </button>
        </nav>

        <div className="header-actions">
          {user ? (
            <>
              <button
                type="button"
                className="header-link saved-link"
                onClick={onPlan}
              >
                My trips
              </button>

              <button
                type="button"
                className="header-outline"
                onClick={onLogout}
              >
                Sign out
              </button>
            </>
          ) : (
            <button
              type="button"
              className="header-outline"
              onClick={onSignIn}
            >
              Sign in
            </button>
          )}
        </div>
      </div>
    </header>
  );
}

function HomePage({
  onPlan,
}: {
  onPlan: () => void;
}) {
  return (
    <div className="site-page">
     <section className="hero-section">
  <div className="hero-editorial-copy">
    <p className="eyebrow">THE TRAVEL JOURNAL · 2026</p>

    <h1>
      Go somewhere
      <br />
      <em>worth remembering.</em>
    </h1>

    <p className="hero-description">
      Discover places, collect ideas and let TravelBuddy shape
      the journey around you.
    </p>

    <div className="hero-proposition">
      <p className="hero-proposition-title">YOUR TRIP. PLANNED BY AI.</p>
      <p>
        Tell TravelBuddy where you want to go, how you want to travel,
        and what matters to you. TravelBuddy turns your idea into a
        personalized itinerary using live travel data.
      </p>
      <p className="hero-proposition-origin">FROM IDEA TO ITINERARY.</p>
      <p className="hero-proposition-detail">
        TravelBuddy understands your request, gathers relevant live travel
        information, and builds a trip around your preferences.
      </p>
      <span>AI PLANNING · LIVE TRAVEL DATA · PERSONALIZED ITINERARIES</span>
    </div>

    <div className="hero-actions">
      <button
        type="button"
        className="primary-button hero-primary"
        onClick={onPlan}
      >
        PLAN YOUR TRIP
        <span aria-hidden="true">↗</span>
      </button>

      <a href="#journal" className="text-button">
        Explore the journal
        <span aria-hidden="true">↓</span>
      </a>
    </div>

    <div className="hero-note">
      <span>INTELLIGENT PLANNING</span>
      <span>LIVE TRAVEL DATA</span>
      <span>BUILT AROUND YOU</span>
    </div>
  </div>

  <div className="hero-visual">
    <div className="hero-image-frame">
      <img
        className="hero-image"
        src="https://images.unsplash.com/photo-1512343879784-a960bf40e7f2?auto=format&fit=crop&w=1800&q=90"
        alt="Coastline in Goa, India"
      />
    </div>

    <div className="hero-location">
      <div>
        <span className="hero-location-label">CURRENT EDIT</span>
        <strong>GOA, INDIA</strong>
      </div>

      <span className="hero-coordinates">
        15° N · 73° E
      </span>
    </div>

    <div className="hero-index">
      01
    </div>
  </div>
</section>

      <section className="intro-section">
        <div>
          <p className="eyebrow">TRAVEL, CURATED</p>
        </div>

        <div className="intro-text">
          <h2>
            Not every journey
            <br />
            needs a reason.
          </h2>

          <p>
            TravelBuddy combines human curiosity with intelligent
            planning. Start with a place, a feeling, a weekend or
            simply a question. We'll help turn it into somewhere
            you can actually go.
          </p>

          <button type="button" className="primary-button" onClick={onPlan}>
            PLAN YOUR TRIP <span aria-hidden="true">↗</span>
          </button>
        </div>
      </section>

      <section className="how-it-works-section" aria-labelledby="how-it-works-heading">
        <div className="how-it-works-heading">
          <p className="eyebrow">THE PRODUCT, SIMPLY</p>
          <h2 id="how-it-works-heading">HOW TRAVELBUDDY WORKS</h2>
        </div>

        <ol className="how-it-works-steps">
          <li>
            <span className="how-it-works-number">01</span>
            <h3>TELL US</h3>
            <p>Describe where you want to go and what kind of journey you have in mind.</p>
          </li>
          <li>
            <span className="how-it-works-number">02</span>
            <h3>WE UNDERSTAND</h3>
            <p>TravelBuddy interprets your request and combines it with relevant live travel data.</p>
          </li>
          <li>
            <span className="how-it-works-number">03</span>
            <h3>WE BUILD</h3>
            <p>Your preferences become a structured, personalized itinerary.</p>
          </li>
        </ol>

        <p className="how-it-works-flow">NATURAL LANGUAGE → AI PLANNING → LIVE DATA → ITINERARY</p>
      </section>

    <section id="journal" className="journal-section">
  <div className="journal-heading">
    <div>
      <p className="eyebrow">THE JOURNAL</p>

      <h2>
        Stories worth
        <br />
        <em>travelling for.</em>
      </h2>
    </div>

    <div className="journal-intro">
      <p>
        Places, perspectives and small reasons to leave
        the familiar behind.
      </p>

      <span>03 STORIES / 01 COLLECTION</span>
    </div>
  </div>

  <div className="journal-grid">
    {stories.map((story, index) => (
      <article
        key={story.title}
        className={`journal-story ${
          index === 0 ? "journal-story-featured" : ""
        }`}
      >
        <div className="journal-image-wrap">
          <img
            src={story.image}
            alt={story.title}
            className="journal-image"
            loading="lazy"
          />

          <span className="journal-image-index">
            0{index + 1}
          </span>
        </div>

        <div className="journal-story-meta">
          <span>{story.category}</span>
          <span>TRAVELBUDDY EDIT</span>
        </div>

        <h3>{story.title}</h3>

        <p>{story.description}</p>

        <button
          type="button"
          className="story-link"
          onClick={onPlan}
        >
          Explore the journey
          <span aria-hidden="true">→</span>
        </button>
      </article>
    ))}
  </div>
</section>
     <section id="destinations" className="destination-section">
  <div className="destination-heading">
    <div>
      <p className="eyebrow">PLACES TO BEGIN</p>

      <h2>
        Somewhere
        <br />
        <em>new, perhaps.</em>
      </h2>
    </div>

    <div className="destination-heading-copy">
      <p>
        A few places to spark an idea. Choose one,
        and TravelBuddy will take it from there.
      </p>

      <span>06 DESTINATIONS / INDIA + BEYOND</span>
    </div>
  </div>

  <div className="destination-editorial-grid">
    {destinations.map((destination, index) => (
      <button
        type="button"
        key={destination.name}
        className={`destination-editorial-card ${
          index === 0 ? "destination-featured" : ""
        }`}
        onClick={onPlan}
      >
        <div className="destination-image-wrap">
          <img
            src={destination.image}
            alt={`${destination.name}, ${destination.country}`}
            loading="lazy"
          />

          <span className="destination-image-shade" />

          <span className="destination-number">
            0{index + 1}
          </span>

          <span className="destination-arrow" aria-hidden="true">
            ↗
          </span>
        </div>

        <span className="destination-editorial-label">
          <small>{destination.country}</small>
          <strong>{destination.name}</strong>
        </span>
      </button>
    ))}
  </div>

  <div className="destination-footer">
    <span>WHERE WILL YOU GO NEXT?</span>

    <button type="button" className="primary-button destination-primary" onClick={onPlan}>
      PLAN YOUR TRIP
      <span aria-hidden="true">↗</span>
    </button>
  </div>
</section>

      <section className="closing-section">
        <div className="closing-image-wrap">
          <img
            src="https://images.unsplash.com/photo-1500534623283-312aade485b7?auto=format&fit=crop&w=1800&q=90"
            alt="Mountain landscape"
            loading="lazy"
          />
        </div>

        <div className="closing-copy">
          <p className="eyebrow">YOUR NEXT CHAPTER</p>

          <h2>
            The world is
            <br />
            waiting.
          </h2>

          <p>
            You don't need to know exactly where you're going.
            Start with an idea.
          </p>

          <button type="button" className="primary-button" onClick={onPlan}>
            BUILD MY ITINERARY
            <span aria-hidden="true">↗</span>
          </button>
        </div>
      </section>

      <footer className="site-footer">
        <div className="site-footer-main">
          <div className="footer-intro">
            <div className="footer-brand">TRAVELBUDDY</div>
            <p>AI-POWERED TRAVEL PLANNING<br />FROM IDEA TO ITINERARY.</p>
          </div>

          <nav className="footer-nav" aria-label="Footer navigation">
            <div>
              <p className="footer-heading">EXPLORE</p>
              <a href="#journal">JOURNAL</a>
              <a href="#destinations">DESTINATIONS</a>
              <button type="button" className="primary-button footer-plan" onClick={onPlan}>PLAN A TRIP</button>
            </div>
            <div>
              <p className="footer-heading">CONNECT</p>
              <a href="https://github.com/ankit8github" target="_blank" rel="noreferrer" aria-label="TravelBuddy on GitHub">GITHUB</a>
              <a href="https://www.linkedin.com/in/ankitkashyap01/" target="_blank" rel="noreferrer" aria-label="Ankit Kashyap on LinkedIn">LINKEDIN</a>
              <a href="mailto:ankit.kashyap0221@gmail.com" aria-label="Email Ankit Kashyap">EMAIL</a>
            </div>
          </nav>
        </div>

        <div className="site-footer-bottom">
          <span>© 2026 TRAVELBUDDY</span>
          <span>BUILT BY ANKIT KASHYAP</span>
        </div>
      </footer>

      <button
        type="button"
        className="floating-planner primary-button"
        onClick={onPlan}
        aria-label="Plan your trip"
      >
        <span>PLAN YOUR TRIP</span>
        <span>↗</span>
      </button>
    </div>
  );
}

function AuthScreen({
  onAuthenticated,
  onBack,
}: {
  onAuthenticated: (user: User) => void;
  onBack: () => void;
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
      const authenticatedUser =
        mode === "login"
          ? await login(email.trim(), password)
          : await register(email.trim(), password);

      onAuthenticated(authenticatedUser);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Authentication failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-page">
      <button type="button" className="auth-back" onClick={onBack}>
        ← Back to TravelBuddy
      </button>

      <div className="auth-layout">
        <div className="auth-image">
          <img
            src="https://images.unsplash.com/photo-1476514525535-07fb3b4ae5f1?auto=format&fit=crop&w=1200&q=90"
            alt="Mountain lake landscape"
          />

          <div className="auth-image-copy">
            <p>YOUR JOURNEY</p>
            <h1>Keep the places you discover.</h1>
          </div>
        </div>

        <div className="auth-form-panel">
          <p className="eyebrow">TRAVELBUDDY</p>

          <h2>
            {mode === "login"
              ? "Welcome back."
              : "Begin your journey."}
          </h2>

          <p className="auth-description">
            {mode === "login"
              ? "Continue planning the places that matter to you."
              : "Create an account when you're ready to save your journeys."}
          </p>

          <div className="auth-tabs">
            <button
              type="button"
              onClick={() => {
                setMode("login");
                setError(null);
              }}
              className={mode === "login" ? "active" : ""}
            >
              Sign in
            </button>

            <button
              type="button"
              onClick={() => {
                setMode("register");
                setError(null);
              }}
              className={mode === "register" ? "active" : ""}
            >
              Create account
            </button>
          </div>

          <form onSubmit={submit} className="auth-form">
            <label>
              Email
              <input
                type="email"
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                disabled={loading}
              />
            </label>

            <label>
              Password
              <input
                type="password"
                autoComplete={
                  mode === "login" ? "current-password" : "new-password"
                }
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={
                  mode === "register"
                    ? "At least 8 characters"
                    : "Your password"
                }
                disabled={loading}
              />
            </label>

            {error && <div className="auth-error">{error}</div>}

            <button
              type="submit"
              className="auth-submit"
              disabled={!email.trim() || !password || loading}
            >
              {loading
                ? "Please wait..."
                : mode === "login"
                  ? "Continue"
                  : "Create account"}
            </button>
          </form>

          <p className="auth-note">
            Google sign-in can be added next without changing this
            authentication architecture.
          </p>
        </div>
      </div>
    </div>
  );
}

function formatSessionLabel(session: ConversationSession): string {
  if (session.destination && session.duration_days) {
    return `${session.destination} · ${session.duration_days} days`;
  }

  if (session.destination) {
    return session.destination;
  }

  return "New conversation";
}

function PlannerApp({
  user,
  onLogout,
  onBackToHome,
}: {
  user: User;
  onLogout: () => void;
  onBackToHome: () => void;
}) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [sessions, setSessions] = useState<ConversationSession[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [selectedSessionId, setSelectedSessionId] = useState<string | null>(
    null,
  );

  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const loadSessionMessages = async (sessionId: string) => {
    try {
      const loadedMessages = await getSessionMessages(sessionId);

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

  const refreshSessions = async (
    userId: string,
    preferredSessionId?: string | null,
  ) => {
    setSessionsLoading(true);

    try {
      const loadedSessions = await getSessions();
      setSessions(loadedSessions);

      const storageKey = getSessionStorageKey(userId);
      const storedSessionId = localStorage.getItem(storageKey);

      const desiredSessionId =
        preferredSessionId ?? storedSessionId ?? null;

      const matchingSession = desiredSessionId
        ? loadedSessions.find((session) => session.id === desiredSessionId)
        : undefined;

      const nextSession = matchingSession ?? loadedSessions[0] ?? null;
      const nextSessionId = nextSession?.id ?? null;

      setSelectedSessionId(nextSessionId);

      if (nextSessionId) {
        localStorage.setItem(storageKey, nextSessionId);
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

  useEffect(() => {
    refreshSessions(user.id).catch((err) => {
      setError(
        err instanceof Error ? err.message : "Could not load your trips.",
      );
    });
  }, [user.id]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  const handleSessionChange = async (nextSessionId: string) => {
    if (loading) {
      return;
    }

    setSelectedSessionId(nextSessionId);

    localStorage.setItem(getSessionStorageKey(user.id), nextSessionId);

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

    setMessages((current) => [
      ...current,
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

      setSelectedSessionId(session_id);

      localStorage.setItem(
        getSessionStorageKey(user.id),
        session_id,
      );
      setMessages((current) => [
  ...current,
  {
    id: crypto.randomUUID(),
    role: "assistant",
    content: answer,
    timestamp: new Date(),
  },
]);

      await refreshSessions(user.id, session_id);
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Something went wrong.";

      if (/not authenticated/i.test(message)) {
        localStorage.removeItem(getSessionStorageKey(user.id));
        setError("Your login session has expired. Please sign in again.");
        onLogout();
      } else {
        setError(message);
      }
    } finally {
      setLoading(false);
      inputRef.current?.focus();
    }
  };

  const handleNewTrip = () => {
    if (loading) {
      return;
    }

    localStorage.removeItem(getSessionStorageKey(user.id));

    setSelectedSessionId(null);
    setMessages([]);
    setError(null);
    setInput("");

    inputRef.current?.focus();
  };

  const selectedSession = sessions.find(
    (session) => session.id === selectedSessionId,
  );

  return (
  <div className="planner-page">
    <header className="planner-header">
      <div className="planner-header-start">
        <button
          type="button"
          className="planner-back-button"
          onClick={onBackToHome}
        >
          <span aria-hidden="true">←</span>
          Back
        </button>

        <button
          type="button"
          className="planner-brand"
          onClick={onBackToHome}
        >
          <img
            className="planner-brand-logo"
            src="/travelbuddy-logo.png"
            alt="TRAVELBUDDY"
          />
        </button>
      </div>

      <div className="planner-header-center">
        <span className="planner-header-status">
          {selectedSession
            ? formatSessionLabel(selectedSession)
            : "New journey"}
        </span>
      </div>

      <div className="planner-header-actions">
        <button
          type="button"
          className="planner-header-button"
          onClick={handleNewTrip}
          disabled={loading}
        >
          <span>+</span>
          New trip
        </button>

        <button
          type="button"
          className="planner-header-button"
          onClick={onLogout}
        >
          Sign out
        </button>
      </div>
    </header>

    <main className="planner-workspace">
      <aside className="planner-sidebar">
        <div className="planner-sidebar-top">
          <p className="eyebrow">YOUR JOURNEYS</p>

          <button
            type="button"
            className="planner-new-trip"
            onClick={handleNewTrip}
            disabled={loading}
          >
            <span>+</span>
            Start a new trip
          </button>
        </div>

        <div className="planner-session-list">
          {sessionsLoading ? (
            <div className="planner-sidebar-loading">
              Loading journeys...
            </div>
          ) : sessions.length === 0 ? (
            <div className="planner-sidebar-empty">
              <span>No saved journeys yet.</span>
              <small>
                Your first trip will appear here automatically.
              </small>
            </div>
          ) : (
            sessions.map((session, index) => {
              const active = session.id === selectedSessionId;

              return (
                <button
                  type="button"
                  key={session.id}
                  className={`planner-session ${
                    active ? "active" : ""
                  }`}
                  onClick={() => handleSessionChange(session.id)}
                  disabled={loading}
                >
                  <span className="planner-session-index">
                    {String(index + 1).padStart(2, "0")}
                  </span>

                  <span className="planner-session-copy">
                    <strong>
                      {session.destination || "Untitled journey"}
                    </strong>

                    <small>
                      {session.duration_days
                        ? `${session.duration_days} days`
                        : "Conversation"}
                      {session.version
                        ? ` · v${session.version}`
                        : ""}
                    </small>
                  </span>

                  <span className="planner-session-arrow">
                    →
                  </span>
                </button>
              );
            })
          )}
        </div>

        <div className="planner-sidebar-footer">
          <span>TRAVELBUDDY</span>
          <small>INTELLIGENT TRAVEL PLANNING</small>
        </div>
      </aside>

      <section className="planner-canvas">
        <div className="planner-canvas-inner">
          <div className="planner-intro">
            <p className="eyebrow">YOUR JOURNEY</p>

            <h1>
              Where will you
              <br />
              <em>go next?</em>
            </h1>

            <p>
              Tell TravelBuddy what you're imagining.
              <br />
              We'll take it from there.
            </p>
          </div>

          {selectedSession && (
            <div className="planner-current-trip">
              <span className="planner-current-trip-label">
                CURRENT JOURNEY
              </span>

              <strong>
                {formatSessionLabel(selectedSession)}
              </strong>

              {selectedSession.version && (
                <span>
                  VERSION {selectedSession.version}
                </span>
              )}
            </div>
          )}

          <div className="planner-conversation">
            {messages.length === 0 && !loading && (
              <div className="planner-empty">
                <span className="planner-empty-mark">✦</span>

                <p>
                  {selectedSession
                    ? `Continue exploring ${formatSessionLabel(
                        selectedSession,
                      )}.`
                    : "Start with a destination, a feeling, or simply an idea."}
                </p>

                <div className="planner-suggestions">
                  <button
                    type="button"
                    onClick={() =>
                      setInput(
                        "Plan a relaxed 3-day trip to Goa.",
                      )
                    }
                  >
                    A relaxed Goa escape
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      setInput(
                        "Plan a 5-day cultural trip to Rajasthan.",
                      )
                    }
                  >
                    Rajasthan, slowly
                  </button>

                  <button
                    type="button"
                    onClick={() =>
                      setInput(
                        "Plan a 7-day trip to Japan.",
                      )
                    }
                  >
                    A week in Japan
                  </button>
                </div>
              </div>
            )}

            {messages.map((message) => (
              <article
                key={message.id}
                className={`planner-message ${
                  message.role === "user"
                    ? "planner-message-user"
                    : "planner-message-assistant"
                }`}
              >
                <div className="planner-message-meta">
                  <span>
                    {message.role === "user"
                      ? "YOU"
                      : "TRAVELBUDDY"}
                  </span>

                  <time>
                    {message.timestamp.toLocaleTimeString([], {
                      hour: "2-digit",
                      minute: "2-digit",
                    })}
                  </time>
                </div>

                <div className="planner-message-content">
                  {message.role === "assistant" ? (
                    <ReactMarkdown>
                      {message.content}
                    </ReactMarkdown>
                  ) : (
                    <p>{message.content}</p>
                  )}
                </div>
              </article>
            ))}

            {loading && (
              <div className="planner-thinking">
                <span className="planner-thinking-mark">✦</span>

                <div>
                  <span>TRAVELBUDDY</span>
                  <p>Shaping your journey...</p>
                </div>
              </div>
            )}

            {error && (
              <div className="planner-error">
                <span>Something needs your attention.</span>
                <p>{error}</p>
              </div>
            )}

            <div ref={bottomRef} />
          </div>

          <form
            onSubmit={handleSubmit}
            className="planner-composer"
          >
            <div className="planner-composer-label">
              <span>YOUR IDEA</span>
              <span>
                {input.length > 0
                  ? `${input.length} characters`
                  : "Press Enter to plan"}
              </span>
            </div>

            <div className="planner-composer-row">
              <textarea
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Tell me where you'd like to go..."
                rows={2}
                disabled={loading}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey
                  ) {
                    e.preventDefault();
                    e.currentTarget.form?.requestSubmit();
                  }
                }}
              />

              <button
                type="submit"
                disabled={!input.trim() || loading}
                aria-label="Send travel request"
              >
                <span>→</span>
              </button>
            </div>

            <div className="planner-composer-note">
              TravelBuddy uses live travel information and
              intelligent planning to shape your itinerary.
            </div>
          </form>
        </div>
      </section>
    </main>
  </div>
  );
}

function App() {
  const [view, setView] = useState<View>("home");
  const [user, setUser] = useState<User | null>(null);
  const [authChecking, setAuthChecking] = useState(true);
  const [showAuth, setShowAuth] = useState(false);

  useEffect(() => {
    getCurrentUser()
      .then((currentUser) => {
        setUser(currentUser);
      })
      .catch(() => {
        setUser(null);
      })
      .finally(() => {
        setAuthChecking(false);
      });
  }, []);

  useEffect(() => {
    const handlePopState = (event: PopStateEvent) => {
      setView(event.state?.travelBuddyView === "planner" && user ? "planner" : "home");
    };

    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, [user]);

  const openPlanner = () => {
    if (user) {
      window.history.pushState({ travelBuddyView: "planner" }, "");
      setView("planner");
    } else {
      setShowAuth(true);
    }
  };

  const openSignIn = () => {
    setShowAuth(true);
  };

  const handleLogout = async () => {
    try {
      await logout();
    } finally {
      setUser(null);
      setView("home");
    }
  };

  const handleBackToHome = () => {
    if (window.history.state?.travelBuddyView === "planner") {
      window.history.back();
    } else {
      setView("home");
    }
  };

  if (authChecking) {
    return (
      <div className="loading-page">
        <span>TRAVELBUDDY</span>
      </div>
    );
  }

  if (showAuth && !user) {
    return (
      <AuthScreen
        onBack={() => setShowAuth(false)}
        onAuthenticated={(authenticatedUser) => {
          setUser(authenticatedUser);
          setShowAuth(false);
          window.history.pushState({ travelBuddyView: "planner" }, "");
          setView("planner");
        }}
      />
    );
  }

  if (view === "planner" && user) {
    return (
      <PlannerApp
        user={user}
        onLogout={handleLogout}
        onBackToHome={handleBackToHome}
      />
    );
  }

  return (
    <>
      <Header
        user={user}
        onPlan={openPlanner}
        onSignIn={openSignIn}
        onLogout={handleLogout}
      />

      <HomePage onPlan={openPlanner} />
    </>
  );
}

export default App;
