import { useState, useRef, useEffect } from 'react'
import ReactMarkdown from 'react-markdown'
import { sendQuery } from './api'

interface Message {
  id: string
  role: 'user' | 'assistant'
  content: string
  timestamp: Date
}

function App() {
  const [messages, setMessages] = useState<Message[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault()
    const trimmed = input.trim()
    if (!trimmed || loading) return

    setError(null)
    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: 'user',
      content: trimmed,
      timestamp: new Date(),
    }
    setMessages((m) => [...m, userMsg])
    setInput('')
    setLoading(true)

    try {
      const { answer } = await sendQuery(trimmed)
      const assistantMsg: Message = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: answer,
        timestamp: new Date(),
      }
      setMessages((m) => [...m, assistantMsg])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Something went wrong.')
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }

  return (
    <div className="min-h-screen flex flex-col bg-gradient-to-b from-slate-900 via-slate-800 to-slate-900">
      {/* Header */}
      <header className="flex-shrink-0 border-b border-slate-700/50 bg-slate-900/80 backdrop-blur-sm sticky top-0 z-10">
        <div className="max-w-3xl mx-auto px-4 sm:px-6 py-4">
          <h1 className="font-display font-bold text-2xl sm:text-3xl text-white tracking-tight">
            TravelBuddy
          </h1>
          <p className="text-sand-400 text-sm sm:text-base mt-0.5">
            Your AI Travel Planner
          </p>
        </div>
      </header>

      {/* Intro + Chat */}
      <main className="flex-1 flex flex-col max-w-3xl w-full mx-auto px-4 sm:px-6 py-6">
        {messages.length === 0 && !loading && (
          <p className="text-sand-400 text-center text-base sm:text-lg mb-4">
            How can I help you plan your trip? Tell me where you want to go.
          </p>
        )}

        <div className="flex-1 space-y-6 pb-4">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
            >
              <div
                className={`max-w-[90%] sm:max-w-[85%] rounded-2xl px-4 py-3 ${
                  msg.role === 'user'
                    ? 'bg-wander-600 text-white'
                    : 'bg-slate-700/60 text-sand-200 border border-slate-600/50'
                }`}
              >
                {msg.role === 'user' ? (
                  <p className="whitespace-pre-wrap break-words">{msg.content}</p>
                ) : (
                  <div className="chat-markdown prose prose-invert max-w-none">
                    <ReactMarkdown>{msg.content}</ReactMarkdown>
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
                <span className="ml-1 text-sm">Planning your trip…</span>
              </div>
            </div>
          )}
        </div>

        {error && (
          <div className="rounded-xl bg-red-900/30 border border-red-500/50 text-red-200 px-4 py-3 text-sm mb-4">
            {error}
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex-shrink-0">
          <div className="flex gap-2 items-end rounded-2xl bg-slate-800/80 border border-slate-600/50 p-2 focus-within:ring-2 focus-within:ring-wander-500/50 focus-within:border-wander-500/50 transition-all">
            <textarea
              ref={inputRef}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  handleSubmit(e)
                }
              }}
              placeholder="e.g. Plan a trip to Goa for 5 days"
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
  )
}

export default App
