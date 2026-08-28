import { Component, type ErrorInfo, type ReactNode } from 'react'

interface Props {
  children: ReactNode
}

interface State {
  error: Error | null
}

/**
 * Catches render-time exceptions anywhere below it in the tree.
 *
 * Without this, an uncaught error during render (e.g. passing a
 * non-string value into react-markdown) unmounts the entire React tree
 * and leaves a blank white page with no indication of what happened.
 * With it, the user sees a readable message instead of a blank screen,
 * and the real error is still logged to the console for debugging.
 */
export class ErrorBoundary extends Component<Props, State> {
  state: State = { error: null }

  static getDerivedStateFromError(error: Error): State {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('TravelBuddy crashed while rendering:', error, info.componentStack)
  }

  render() {
    if (this.state.error) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-slate-900 text-sand-200 px-6">
          <div className="max-w-md text-center space-y-3">
            <h1 className="text-xl font-semibold text-white">Something went wrong</h1>
            <p className="text-sm text-sand-400">
              {this.state.error.message || 'The app hit an unexpected error while rendering.'}
            </p>
            <button
              className="mt-2 px-4 py-2 rounded-xl bg-wander-500 hover:bg-wander-400 text-white text-sm font-medium"
              onClick={() => this.setState({ error: null })}
            >
              Try again
            </button>
          </div>
        </div>
      )
    }
    return this.props.children
  }
}
