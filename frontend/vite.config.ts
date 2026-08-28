import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Note: the frontend calls the backend directly via VITE_API_URL (see
// src/api.ts), not through a dev-server proxy - a proxy config used to live
// here but was never actually used (api.ts never requests a /api-prefixed
// path), so it was removed rather than left as dead/misleading config.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 3000,
  },
})
