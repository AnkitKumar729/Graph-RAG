import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Backend URL for the dev-server proxy. Locally the API runs on :8000;
// docker-compose sets VITE_API_TARGET=http://backend:8000.
const apiTarget = process.env.VITE_API_TARGET || 'http://localhost:8000'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      // cytoscape is large; keep it in its own cacheable chunk
      output: { manualChunks: { cytoscape: ['cytoscape'] } }
    }
  },
  server: {
    port: 3000,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: true
      }
    }
  }
})
