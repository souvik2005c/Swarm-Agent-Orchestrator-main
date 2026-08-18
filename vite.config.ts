import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

export default defineConfig({
  plugins: [vue()],
  server: {
    proxy: {
      '/api': 'https://swarm-agent-orchestrator-main.onrender.com'
    }
  },
  build: {
    outDir: 'dist'
  }
})
