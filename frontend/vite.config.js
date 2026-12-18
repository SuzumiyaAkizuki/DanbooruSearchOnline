import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import path from 'node:path'

export default defineConfig({
  base: '/next/',
  plugins: [vue()],
  build: {
    outDir: path.resolve(__dirname, '../webui/static/app'),
    emptyOutDir: true,
    assetsDir: 'assets',
    sourcemap: false,
    target: 'es2020',
  },
  server: {
    port: 5173,
    proxy: {
      '/web-api': 'http://127.0.0.1:11111',
      '/api': 'http://127.0.0.1:11111',
    },
  },
})
