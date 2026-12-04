import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    proxy: { '/api': process.env.DROP_RAG_API ?? 'http://127.0.0.1:8501' },
  },
});
