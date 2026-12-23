import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), tailwindcss()],
  base: '/rent-vs-buy-house-poor-calculator/',
  server: {
    port: 3002,
    host: '127.0.0.1',
  },
});
