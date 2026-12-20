import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In docker the API is reachable as http://api:8000; outside docker, localhost.
const target = process.env.API_PROXY_TARGET ?? "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { "/api": { target, changeOrigin: true } },
  },
});
