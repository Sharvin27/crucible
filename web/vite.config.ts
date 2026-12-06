import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API = process.env.CRUCIBLE_API ?? "http://localhost:8080";

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/api": API,
      "/healthz": API,
      "/ws": { target: API.replace("http", "ws"), ws: true },
    },
  },
});
