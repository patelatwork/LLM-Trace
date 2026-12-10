import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// `npm run build` writes into the Python package, so `pip install agenteval[ui]` ships the
// UI without needing Node. `npm run dev` proxies the API to a running `agenteval ui`.
export default defineConfig({
  plugins: [react()],
  build: { outDir: "../src/agenteval/web/static", emptyOutDir: true },
  server: { proxy: { "/api": "http://127.0.0.1:8765" } },
});
