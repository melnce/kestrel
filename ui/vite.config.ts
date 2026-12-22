import { defineConfig } from "vite";

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "credentialless",
};

export default defineConfig({
  assetsInclude: ["**/*.wasm"],
  worker: {
    format: "es",
  },
  server: {
    port: 5173,
    host: "127.0.0.1",
    headers: isolationHeaders,
  },
  preview: {
    port: 4173,
    host: "127.0.0.1",
    headers: isolationHeaders,
  },
  build: {
    target: "es2022",
  },
});
