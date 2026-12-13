import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import { loadEnv } from "vite";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  return {
    plugins: [react()],
    build: {
      rollupOptions: {
        output: {
          manualChunks(id) {
            if (!id.includes("node_modules")) return;
            if (id.includes("/recharts/")) return "charts";
            if (id.includes("/lucide-react/")) return "icons";
            if (id.includes("/@tanstack/")) return "query";
            if (id.includes("/react-dom/") || id.includes("/react/")) return "react-vendor";
          },
        },
      },
    },
    server: {
      host: "127.0.0.1",
      proxy: {
        "/api": {
          target: env.VITE_API_PROXY_TARGET || "http://127.0.0.1:8000",
          changeOrigin: true,
        },
      },
    },
    test: {
      environment: "jsdom",
      setupFiles: "./src/test/setup.ts",
      css: true,
    },
  };
});
