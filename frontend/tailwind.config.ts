import type { Config } from "tailwindcss";

export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#07111f",
        panel: "#0d1b2e",
        line: "#1b2d45",
        electric: "#3b82f6",
        mint: "#31d0aa",
        alert: "#fb7185",
      },
      boxShadow: {
        glow: "0 0 0 1px rgba(59,130,246,.22), 0 12px 45px rgba(20,90,180,.12)",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
} satisfies Config;
