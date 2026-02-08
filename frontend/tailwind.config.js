/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Core dark theme
        'oai-bg': '#060609',
        'oai-sidebar': '#0a0a0e',
        'oai-card': '#0f0f14',
        'oai-border': '#1a1a22',
        'oai-hover': '#14141c',
        'oai-text': '#ececec',
        'oai-text-secondary': '#8e8e8e',
        // Accent colors
        'oai-accent': '#d97706',
        'oai-accent-hover': '#b45309',
        'oai-purple': '#ab68ff',
        'oai-pink': '#ff7eb3',
        'oai-orange': '#ff9d5c',
        // Research lab accent colors
        'lab-blue': '#00d4ff',
        'lab-green': '#00ff88',
        'lab-purple': '#a855f7',
        'lab-amber': '#fbbf24',
      },
      fontFamily: {
        'sans': ['Inter', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        'mono': ['JetBrains Mono', 'Monaco', 'Andale Mono', 'Ubuntu Mono', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow': 'glow 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%': { boxShadow: '0 0 5px rgba(0, 212, 255, 0.3)' },
          '100%': { boxShadow: '0 0 20px rgba(0, 212, 255, 0.6)' },
        },
      },
    },
  },
  plugins: [],
}
