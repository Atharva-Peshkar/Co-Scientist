/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Anthropic-style dark theme colors
        'oai-bg': '#0d0d0d',
        'oai-sidebar': '#171717',
        'oai-card': '#1e1e1e',
        'oai-border': '#2d2d2d',
        'oai-hover': '#2a2a2a',
        'oai-text': '#ececec',
        'oai-text-secondary': '#8e8e8e',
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
        'sans': ['Söhne', 'ui-sans-serif', 'system-ui', '-apple-system', 'Segoe UI', 'Roboto', 'sans-serif'],
        'mono': ['Söhne Mono', 'Monaco', 'Andale Mono', 'Ubuntu Mono', 'monospace'],
      },
      animation: {
        'pulse-slow': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow': 'glow 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%': { boxShadow: '0 0 5px rgba(16, 163, 127, 0.5)' },
          '100%': { boxShadow: '0 0 20px rgba(16, 163, 127, 0.8)' },
        },
      },
    },
  },
  plugins: [],
}
