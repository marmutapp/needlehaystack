/** @type {import('tailwindcss').Config} */
export default {
  content: ['./src/**/*.{html,js,svelte,ts}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        navy: {
          900: '#1a1f36',
          800: '#252b48',
          700: '#2d3561',
        },
        accent: '#4361ee',
        success: '#2dc653',
        danger: '#e63946',
        warning: '#f4a261',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
    },
  },
  plugins: [],
};
