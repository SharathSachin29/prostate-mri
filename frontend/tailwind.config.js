/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        medical: {
          bg: "#090d16",
          surface: "#0f1623",
          panel: "#151f30",
          border: "#223049",
          cyan: "#06b6d4",
          teal: "#14b8a6",
        },
      },
    },
  },
  plugins: [],
};
