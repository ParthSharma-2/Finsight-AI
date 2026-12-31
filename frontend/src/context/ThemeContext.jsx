import { createContext, useContext, useEffect, useRef, useState } from 'react';

const ThemeContext = createContext();

const SWEEP_DURATION_MS = 2400;

function applyThemeClass(nextTheme) {
  const root = document.documentElement;
  if (nextTheme === 'dark') {
    root.classList.add('dark');
    root.classList.remove('light');
  } else {
    root.classList.add('light');
    root.classList.remove('dark');
  }
}

export function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(() => {
    const saved = localStorage.getItem('finsight-theme');
    if (saved === 'light' || saved === 'dark') return saved;
    return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  });
  const [sweepDir, setSweepDir] = useState(null); // 'to-light' | 'to-dark' | null
  const isTransitioningRef = useRef(false);
  const sweepTimerRef = useRef(null);

  useEffect(() => {
    applyThemeClass(theme);
    localStorage.setItem('finsight-theme', theme);
  }, [theme]);

  useEffect(() => {
    return () => {
      if (sweepTimerRef.current) clearTimeout(sweepTimerRef.current);
    };
  }, []);

  const toggleTheme = () => {
    if (isTransitioningRef.current) return;

    const nextTheme = theme === 'dark' ? 'light' : 'dark';
    const dir = nextTheme === 'light' ? 'to-light' : 'to-dark';
    const prefersReduced =
      typeof window !== 'undefined' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReduced) {
      setTheme(nextTheme);
      return;
    }

    const root = document.documentElement;
    isTransitioningRef.current = true;
    root.dataset.themeTransition = dir;
    setSweepDir(dir);

    const cleanup = () => {
      delete root.dataset.themeTransition;
      setSweepDir(null);
      isTransitioningRef.current = false;
    };

    if (typeof document.startViewTransition === 'function') {
      const transition = document.startViewTransition(() => {
        // Apply DOM class synchronously inside callback so new snapshot captures immediately
        applyThemeClass(nextTheme);
        setTheme(nextTheme);
      });

      transition.finished.finally(() => {
        cleanup();
      });

      // Safety unlock in case a browser interrupts transition.finished
      sweepTimerRef.current = setTimeout(cleanup, SWEEP_DURATION_MS + 300);
    } else {
      // Fallback for browsers without View Transitions API
      setTheme(nextTheme);
      sweepTimerRef.current = setTimeout(cleanup, SWEEP_DURATION_MS);
    }
  };

  return (
    <ThemeContext.Provider value={{ theme, toggleTheme, isDark: theme === 'dark' }}>
      {children}
      {/* Subtle diagonal light/shadow wave graphic synced to the corner-to-corner reveal */}
      {sweepDir && (
        <div
          key={sweepDir}
          aria-hidden="true"
          className={`theme-sweep-wave ${
            sweepDir === 'to-light' ? 'theme-sweep-to-light' : 'theme-sweep-to-dark'
          }`}
        />
      )}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const context = useContext(ThemeContext);
  if (!context) {
    throw new Error('useTheme must be used within a ThemeProvider');
  }
  return context;
}
