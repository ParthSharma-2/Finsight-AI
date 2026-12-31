import { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Sun, Moon, TerminalSquare, Menu, X } from 'lucide-react';
import { useBackendStatus } from '../hooks/useBackendStatus';
import { useTheme } from '../context/ThemeContext';

const NAV_ITEMS = [
  { label: 'Overview', path: '/' },
  { label: 'Markets', path: '/markets' },
  { label: 'Research', path: '/research' },
  { label: 'Terminal', path: '/terminal' },
];

export default function Nav({ onToggleCopilot }) {
  const location = useLocation();
  const { status } = useBackendStatus();
  const { toggleTheme, isDark } = useTheme();
  const [mobileOpen, setMobileOpen] = useState(false);

  // Global Cmd/Ctrl+K shortcut for Copilot drawer
  useEffect(() => {
    const handleKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        onToggleCopilot?.();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onToggleCopilot]);

  const statusMeta =
    status === 'online'
      ? {
          label: 'API Live',
          title: 'Backend health check passed',
          dot: 'bg-emerald-500',
          classes:
            'bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25',
        }
      : status === 'offline'
      ? {
          label: 'Waking API',
          title: 'Free-tier backend may be spinning up (~30–50s)',
          dot: 'bg-amber-500',
          classes:
            'bg-amber-500/10 text-amber-800 dark:text-amber-300 border-amber-500/25',
        }
      : {
          label: 'Checking',
          title: 'Checking backend health',
          dot: 'bg-zinc-400',
          classes:
            'bg-zinc-500/10 text-zinc-700 dark:text-zinc-300 border-zinc-500/20',
        };

  return (
    <header className="fixed top-0 left-0 right-0 z-40 h-14 border-b border-zinc-200 dark:border-zinc-800 bg-white/95 dark:bg-zinc-950/95 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-full flex items-center justify-between gap-4">
        {/* Left: Brand */}
        <Link
          to="/"
          className="flex items-center gap-2.5 shrink-0 whitespace-nowrap rounded-lg py-1 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
        >
          <span className="w-7 h-7 rounded-md bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950 flex items-center justify-center font-mono font-semibold text-xs">
            FS
          </span>
          <span className="font-semibold tracking-tight text-sm text-zinc-900 dark:text-zinc-100">
            FinSight
          </span>
        </Link>

        {/* Center: Primary Route Links */}
        <nav
          aria-label="Primary"
          className="hidden md:flex items-center gap-1.5"
        >
          {NAV_ITEMS.map((item) => {
            const active = location.pathname === item.path;
            return (
              <Link
                key={item.path}
                to={item.path}
                className={`px-3.5 py-2 rounded-lg text-[13px] font-medium whitespace-nowrap tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  active
                    ? 'bg-zinc-100 dark:bg-zinc-800/90 text-zinc-950 dark:text-white'
                    : 'text-zinc-600 dark:text-zinc-400 hover:text-zinc-950 dark:hover:text-zinc-100 hover:bg-zinc-100/70 dark:hover:bg-zinc-900'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* Right: Utility Cluster with clear separator */}
        <div className="flex items-center gap-2 shrink-0">
          <div
            title={statusMeta.title}
            className={`hidden lg:inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1 rounded-full border whitespace-nowrap ${statusMeta.classes}`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${statusMeta.dot}`} />
            <span>{statusMeta.label}</span>
          </div>

          <span
            aria-hidden="true"
            className="hidden lg:block w-px h-5 bg-zinc-200 dark:bg-zinc-800 mx-0.5"
          />

          <button
            onClick={toggleTheme}
            aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
            className="w-9 h-9 flex items-center justify-center rounded-lg text-zinc-600 dark:text-zinc-400 hover:text-zinc-950 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 border border-transparent hover:border-zinc-200 dark:hover:border-zinc-800 tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            {isDark ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-zinc-700" />}
          </button>

          <button
            onClick={onToggleCopilot}
            aria-label="Open Copilot drawer (Command K)"
            className="inline-flex items-center gap-2 h-9 px-3.5 rounded-lg bg-zinc-900 dark:bg-zinc-100 hover:bg-zinc-800 dark:hover:bg-white text-white dark:text-zinc-950 text-xs font-semibold whitespace-nowrap tactile-btn shadow-surface-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:ring-offset-white dark:focus-visible:ring-offset-zinc-950"
          >
            <TerminalSquare className="w-3.5 h-3.5" />
            <span>Copilot</span>
            <kbd className="hidden sm:inline-block px-1.5 py-0.5 text-[10px] font-mono rounded bg-zinc-700 dark:bg-zinc-200 text-zinc-200 dark:text-zinc-700 leading-none">
              ⌘K
            </kbd>
          </button>

          <button
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            className="md:hidden w-9 h-9 flex items-center justify-center rounded-lg text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-900 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Navigation */}
      {mobileOpen && (
        <div className="md:hidden border-t border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 px-4 py-3 space-y-1 shadow-surface-md">
          {NAV_ITEMS.map((item) => {
            const active = location.pathname === item.path;
            return (
              <Link
                key={item.path}
                to={item.path}
                onClick={() => setMobileOpen(false)}
                className={`block px-3 py-2.5 rounded-lg text-sm font-medium ${
                  active
                    ? 'bg-zinc-100 dark:bg-zinc-900 text-zinc-950 dark:text-white'
                    : 'text-zinc-600 dark:text-zinc-400 hover:bg-zinc-100 dark:hover:bg-zinc-900'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
          <div className="pt-2 mt-2 border-t border-zinc-200 dark:border-zinc-800 flex items-center justify-between px-3 py-1">
            <span className="text-xs text-zinc-500 dark:text-zinc-400">Backend status</span>
            <span
              className={`inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full border ${statusMeta.classes}`}
            >
              <span className={`w-1.5 h-1.5 rounded-full ${statusMeta.dot}`} />
              <span>{statusMeta.label}</span>
            </span>
          </div>
        </div>
      )}
    </header>
  );
}
