import { useState, useEffect } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Sun, Moon, TerminalSquare, Menu, X } from 'lucide-react';
import { useBackendStatus } from '../hooks/useBackendStatus';
import { useTheme } from '../context/ThemeContext';
import BrandMark from './BrandMark';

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
          textColor: 'text-[var(--green)]',
        }
      : status === 'offline'
      ? {
          label: 'Waking API',
          title: 'Free-tier backend may be spinning up (~30–50s)',
          dot: 'bg-amber-500',
          textColor: 'text-[var(--amber)]',
        }
      : {
          label: 'Checking',
          title: 'Checking backend health',
          dot: 'bg-zinc-400',
          textColor: 'text-[var(--text-muted)]',
        };

  return (
    <header className="fixed top-0 left-0 right-0 z-40 h-14 border-b border-[var(--border)] bg-[var(--surface)]/95 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 h-full flex items-center justify-between gap-4">
        {/* Left: Clean geometric BrandMark + crisp wordmark */}
        <Link
          to="/"
          className="flex items-center gap-2 shrink-0 whitespace-nowrap rounded-md py-1 text-[var(--text)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
        >
          <BrandMark size={22} className="text-[var(--text)] shrink-0" />
          <span className="font-semibold tracking-[-0.03em] text-[15px] leading-none">
            FinSight
          </span>
        </Link>

        {/* Center: Primary Route Links */}
        <nav aria-label="Primary" className="hidden md:flex items-center gap-1">
          {NAV_ITEMS.map((item) => {
            const active = location.pathname === item.path;
            return (
              <Link
                key={item.path}
                to={item.path}
                className={`px-3 py-1.5 rounded-md text-[13px] font-medium whitespace-nowrap tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  active
                    ? 'bg-[var(--panel)] text-[var(--text)]'
                    : 'text-[var(--text-dim)] hover:text-[var(--text)] hover:bg-[var(--panel)]/60'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>

        {/* Right: Utility Cluster */}
        <div className="flex items-center gap-2 shrink-0">
          <div
            title={statusMeta.title}
            className={`hidden lg:inline-flex items-center gap-1.5 text-[11px] font-medium px-2.5 py-1 rounded-full border border-[var(--border)] bg-[var(--bg)]/60 whitespace-nowrap ${statusMeta.textColor}`}
          >
            <span className={`w-1.5 h-1.5 rounded-full ${statusMeta.dot}`} />
            <span>{statusMeta.label}</span>
          </div>

          <span
            aria-hidden="true"
            className="hidden lg:block w-px h-4 bg-[var(--border)] mx-0.5"
          />

          <button
            onClick={toggleTheme}
            aria-label={isDark ? 'Switch to warm light theme' : 'Switch to dark theme'}
            title={isDark ? 'Switch to warm light theme' : 'Switch to dark theme'}
            className="w-9 h-9 flex items-center justify-center rounded-md text-[var(--text-dim)] hover:text-[var(--text)] hover:bg-[var(--panel)] border border-transparent hover:border-[var(--border)] tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          >
            {isDark ? (
              <Sun className="w-4 h-4 text-amber-400" />
            ) : (
              <Moon className="w-4 h-4 text-[var(--accent)]" />
            )}
          </button>

          <button
            onClick={onToggleCopilot}
            aria-label="Open Copilot drawer (Command K)"
            className="inline-flex items-center gap-2 h-9 px-3.5 rounded-md bg-[var(--text)] text-[var(--bg)] hover:opacity-90 text-xs font-semibold whitespace-nowrap tactile-btn shadow-surface-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--surface)]"
          >
            <TerminalSquare className="w-3.5 h-3.5" />
            <span>Copilot</span>
            <kbd className="hidden sm:inline-block px-1.5 py-0.5 text-[10px] font-mono rounded border border-current/20 opacity-80 leading-none">
              ⌘K
            </kbd>
          </button>

          <button
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            className="md:hidden w-9 h-9 flex items-center justify-center rounded-md text-[var(--text-dim)] hover:text-[var(--text)] hover:bg-[var(--panel)] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
          >
            {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
          </button>
        </div>
      </div>

      {/* Mobile Navigation */}
      {mobileOpen && (
        <div className="md:hidden border-t border-[var(--border)] bg-[var(--surface)] px-4 py-3 space-y-1 shadow-surface-md">
          {NAV_ITEMS.map((item) => {
            const active = location.pathname === item.path;
            return (
              <Link
                key={item.path}
                to={item.path}
                onClick={() => setMobileOpen(false)}
                className={`block px-3 py-2.5 rounded-md text-sm font-medium ${
                  active
                    ? 'bg-[var(--panel)] text-[var(--text)]'
                    : 'text-[var(--text-dim)] hover:bg-[var(--panel)]/60 hover:text-[var(--text)]'
                }`}
              >
                {item.label}
              </Link>
            );
          })}
          <div className="pt-2 mt-2 border-t border-[var(--border)] flex items-center justify-between px-3 py-1">
            <span className="text-xs text-[var(--text-muted)]">Backend status</span>
            <span
              className={`inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full border border-[var(--border)] ${statusMeta.textColor}`}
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
