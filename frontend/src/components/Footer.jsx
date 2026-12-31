import { Link } from 'react-router-dom';
import { Github, Linkedin, ExternalLink, Layers } from 'lucide-react';
import { useBackendStatus } from '../hooks/useBackendStatus';
import BrandMark from './BrandMark';

export default function Footer({ onOpenArchitecture }) {
  const { status } = useBackendStatus();

  return (
    <footer className="border-t border-[var(--border)] bg-[var(--surface)] mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-[var(--border-subtle)]">
          <div className="space-y-1.5 max-w-sm">
            <div className="flex items-center gap-2 font-semibold text-sm tracking-[-0.025em] text-[var(--text)]">
              <BrandMark size={18} className="text-[var(--text)]" />
              <span>FinSight</span>
            </div>
            <p className="text-xs text-[var(--text-dim)] leading-relaxed">
              Equity research &amp; filing workbench for US and Indian NSE equities. Not financial advice.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs font-medium text-[var(--text-dim)]">
            <Link to="/markets" className="hover:text-[var(--text)] transition-colors">
              Markets
            </Link>
            <Link to="/research" className="hover:text-[var(--text)] transition-colors">
              Research
            </Link>
            <Link to="/terminal" className="hover:text-[var(--text)] transition-colors">
              Terminal
            </Link>
            <button
              onClick={onOpenArchitecture}
              className="inline-flex items-center gap-1.5 text-[var(--text)] hover:text-[var(--accent)] transition-colors rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Architecture</span>
            </button>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-[var(--text-muted)]">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  status === 'online'
                    ? 'bg-emerald-500'
                    : status === 'offline'
                    ? 'bg-amber-500'
                    : 'bg-zinc-400'
                }`}
              />
              <span>
                {status === 'online'
                  ? 'API reachable'
                  : status === 'offline'
                  ? 'API waking'
                  : 'Checking API'}
              </span>
            </span>
          </div>
        </div>

        <div className="pt-5 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-[var(--text-muted)]">
          <div className="flex flex-wrap items-center gap-3">
            <span>
              Built by{' '}
              <span className="font-semibold text-[var(--text)]">Parth Sharma</span>
            </span>
            <span aria-hidden="true" className="text-[var(--border)]">
              ·
            </span>
            <a
              href="https://www.linkedin.com/in/parth-sharma-work/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-[var(--text-dim)] hover:text-[var(--accent)] font-medium transition-colors"
            >
              <Linkedin className="w-3.5 h-3.5" />
              <span>LinkedIn</span>
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
            <span aria-hidden="true" className="text-[var(--border)]">
              ·
            </span>
            <a
              href="https://github.com/ParthSharma-2"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-[var(--text-dim)] hover:text-[var(--accent)] font-medium transition-colors"
            >
              <Github className="w-3.5 h-3.5" />
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
          </div>

          <div className="text-[11px] text-[var(--text-muted)]">
            © {new Date().getFullYear()} FinSight
          </div>
        </div>
      </div>
    </footer>
  );
}
