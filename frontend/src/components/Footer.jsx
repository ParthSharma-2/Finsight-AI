import { Link } from 'react-router-dom';
import { Github, Linkedin, ExternalLink, Layers } from 'lucide-react';
import { useBackendStatus } from '../hooks/useBackendStatus';

export default function Footer({ onOpenArchitecture }) {
  const { status } = useBackendStatus();

  return (
    <footer className="border-t border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950 mt-auto">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-8">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-zinc-200/80 dark:border-zinc-800/80">
          {/* Brand + honest scope */}
          <div className="space-y-1.5 max-w-sm">
            <div className="flex items-center gap-2 font-semibold text-sm text-zinc-900 dark:text-zinc-100">
              <span className="w-6 h-6 rounded-md bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950 flex items-center justify-center font-mono text-[10px]">
                FS
              </span>
              <span>FinSight AI</span>
            </div>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 leading-relaxed">
              Equity research &amp; filing workbench for US and Indian NSE equities. Not financial advice.
            </p>
          </div>

          {/* Clean navigation links */}
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs font-medium text-zinc-600 dark:text-zinc-400">
            <Link to="/markets" className="hover:text-zinc-950 dark:hover:text-zinc-100 transition-colors">
              Markets
            </Link>
            <Link to="/research" className="hover:text-zinc-950 dark:hover:text-zinc-100 transition-colors">
              Research
            </Link>
            <Link to="/terminal" className="hover:text-zinc-950 dark:hover:text-zinc-100 transition-colors">
              Terminal
            </Link>
            <button
              onClick={onOpenArchitecture}
              className="inline-flex items-center gap-1.5 text-zinc-700 dark:text-zinc-300 hover:text-indigo-600 dark:hover:text-indigo-400 transition-colors rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              <Layers className="w-3.5 h-3.5" />
              <span>Architecture</span>
            </button>
            <span className="inline-flex items-center gap-1.5 text-[11px] font-mono text-zinc-500 dark:text-zinc-400">
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  status === 'online'
                    ? 'bg-emerald-500'
                    : status === 'offline'
                    ? 'bg-amber-500'
                    : 'bg-zinc-400'
                }`}
              />
              <span>{status === 'online' ? 'API reachable' : status === 'offline' ? 'API waking' : 'Checking API'}</span>
            </span>
          </div>
        </div>

        {/* Bottom attribution */}
        <div className="pt-5 flex flex-col sm:flex-row items-center justify-between gap-3 text-xs text-zinc-500 dark:text-zinc-400">
          <div className="flex flex-wrap items-center gap-3">
            <span>
              Built by{' '}
              <span className="font-semibold text-zinc-900 dark:text-zinc-100">
                Parth Sharma
              </span>
            </span>
            <span aria-hidden="true" className="text-zinc-300 dark:text-zinc-700">
              ·
            </span>
            <a
              href="https://www.linkedin.com/in/parth-sharma-work/"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-zinc-700 dark:text-zinc-300 hover:text-indigo-600 dark:hover:text-indigo-400 font-medium transition-colors"
            >
              <Linkedin className="w-3.5 h-3.5" />
              <span>LinkedIn</span>
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
            <span aria-hidden="true" className="text-zinc-300 dark:text-zinc-700">
              ·
            </span>
            <a
              href="https://github.com/ParthSharma-2"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1.5 text-zinc-700 dark:text-zinc-300 hover:text-indigo-600 dark:hover:text-indigo-400 font-medium transition-colors"
            >
              <Github className="w-3.5 h-3.5" />
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 opacity-60" />
            </a>
          </div>

          <div className="text-[11px] text-zinc-500 dark:text-zinc-400">
            © {new Date().getFullYear()} FinSight AI
          </div>
        </div>
      </div>
    </footer>
  );
}
