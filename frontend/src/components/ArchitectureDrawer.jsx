import { useEffect, useRef } from 'react';
import { X, Layers, Database, Cpu, Globe, ShieldCheck, ExternalLink } from 'lucide-react';

const STACK_ROWS = [
  { layer: 'Frontend', detail: 'React 18 · Vite · Tailwind CSS · Recharts', note: 'Vercel Edge CDN' },
  { layer: 'API Server', detail: 'FastAPI · Uvicorn (single worker)', note: 'Render Free Web Service' },
  { layer: 'Orchestration', detail: 'LangGraph tool-routing agent graph', note: 'Multi-tool dispatch' },
  { layer: 'LLM Inference', detail: 'Groq Cloud · openai/gpt-oss-120b', note: '131K context window' },
  { layer: 'Vector Retrieval', detail: 'ChromaDB + remote/local BGE embeddings', note: 'Page-level chunk refs' },
  { layer: 'Structured Data', detail: 'SQLite (company_financials, segments, geo)', note: 'Read-only SELECT guard' },
  { layer: 'Market & News', detail: 'yfinance (US & NSE .NS) + Tavily REST', note: 'In-memory TTL caching' },
];

const EVAL_METRICS = [
  { metric: 'Faithfulness', score: '1.000', target: '≥0.85' },
  { metric: 'Context Precision', score: '1.000', target: '≥0.80' },
  { metric: 'Context Recall', score: '0.933', target: '≥0.80' },
  { metric: 'Answer Relevancy', score: '0.933', target: '≥0.85' },
];

export default function ArchitectureDrawer({ isOpen, onClose }) {
  const closeBtnRef = useRef(null);

  useEffect(() => {
    if (!isOpen) return;
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusTimer = setTimeout(() => closeBtnRef.current?.focus(), 60);

    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.body.style.overflow = prevOverflow;
      clearTimeout(focusTimer);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, onClose]);

  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        onClick={onClose}
        aria-hidden="true"
        className="fixed inset-0 bg-black/50 backdrop-blur-[2px] animate-fade-in"
      />

      <aside
        role="dialog"
        aria-modal="true"
        aria-labelledby="arch-drawer-title"
        className="relative w-full max-w-xl h-full bg-white dark:bg-zinc-950 border-l border-zinc-200 dark:border-zinc-800 shadow-surface-lg flex flex-col z-10 animate-slide-left"
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-zinc-200 dark:border-zinc-800">
          <div>
            <h2 id="arch-drawer-title" className="text-base font-semibold text-zinc-900 dark:text-zinc-100">
              System Architecture &amp; Limits
            </h2>
            <p className="text-xs text-zinc-500 dark:text-zinc-400 mt-0.5">
              Verified implementation details for this research workbench.
            </p>
          </div>
          <button
            ref={closeBtnRef}
            onClick={onClose}
            aria-label="Close architecture panel"
            className="w-10 h-10 flex items-center justify-center rounded-lg text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100 hover:bg-zinc-100 dark:hover:bg-zinc-900 tactile-btn"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto px-6 py-6 space-y-8 text-sm">
          {/* Request flow */}
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100 mb-3">
              <Layers className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
              <span>Request Flow</span>
            </div>
            <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-900/60 p-4 font-mono text-xs text-zinc-700 dark:text-zinc-300 leading-relaxed space-y-1">
              <div>Browser (React / Vite on Vercel)</div>
              <div className="text-zinc-400 pl-2">↓ HTTPS REST (/chat, /market/*, /research/*)</div>
              <div>FastAPI Backend (Render Free Tier)</div>
              <div className="text-zinc-400 pl-2">↓ LangGraph tool router (Groq gpt-oss-120b)</div>
              <div className="pl-4">├── yfinance quotes &amp; OHLCV (60s–120s cache)</div>
              <div className="pl-4">├── ChromaDB filing search (page citations)</div>
              <div className="pl-4">├── SQLite financial tables (read-only SELECT)</div>
              <div className="pl-4">└── Tavily news search (30m cache)</div>
            </div>
          </div>

          {/* Stack table */}
          <div>
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100 mb-3">
              <Cpu className="w-4 h-4 text-indigo-600 dark:text-indigo-400" />
              <span>Components &amp; Hosting</span>
            </div>
            <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 overflow-hidden">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-zinc-50 dark:bg-zinc-900/80 border-b border-zinc-200 dark:border-zinc-800 text-zinc-500 dark:text-zinc-400">
                    <th className="py-2.5 px-3 font-medium">Layer</th>
                    <th className="py-2.5 px-3 font-medium">Implementation</th>
                    <th className="py-2.5 px-3 font-medium">Runtime</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200/80 dark:divide-zinc-800/80">
                  {STACK_ROWS.map((row) => (
                    <tr key={row.layer} className="bg-white dark:bg-zinc-950">
                      <td className="py-2.5 px-3 font-medium text-zinc-900 dark:text-zinc-100 whitespace-nowrap">
                        {row.layer}
                      </td>
                      <td className="py-2.5 px-3 text-zinc-600 dark:text-zinc-300 font-mono text-[11px]">
                        {row.detail}
                      </td>
                      <td className="py-2.5 px-3 text-zinc-500 dark:text-zinc-400 whitespace-nowrap">
                        {row.note}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Evaluation snapshot */}
          <div>
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
                <ShieldCheck className="w-4 h-4 text-emerald-600 dark:text-emerald-400" />
                <span>RAG Evaluation Snapshot (5-Case Suite)</span>
              </div>
              <a
                href="https://github.com/ParthSharma-2/FinSight-AI/blob/main/evals/RAGAS_BENCHMARK_REPORT.md"
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-600 dark:text-indigo-400 hover:underline"
              >
                <span>Report</span>
                <ExternalLink className="w-3 h-3" />
              </a>
            </div>
            <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 overflow-hidden">
              <table className="w-full text-left border-collapse text-xs">
                <thead>
                  <tr className="bg-zinc-50 dark:bg-zinc-900/80 border-b border-zinc-200 dark:border-zinc-800 text-zinc-500 dark:text-zinc-400">
                    <th className="py-2 px-3 font-medium">Metric</th>
                    <th className="py-2 px-3 font-medium text-right">Score</th>
                    <th className="py-2 px-3 font-medium text-right">Target</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-200/80 dark:divide-zinc-800/80">
                  {EVAL_METRICS.map((row) => (
                    <tr key={row.metric} className="bg-white dark:bg-zinc-950">
                      <td className="py-2 px-3 text-zinc-800 dark:text-zinc-200">{row.metric}</td>
                      <td className="py-2 px-3 text-right font-mono font-semibold text-emerald-700 dark:text-emerald-400">
                        {row.score}
                      </td>
                      <td className="py-2 px-3 text-right font-mono text-zinc-500 dark:text-zinc-400">
                        {row.target}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="text-[11px] text-zinc-500 dark:text-zinc-400 mt-2 leading-relaxed">
              Harmonic composite score: <span className="font-mono font-medium text-zinc-800 dark:text-zinc-200">0.9654</span> on user-run heuristic RAGAS suite (Infosys FY24 filing &amp; negative-control queries).
            </p>
          </div>

          {/* Operational honesty */}
          <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/40 p-4 space-y-2">
            <div className="flex items-center gap-2 text-xs font-semibold text-zinc-900 dark:text-zinc-100">
              <Globe className="w-4 h-4 text-amber-600 dark:text-amber-400" />
              <span>Known Free-Tier Constraints</span>
            </div>
            <ul className="text-xs text-zinc-600 dark:text-zinc-400 space-y-1.5 list-disc pl-4 leading-relaxed">
              <li>Backend sleeps after 15 minutes of inactivity; first request after idle takes ~30–50 seconds to wake.</li>
              <li>Ephemeral disk resets newly uploaded PDFs on container restart; baseline Infosys FY24 seed data re-indexes automatically.</li>
              <li>Portfolio research project — market data is delayed via yfinance and does not constitute investment advice.</li>
            </ul>
          </div>
        </div>
      </aside>
    </div>
  );
}
