import { useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  ArrowUpRight,
  ArrowDownRight,
  FileText,
  ChevronRight,
  TerminalSquare,
  Layers,
} from 'lucide-react';
import FinancialNewsSection from '../components/FinancialNewsSection';
import { useBackendStatus } from '../hooks/useBackendStatus';

const CITATION_CHUNKS = [
  {
    id: 'p271',
    ref: 'p. 271',
    section: 'Consolidated Statement of Profit and Loss',
    source: 'Infosys_Integrated_Annual_Report_2023_24.pdf',
    score: '0.94',
    excerpt:
      'For the year ended March 31, 2024: Revenue from operations ₹1,53,670 crore. Other income, net ₹4,711 crore. Total income ₹1,58,381 crore. Net profit for the year ₹26,248 crore. Basic EPS ₹63.07. Operating margin 20.1%.',
  },
  {
    id: 'p0',
    ref: 'p. 0',
    section: 'FY2024 Financial Overview',
    source: 'Infosys_Integrated_Annual_Report_2023_24.pdf',
    score: '0.89',
    excerpt:
      'Revenue from operations for FY2024 reached ₹153,670 crore compared to ₹146,767 crore in FY2023 (+4.70% YoY) and ₹121,641 crore in FY2022. Total income stood at ₹158,381 crore.',
  },
  {
    id: 'p337',
    ref: 'p. 337',
    section: 'Segment & Geography Mix',
    source: 'Infosys_Integrated_Annual_Report_2023_24.pdf',
    score: '0.86',
    excerpt:
      'By segment (INR Cr): Financial Services 33,560 (+4.2%) · Manufacturing 18,940 (+9.2%) · Retail 18,820 (+5.1%) · Communication 18,440 (−2.1%). North America contributed ₹92,411 crore; Europe ₹42,267 crore.',
  },
];

// Real audited figures seeded in backend/src/tools/sql_tool.py
const PEER_SNAPSHOT = [
  {
    ticker: 'TCS.NS',
    name: 'TCS',
    rev: '240,893',
    margin: '24.1%',
    yoy: '+6.8%',
    up: true,
  },
  {
    ticker: 'INFY.NS',
    name: 'Infosys',
    rev: '153,670',
    margin: '20.1%',
    yoy: '+4.7%',
    up: true,
  },
  {
    ticker: 'WIPRO.NS',
    name: 'Wipro',
    rev: '89,829',
    margin: '16.5%',
    yoy: '−0.7%',
    up: false,
  },
];

export default function Home({ onOpenCopilot, onOpenArchitecture, onAnalyzeStory }) {
  const { status } = useBackendStatus();
  const [activeChunkId, setActiveChunkId] = useState('p271');
  const activeChunk =
    CITATION_CHUNKS.find((c) => c.id === activeChunkId) || CITATION_CHUNKS[0];

  const isOnline = status === 'online';

  return (
    <div className="min-h-[calc(100vh-3.5rem)]">
      {/* Hero: Asymmetric left narrative + right interactive Citation Inspector */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 pt-12 pb-16 lg:pt-16 lg:pb-20">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-start">
          {/* Left column */}
          <div className="lg:col-span-5 pt-2 lg:pt-8 space-y-6">
            <h1 className="text-4xl sm:text-5xl font-bold tracking-[-0.03em] text-zinc-950 dark:text-white leading-[1.08]">
              Grounded equity &amp; filing workbench
            </h1>

            <p className="text-base text-zinc-600 dark:text-zinc-400 leading-relaxed max-w-md">
              Compare US and Indian NSE tickers, inspect page-cited 10-K and annual report chunks, and run read-only SQL over structured financial tables.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to="/markets"
                className="inline-flex items-center justify-center gap-2 h-11 px-5 rounded-lg bg-zinc-900 dark:bg-zinc-100 hover:bg-zinc-800 dark:hover:bg-white text-white dark:text-zinc-950 text-sm font-semibold tactile-btn shadow-surface-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 focus-visible:ring-offset-2 focus-visible:ring-offset-zinc-50 dark:focus-visible:ring-offset-zinc-950"
              >
                <span>Open Markets</span>
                <ArrowRight className="w-4 h-4" />
              </Link>

              <Link
                to="/research"
                className="inline-flex items-center justify-center gap-1.5 h-11 px-4 rounded-lg border border-zinc-300 dark:border-zinc-700 text-zinc-800 dark:text-zinc-200 hover:bg-zinc-100 dark:hover:bg-zinc-900 text-sm font-medium tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <span>Open Research</span>
                <ChevronRight className="w-4 h-4 text-zinc-500" />
              </Link>
            </div>

            <div className="pt-4 border-t border-zinc-200 dark:border-zinc-800/90 flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-zinc-500 dark:text-zinc-400">
              <span>
                {isOnline
                  ? 'Live backend connected'
                  : 'Free-tier API sleeps after 15m idle (~30–50s wake)'}
              </span>
              <button
                onClick={onOpenArchitecture}
                className="inline-flex items-center gap-1 font-medium text-indigo-600 dark:text-indigo-400 hover:underline rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Inspect architecture</span>
              </button>
            </div>
          </div>

          {/* Right column: Interactive Citation Inspector (seeded FY24 data) */}
          <div className="lg:col-span-7">
            <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-900 shadow-surface-md overflow-hidden">
              {/* Inspector Header */}
              <div className="px-4 sm:px-5 py-3 border-b border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950/70 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <FileText className="w-4 h-4 text-zinc-500 dark:text-zinc-400 shrink-0" />
                  <span className="font-mono text-xs font-medium text-zinc-800 dark:text-zinc-200 truncate">
                    INFY.NS · FY24 Annual Report
                  </span>
                </div>
                <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full border border-zinc-300 dark:border-zinc-700 bg-white dark:bg-zinc-900 text-zinc-700 dark:text-zinc-300">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      isOnline ? 'bg-emerald-500' : 'bg-amber-500'
                    }`}
                  />
                  <span>Sampled · Seeded Filing</span>
                </span>
              </div>

              {/* Sample query row */}
              <div className="px-4 sm:px-5 py-3 border-b border-zinc-200/80 dark:border-zinc-800/80 flex items-center justify-between gap-3">
                <p className="text-xs text-zinc-600 dark:text-zinc-400">
                  <span className="font-medium text-zinc-900 dark:text-zinc-100 mr-1.5">
                    Query:
                  </span>
                  “Infosys FY24 revenue, operating margin, and consolidated P&amp;L citation.”
                </p>
                <button
                  onClick={onOpenCopilot}
                  className="shrink-0 inline-flex items-center gap-1 text-xs font-medium text-indigo-600 dark:text-indigo-400 hover:underline whitespace-nowrap"
                >
                  <span>Run live</span>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </button>
              </div>

              {/* Tabular metric cells */}
              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-zinc-200/80 dark:border-zinc-800/80 text-zinc-500 dark:text-zinc-400">
                      <th className="py-2.5 px-4 sm:px-5 font-medium">Metric</th>
                      <th className="py-2.5 px-3 font-medium text-right">FY24 Value</th>
                      <th className="py-2.5 px-3 font-medium text-right">Change</th>
                      <th className="py-2.5 px-4 sm:px-5 font-medium text-right">Source</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-200/70 dark:divide-zinc-800/70">
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-zinc-800 dark:text-zinc-200">
                        Revenue from operations
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-zinc-950 dark:text-zinc-100">
                        ₹153,670 Cr
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-emerald-700 dark:text-emerald-400">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowUpRight className="w-3 h-3" />
                          +4.7%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p0')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p0'
                              ? 'border-indigo-500 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300'
                              : 'border-zinc-200 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300 hover:border-indigo-500/50'
                          }`}
                        >
                          p. 0
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-zinc-800 dark:text-zinc-200">
                        Total income
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-zinc-950 dark:text-zinc-100">
                        ₹158,381 Cr
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num text-zinc-500 dark:text-zinc-400">
                        Incl. other
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p271')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p271'
                              ? 'border-indigo-500 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300'
                              : 'border-zinc-200 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300 hover:border-indigo-500/50'
                          }`}
                        >
                          p. 271
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-zinc-800 dark:text-zinc-200">
                        Operating margin
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-zinc-950 dark:text-zinc-100">
                        20.1%
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-rose-700 dark:text-rose-400">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowDownRight className="w-3 h-3" />
                          −0.9 pp
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p271')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p271'
                              ? 'border-indigo-500 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300'
                              : 'border-zinc-200 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300 hover:border-indigo-500/50'
                          }`}
                        >
                          p. 271
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-zinc-800 dark:text-zinc-200">
                        Largest segment (Fin. Svcs)
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-zinc-950 dark:text-zinc-100">
                        ₹33,560 Cr
                      </td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-emerald-700 dark:text-emerald-400">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowUpRight className="w-3 h-3" />
                          +4.2%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p337')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p337'
                              ? 'border-indigo-500 bg-indigo-500/10 text-indigo-700 dark:text-indigo-300'
                              : 'border-zinc-200 dark:border-zinc-700 text-zinc-600 dark:text-zinc-300 hover:border-indigo-500/50'
                          }`}
                        >
                          p. 337
                        </button>
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>

              {/* Clickable Source Chunk Drawer */}
              <div className="border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950/70 p-4 sm:p-5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                      [{activeChunk.ref}]
                    </span>
                    <span className="font-medium text-zinc-900 dark:text-zinc-100 truncate">
                      {activeChunk.section}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                      cos sim {activeChunk.score}
                    </span>
                    <div className="flex items-center gap-1">
                      {CITATION_CHUNKS.map((c) => (
                        <button
                          key={c.id}
                          onClick={() => setActiveChunkId(c.id)}
                          className={`px-2 py-0.5 rounded text-[11px] font-mono tactile-btn ${
                            c.id === activeChunkId
                              ? 'bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950'
                              : 'text-zinc-500 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100'
                          }`}
                        >
                          {c.ref}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                <p className="text-xs font-mono text-zinc-700 dark:text-zinc-300 leading-relaxed">
                  {activeChunk.excerpt}
                </p>
                <div className="text-[11px] text-zinc-500 dark:text-zinc-400 flex flex-wrap items-center justify-between gap-2">
                  <span>Source: {activeChunk.source}</span>
                  <span>As-of: Audited FY2024 filing (static preview)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Three Differentiated Workflows (distinct visual affordances, no symmetric icon cards) */}
      <section className="border-t border-zinc-200 dark:border-zinc-800 bg-white dark:bg-zinc-950/60">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 divide-y divide-zinc-200 dark:divide-zinc-800">
          {/* Workflow 1: Markets — Compact peer comparison strip */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-4 space-y-3">
              <h2 className="text-xl font-semibold tracking-tight text-zinc-950 dark:text-white">
                US &amp; NSE equity comparison
              </h2>
              <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                Fetch delayed quotes, historical OHLCV ranges, and side-by-side fundamentals from yfinance across US and Indian tickers.
              </p>
              <Link
                to="/markets"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600 dark:text-indigo-400 hover:underline pt-1"
              >
                <span>Open Markets</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
            <div className="lg:col-span-8">
              <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/60 overflow-hidden">
                <div className="px-4 py-2 border-b border-zinc-200 dark:border-zinc-800 flex items-center justify-between text-[11px] text-zinc-500 dark:text-zinc-400">
                  <span className="font-medium">Indian IT Peers — FY24 Audited Comparison</span>
                  <span className="font-mono">INR Crore · SQL Seed</span>
                </div>
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-zinc-200/80 dark:border-zinc-800/80 text-zinc-500 dark:text-zinc-400">
                      <th className="py-2 px-4 font-medium">Ticker</th>
                      <th className="py-2 px-3 font-medium">Company</th>
                      <th className="py-2 px-3 font-medium text-right">Revenue</th>
                      <th className="py-2 px-3 font-medium text-right">Op. Margin</th>
                      <th className="py-2 px-4 font-medium text-right">YoY Growth</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-zinc-200/70 dark:divide-zinc-800/70 bg-white dark:bg-zinc-950/60">
                    {PEER_SNAPSHOT.map((p) => (
                      <tr key={p.ticker}>
                        <td className="py-2.5 px-4 font-mono font-medium text-zinc-900 dark:text-zinc-100">
                          {p.ticker}
                        </td>
                        <td className="py-2.5 px-3 text-zinc-600 dark:text-zinc-300">{p.name}</td>
                        <td className="py-2.5 px-3 text-right mono-num text-zinc-900 dark:text-zinc-100">
                          ₹{p.rev}
                        </td>
                        <td className="py-2.5 px-3 text-right mono-num text-zinc-700 dark:text-zinc-300">
                          {p.margin}
                        </td>
                        <td
                          className={`py-2.5 px-4 text-right mono-num font-medium ${
                            p.up
                              ? 'text-emerald-700 dark:text-emerald-400'
                              : 'text-rose-700 dark:text-rose-400'
                          }`}
                        >
                          <span className="inline-flex items-center justify-end gap-0.5">
                            {p.up ? (
                              <ArrowUpRight className="w-3 h-3" />
                            ) : (
                              <ArrowDownRight className="w-3 h-3" />
                            )}
                            {p.yoy}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>

          {/* Workflow 2: Filing RAG — Document chunk preview */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-7 order-2 lg:order-1">
              <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 bg-zinc-50/70 dark:bg-zinc-900/60 p-4 sm:p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-zinc-500 dark:text-zinc-400">
                  <span>chunk_id: infy_fy24_p271_c04</span>
                  <span>source: Infosys AR 2023–24 · p. 271</span>
                </div>
                <p className="text-xs sm:text-[13px] text-zinc-700 dark:text-zinc-300 leading-relaxed">
                  “Consolidated Statement of Profit and Loss: Revenue from operations for the year ended 31 March 2024 stood at{' '}
                  <mark className="px-1 py-0.5 rounded bg-indigo-500/15 text-indigo-900 dark:text-indigo-200 font-mono">
                    ₹1,53,670 crore
                  </mark>{' '}
                  and total income reached{' '}
                  <mark className="px-1 py-0.5 rounded bg-emerald-500/15 text-emerald-900 dark:text-emerald-200 font-mono">
                    ₹1,58,381 crore
                  </mark>
                  .”
                </p>
                <p className="text-[11px] text-zinc-500 dark:text-zinc-400">
                  When a filing lacks the requested figure (e.g., an unrelated company), the prompt returns{' '}
                  <span className="font-mono text-zinc-700 dark:text-zinc-300">
                    “Not available in the provided document.”
                  </span>
                </p>
              </div>
            </div>
            <div className="lg:col-span-5 order-1 lg:order-2 space-y-3">
              <h2 className="text-xl font-semibold tracking-tight text-zinc-950 dark:text-white">
                Page-cited PDF retrieval
              </h2>
              <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                Upload digital-text annual reports, 10-Ks, or earnings releases. Answers return matched passages with page references and reject empty scanned PDFs up front.
              </p>
              <Link
                to="/research"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600 dark:text-indigo-400 hover:underline pt-1"
              >
                <span>Open Research Workbench</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>

          {/* Workflow 3: Structured SQL — Query snippet + output preview */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-4 space-y-3">
              <h2 className="text-xl font-semibold tracking-tight text-zinc-950 dark:text-white">
                Read-only SQL over financials
              </h2>
              <p className="text-sm text-zinc-600 dark:text-zinc-400 leading-relaxed">
                Query multi-year revenue, net income, EPS, segment splits, and geography tables directly via SELECT-only guardrails.
              </p>
              <button
                onClick={onOpenCopilot}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-indigo-600 dark:text-indigo-400 hover:underline pt-1 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <TerminalSquare className="w-4 h-4" />
                <span>Run in Copilot</span>
              </button>
            </div>
            <div className="lg:col-span-8">
              <div className="rounded-xl border border-zinc-200 dark:border-zinc-800 overflow-hidden bg-zinc-950 text-zinc-200">
                <div className="px-4 py-2 border-b border-zinc-800 flex items-center justify-between text-[11px] font-mono text-zinc-400">
                  <span>finsight.db · company_financials</span>
                  <span>SELECT only</span>
                </div>
                <pre className="p-4 text-xs font-mono overflow-x-auto leading-relaxed text-zinc-200">
                  <code>{`SELECT company, year, revenue, operating_margin
FROM company_financials
WHERE year = 2024
ORDER BY revenue DESC;`}</code>
                </pre>
                <div className="border-t border-zinc-800 bg-zinc-900/70 px-4 py-2.5 font-mono text-[11px] text-zinc-400 flex flex-wrap gap-x-6 gap-y-1">
                  <span>TCS | 2024 | 240893 | 24.1%</span>
                  <span>Infosys | 2024 | 153670 | 20.1%</span>
                  <span>Wipro | 2024 | 89829 | 16.5%</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Market News Section */}
      <FinancialNewsSection onAnalyzeStory={onAnalyzeStory} />
    </div>
  );
}
