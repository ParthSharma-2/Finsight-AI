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

const PEER_SNAPSHOT = [
  { ticker: 'TCS.NS', name: 'TCS', rev: '240,893', margin: '24.1%', yoy: '+6.8%', up: true },
  { ticker: 'INFY.NS', name: 'Infosys', rev: '153,670', margin: '20.1%', yoy: '+4.7%', up: true },
  { ticker: 'WIPRO.NS', name: 'Wipro', rev: '89,829', margin: '16.5%', yoy: '−0.7%', up: false },
];

export default function Home({ onOpenCopilot, onOpenArchitecture, onAnalyzeStory }) {
  const { status } = useBackendStatus();
  const [activeChunkId, setActiveChunkId] = useState('p271');
  const activeChunk =
    CITATION_CHUNKS.find((c) => c.id === activeChunkId) || CITATION_CHUNKS[0];
  const isOnline = status === 'online';

  return (
    <div className="min-h-[calc(100vh-3.5rem)] bg-[var(--bg)]">
      {/* Hero */}
      <section className="max-w-7xl mx-auto px-4 sm:px-6 pt-12 pb-16 lg:pt-16 lg:pb-20">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-start">
          {/* Left narrative */}
          <div className="lg:col-span-5 pt-2 lg:pt-6 space-y-6">
            <h1 className="text-4xl sm:text-[46px] font-bold tracking-[-0.032em] text-[var(--text)] leading-[1.06]">
              Grounded equity &amp; filing workbench
            </h1>

            <p className="text-[15px] text-[var(--text-dim)] leading-relaxed max-w-md">
              Compare US and Indian NSE tickers, inspect page-cited 10-K and annual report chunks, and run read-only SQL over structured financial tables.
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                to="/markets"
                className="inline-flex items-center justify-center gap-2 h-11 px-5 rounded-md bg-[var(--text)] text-[var(--bg)] hover:opacity-90 text-sm font-semibold tactile-btn shadow-surface-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] focus-visible:ring-offset-2 focus-visible:ring-offset-[var(--bg)]"
              >
                <span>Open Markets</span>
                <ArrowRight className="w-4 h-4" />
              </Link>

              <Link
                to="/research"
                className="inline-flex items-center justify-center gap-1.5 h-11 px-4 rounded-md border border-[var(--border)] bg-[var(--surface)] text-[var(--text)] hover:bg-[var(--panel)] text-sm font-medium tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
              >
                <span>Open Research</span>
                <ChevronRight className="w-4 h-4 text-[var(--text-muted)]" />
              </Link>
            </div>

            <div className="pt-4 border-t border-[var(--border)] flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-[var(--text-muted)]">
              <span>
                {isOnline
                  ? 'Live backend connected'
                  : 'Free-tier API sleeps after 15m idle (~30–50s wake)'}
              </span>
              <button
                onClick={onOpenArchitecture}
                className="inline-flex items-center gap-1 font-medium text-[var(--accent)] hover:underline rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
              >
                <Layers className="w-3.5 h-3.5" />
                <span>Inspect architecture</span>
              </button>
            </div>
          </div>

          {/* Right: Interactive Citation Inspector */}
          <div className="lg:col-span-7">
            <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] shadow-surface-md overflow-hidden">
              <div className="px-4 sm:px-5 py-3 border-b border-[var(--border)] bg-[var(--panel)]/60 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <FileText className="w-4 h-4 text-[var(--text-muted)] shrink-0" />
                  <span className="font-mono text-xs font-medium text-[var(--text)] truncate">
                    INFY.NS · FY24 Annual Report
                  </span>
                </div>
                <span className="inline-flex items-center gap-1.5 text-[11px] font-medium px-2 py-0.5 rounded-full border border-[var(--border)] bg-[var(--surface)] text-[var(--text-dim)]">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      isOnline ? 'bg-emerald-500' : 'bg-amber-500'
                    }`}
                  />
                  <span>Sampled · Seeded Filing</span>
                </span>
              </div>

              <div className="px-4 sm:px-5 py-3 border-b border-[var(--border-subtle)] flex items-center justify-between gap-3">
                <p className="text-xs text-[var(--text-dim)]">
                  <span className="font-semibold text-[var(--text)] mr-1.5">Query:</span>
                  “Infosys FY24 revenue, operating margin, and consolidated P&amp;L citation.”
                </p>
                <button
                  onClick={onOpenCopilot}
                  className="shrink-0 inline-flex items-center gap-1 text-xs font-medium text-[var(--accent)] hover:underline whitespace-nowrap"
                >
                  <span>Run live</span>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </button>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <th className="py-2.5 px-4 sm:px-5 font-medium">Metric</th>
                      <th className="py-2.5 px-3 font-medium text-right">FY24 Value</th>
                      <th className="py-2.5 px-3 font-medium text-right">Change</th>
                      <th className="py-2.5 px-4 sm:px-5 font-medium text-right">Source</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-[var(--text)]">Revenue from operations</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--text)]">₹153,670 Cr</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--green)]">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowUpRight className="w-3 h-3" />+4.7%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p0')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p0'
                              ? 'border-[var(--accent)] bg-[var(--accent-tint)] text-[var(--accent)]'
                              : 'border-[var(--border)] text-[var(--text-dim)] hover:border-[var(--accent)]'
                          }`}
                        >
                          p. 0
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-[var(--text)]">Total income</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--text)]">₹158,381 Cr</td>
                      <td className="py-2.5 px-3 text-right mono-num text-[var(--text-muted)]">Incl. other</td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p271')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p271'
                              ? 'border-[var(--accent)] bg-[var(--accent-tint)] text-[var(--accent)]'
                              : 'border-[var(--border)] text-[var(--text-dim)] hover:border-[var(--accent)]'
                          }`}
                        >
                          p. 271
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-[var(--text)]">Operating margin</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--text)]">20.1%</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--red)]">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowDownRight className="w-3 h-3" />−0.9 pp
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p271')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p271'
                              ? 'border-[var(--accent)] bg-[var(--accent-tint)] text-[var(--accent)]'
                              : 'border-[var(--border)] text-[var(--text-dim)] hover:border-[var(--accent)]'
                          }`}
                        >
                          p. 271
                        </button>
                      </td>
                    </tr>
                    <tr>
                      <td className="py-2.5 px-4 sm:px-5 text-[var(--text)]">Largest segment (Fin. Svcs)</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--text)]">₹33,560 Cr</td>
                      <td className="py-2.5 px-3 text-right mono-num font-medium text-[var(--green)]">
                        <span className="inline-flex items-center justify-end gap-0.5">
                          <ArrowUpRight className="w-3 h-3" />+4.2%
                        </span>
                      </td>
                      <td className="py-2.5 px-4 sm:px-5 text-right">
                        <button
                          onClick={() => setActiveChunkId('p337')}
                          className={`font-mono text-[11px] px-1.5 py-0.5 rounded border tactile-btn ${
                            activeChunkId === 'p337'
                              ? 'border-[var(--accent)] bg-[var(--accent-tint)] text-[var(--accent)]'
                              : 'border-[var(--border)] text-[var(--text-dim)] hover:border-[var(--accent)]'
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
              <div className="border-t border-[var(--border)] bg-[var(--panel)]/55 p-4 sm:p-5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="font-mono font-semibold text-[var(--accent)]">
                      [{activeChunk.ref}]
                    </span>
                    <span className="font-medium text-[var(--text)] truncate">
                      {activeChunk.section}
                    </span>
                  </div>
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-[11px] text-[var(--text-muted)]">
                      cos sim {activeChunk.score}
                    </span>
                    <div className="flex items-center gap-1">
                      {CITATION_CHUNKS.map((c) => (
                        <button
                          key={c.id}
                          onClick={() => setActiveChunkId(c.id)}
                          className={`px-2 py-0.5 rounded text-[11px] font-mono tactile-btn ${
                            c.id === activeChunkId
                              ? 'bg-[var(--text)] text-[var(--bg)]'
                              : 'text-[var(--text-muted)] hover:text-[var(--text)]'
                          }`}
                        >
                          {c.ref}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
                <p className="text-xs font-mono text-[var(--text-dim)] leading-relaxed">
                  {activeChunk.excerpt}
                </p>
                <div className="text-[11px] text-[var(--text-muted)] flex flex-wrap items-center justify-between gap-2">
                  <span>Source: {activeChunk.source}</span>
                  <span>As-of: Audited FY2024 filing (static preview)</span>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Three Differentiated Workflows */}
      <section className="border-t border-[var(--border)] bg-[var(--surface)]/65">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 divide-y divide-[var(--border)]">
          {/* Workflow 1: Markets */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-4 space-y-3">
              <h2 className="text-xl font-semibold tracking-[-0.02em] text-[var(--text)]">
                US &amp; NSE equity comparison
              </h2>
              <p className="text-sm text-[var(--text-dim)] leading-relaxed">
                Fetch delayed quotes, historical OHLCV ranges, and side-by-side fundamentals from yfinance across US and Indian tickers.
              </p>
              <Link
                to="/markets"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--accent)] hover:underline pt-1"
              >
                <span>Open Markets</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
            <div className="lg:col-span-8">
              <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] overflow-hidden">
                <div className="px-4 py-2 border-b border-[var(--border)] bg-[var(--panel)]/55 flex items-center justify-between text-[11px] text-[var(--text-muted)]">
                  <span className="font-medium">Indian IT Peers — FY24 Audited Comparison</span>
                  <span className="font-mono">INR Crore · SQL Seed</span>
                </div>
                <table className="w-full text-left border-collapse text-xs">
                  <thead>
                    <tr className="border-b border-[var(--border-subtle)] text-[var(--text-muted)]">
                      <th className="py-2 px-4 font-medium">Ticker</th>
                      <th className="py-2 px-3 font-medium">Company</th>
                      <th className="py-2 px-3 font-medium text-right">Revenue</th>
                      <th className="py-2 px-3 font-medium text-right">Op. Margin</th>
                      <th className="py-2 px-4 font-medium text-right">YoY Growth</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border-subtle)]">
                    {PEER_SNAPSHOT.map((p) => (
                      <tr key={p.ticker}>
                        <td className="py-2.5 px-4 font-mono font-medium text-[var(--text)]">
                          {p.ticker}
                        </td>
                        <td className="py-2.5 px-3 text-[var(--text-dim)]">{p.name}</td>
                        <td className="py-2.5 px-3 text-right mono-num text-[var(--text)]">
                          ₹{p.rev}
                        </td>
                        <td className="py-2.5 px-3 text-right mono-num text-[var(--text-dim)]">
                          {p.margin}
                        </td>
                        <td
                          className={`py-2.5 px-4 text-right mono-num font-medium ${
                            p.up ? 'text-[var(--green)]' : 'text-[var(--red)]'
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

          {/* Workflow 2: Filing RAG */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-7 order-2 lg:order-1">
              <div className="rounded-lg border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[var(--text-muted)]">
                  <span>chunk_id: infy_fy24_p271_c04</span>
                  <span>source: Infosys AR 2023–24 · p. 271</span>
                </div>
                <p className="text-xs sm:text-[13px] text-[var(--text-dim)] leading-relaxed">
                  “Consolidated Statement of Profit and Loss: Revenue from operations for the year ended 31 March 2024 stood at{' '}
                  <mark className="px-1 py-0.5 rounded bg-[var(--accent-tint)] text-[var(--accent)] font-mono">
                    ₹1,53,670 crore
                  </mark>{' '}
                  and total income reached{' '}
                  <mark className="px-1 py-0.5 rounded bg-emerald-500/15 text-[var(--green)] font-mono">
                    ₹1,58,381 crore
                  </mark>
                  .”
                </p>
                <p className="text-[11px] text-[var(--text-muted)]">
                  When a filing lacks the requested figure (e.g., an unrelated company), the prompt returns{' '}
                  <span className="font-mono text-[var(--text)]">
                    “Not available in the provided document.”
                  </span>
                </p>
              </div>
            </div>
            <div className="lg:col-span-5 order-1 lg:order-2 space-y-3">
              <h2 className="text-xl font-semibold tracking-[-0.02em] text-[var(--text)]">
                Page-cited PDF retrieval
              </h2>
              <p className="text-sm text-[var(--text-dim)] leading-relaxed">
                Upload digital-text annual reports, 10-Ks, or earnings releases. Answers return matched passages with page references and reject empty scanned PDFs up front.
              </p>
              <Link
                to="/research"
                className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--accent)] hover:underline pt-1"
              >
                <span>Open Research Workbench</span>
                <ArrowRight className="w-4 h-4" />
              </Link>
            </div>
          </div>

          {/* Workflow 3: Structured SQL */}
          <div className="py-12 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-4 space-y-3">
              <h2 className="text-xl font-semibold tracking-[-0.02em] text-[var(--text)]">
                Read-only SQL over financials
              </h2>
              <p className="text-sm text-[var(--text-dim)] leading-relaxed">
                Query multi-year revenue, net income, EPS, segment splits, and geography tables directly via SELECT-only guardrails.
              </p>
              <button
                onClick={onOpenCopilot}
                className="inline-flex items-center gap-1.5 text-sm font-medium text-[var(--accent)] hover:underline pt-1 rounded focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
              >
                <TerminalSquare className="w-4 h-4" />
                <span>Run in Copilot</span>
              </button>
            </div>
            <div className="lg:col-span-8">
              <div className="rounded-lg border border-[var(--code-border)] overflow-hidden bg-[var(--code-bg)] text-zinc-200">
                <div className="px-4 py-2 border-b border-[var(--code-border)] flex items-center justify-between text-[11px] font-mono text-zinc-400">
                  <span>finsight.db · company_financials</span>
                  <span>SELECT only</span>
                </div>
                <pre className="p-4 text-xs font-mono overflow-x-auto leading-relaxed text-zinc-100">
                  <code>{`SELECT company, year, revenue, operating_margin
FROM company_financials
WHERE year = 2024
ORDER BY revenue DESC;`}</code>
                </pre>
                <div className="border-t border-[var(--code-border)] bg-[var(--code-panel)] px-4 py-2.5 font-mono text-[11px] text-zinc-400 flex flex-wrap gap-x-6 gap-y-1">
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
