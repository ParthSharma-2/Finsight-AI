import { useState, useEffect, useCallback } from 'react';
import {
  Globe2,
  TrendingUp,
  TrendingDown,
  Activity,
  Sparkles,
  RefreshCw,
  ExternalLink,
  ArrowUpRight,
  Layers,
  Clock,
  Cpu,
  Building2,
  Landmark,
  AlertCircle,
} from 'lucide-react';
import { getMarketNews } from '../lib/api';

const CATEGORIES = [
  { id: 'all', label: 'All Markets', icon: Layers },
  { id: 'tech', label: 'Tech & AI', icon: Cpu },
  { id: 'macro', label: 'Macro & Rates', icon: Landmark },
  { id: 'india', label: 'Indian NSE', icon: Building2 },
  { id: 'earnings', label: 'Earnings', icon: TrendingUp },
];

export default function FinancialNewsSection({ onAnalyzeStory }) {
  const [activeCategory, setActiveCategory] = useState('all');
  const [articles, setArticles] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [lastUpdated, setLastUpdated] = useState('');
  const [error, setError] = useState(null);

  const fetchNews = useCallback(async (category, force = false) => {
    try {
      if (force) setRefreshing(true);
      else setLoading(true);
      setError(null);

      const res = await getMarketNews(category, force);
      if (res && Array.isArray(res.articles)) {
        setArticles(res.articles);
        setLastUpdated(res.last_updated || '');
      }
    } catch {
      setError('Unable to reach the news endpoint right now. The backend may still be waking up.');
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    fetchNews(activeCategory, false);
  }, [activeCategory, fetchNews]);

  const handleRefresh = () => {
    fetchNews(activeCategory, true);
  };

  const isFallbackSample =
    articles.length > 0 && articles.every((a) => String(a.id || '').startsWith('fallback-'));

  const getSentimentBadge = (sentiment, label) => {
    switch (sentiment) {
      case 'bullish':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium bg-emerald-500/10 text-[var(--green)] border border-emerald-500/25">
            <TrendingUp className="w-3 h-3" />
            <span>{label || 'Bullish'}</span>
          </span>
        );
      case 'bearish':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium bg-rose-500/10 text-[var(--red)] border border-rose-500/25">
            <TrendingDown className="w-3 h-3" />
            <span>{label || 'Bearish'}</span>
          </span>
        );
      case 'volatile':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium bg-amber-500/10 text-[var(--amber)] border border-amber-500/25">
            <Activity className="w-3 h-3" />
            <span>{label || 'Volatility'}</span>
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[11px] font-medium bg-[var(--panel)] text-[var(--text-dim)] border border-[var(--border)]">
            <Globe2 className="w-3 h-3" />
            <span>{label || 'Neutral'}</span>
          </span>
        );
    }
  };

  const heroArticle = articles.length > 0 ? articles[0] : null;
  const secondaryArticles = articles.length > 1 ? articles.slice(1, 5) : [];

  return (
    <section className="border-t border-[var(--border)] bg-[var(--bg)]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-14">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
          <div>
            <h2 className="text-2xl font-semibold tracking-[-0.02em] text-[var(--text)]">
              Market news feed
            </h2>
            <p className="text-sm text-[var(--text-dim)] mt-1">
              Cached for 30 minutes per category with keyword sentiment tags and one-click Copilot prompts.
            </p>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {lastUpdated && (
              <span className="inline-flex items-center gap-1.5 text-xs text-[var(--text-muted)] mono-num">
                <Clock className="w-3.5 h-3.5" />
                <span>{isFallbackSample ? 'Sample fallback' : `Synced ${lastUpdated}`}</span>
              </span>
            )}
            <button
              onClick={handleRefresh}
              disabled={refreshing || loading}
              className="inline-flex items-center gap-1.5 h-9 px-3 rounded-md text-xs font-medium bg-[var(--surface)] border border-[var(--border)] hover:bg-[var(--panel)] text-[var(--text)] tactile-btn disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
              <span>{refreshing ? 'Updating…' : 'Refresh'}</span>
            </button>
          </div>
        </div>

        <div
          role="tablist"
          aria-label="News categories"
          className="flex items-center gap-1.5 overflow-x-auto pb-2 mb-6 no-scrollbar"
        >
          {CATEGORIES.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeCategory === tab.id;
            return (
              <button
                key={tab.id}
                role="tab"
                aria-selected={isActive}
                onClick={() => setActiveCategory(tab.id)}
                className={`inline-flex items-center gap-1.5 h-9 px-3.5 rounded-md text-xs font-medium whitespace-nowrap tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)] ${
                  isActive
                    ? 'bg-[var(--text)] text-[var(--bg)]'
                    : 'bg-[var(--surface)] text-[var(--text-dim)] hover:text-[var(--text)] border border-[var(--border)]'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {loading && !refreshing ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4" aria-busy="true" aria-label="Loading market news">
            <div className="lg:col-span-7 min-h-[340px] rounded-lg bg-[var(--panel)] border border-[var(--border)] animate-pulse" />
            <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
              {[1, 2, 3, 4].map((i) => (
                <div
                  key={i}
                  className="min-h-[162px] rounded-lg bg-[var(--panel)] border border-[var(--border)] animate-pulse"
                />
              ))}
            </div>
          </div>
        ) : error ? (
          <div className="p-8 text-center rounded-lg bg-[var(--surface)] border border-[var(--border)]">
            <AlertCircle className="w-6 h-6 mx-auto text-[var(--amber)] mb-2" />
            <p className="text-sm text-[var(--text-dim)]">{error}</p>
            <button
              onClick={() => fetchNews(activeCategory, true)}
              className="mt-4 h-9 px-4 rounded-md text-xs font-semibold bg-[var(--text)] text-[var(--bg)] hover:opacity-90 tactile-btn"
            >
              Retry
            </button>
          </div>
        ) : articles.length === 0 ? (
          <div className="p-8 text-center rounded-lg bg-[var(--surface)] border border-[var(--border)] text-sm text-[var(--text-muted)]">
            No articles returned for this category.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {heroArticle && (
              <article className="lg:col-span-7 min-h-[340px] flex flex-col justify-between p-6 rounded-lg bg-[var(--surface)] border border-[var(--border)] shadow-surface-sm">
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="font-semibold text-[var(--text)]">
                        {heroArticle.source}
                      </span>
                      <span aria-hidden="true" className="text-[var(--border)]">
                        ·
                      </span>
                      <span className="font-mono text-[var(--text-muted)]">
                        {heroArticle.published_at}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {getSentimentBadge(heroArticle.sentiment, heroArticle.sentiment_label)}
                      {heroArticle.tickers?.map((t) => (
                        <span
                          key={t}
                          className="px-1.5 py-0.5 rounded text-[11px] font-mono font-medium bg-[var(--panel)] text-[var(--text)] border border-[var(--border)]"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>

                  <h3 className="text-xl font-semibold text-[var(--text)] leading-snug mb-3">
                    <a
                      href={heroArticle.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-[var(--accent)] transition-colors inline-flex items-start gap-1.5"
                    >
                      <span>{heroArticle.title}</span>
                      <ExternalLink className="w-3.5 h-3.5 mt-1.5 shrink-0 opacity-50" />
                    </a>
                  </h3>

                  <p className="text-sm text-[var(--text-dim)] line-clamp-3 leading-relaxed mb-5">
                    {heroArticle.summary}
                  </p>

                  <div className="p-3.5 rounded-md bg-[var(--panel)]/65 border border-[var(--border)] mb-5">
                    <div className="text-[11px] font-semibold text-[var(--text)] mb-1">
                      Signal summary (heuristic tag)
                    </div>
                    <p className="text-xs text-[var(--text-dim)] leading-relaxed">
                      {heroArticle.ai_takeaway}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-[var(--border-subtle)]">
                  <a
                    href={heroArticle.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-xs font-medium text-[var(--text-dim)] hover:text-[var(--text)] inline-flex items-center gap-1 transition-colors"
                  >
                    <span>Open on {heroArticle.source}</span>
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </a>

                  <button
                    onClick={() => onAnalyzeStory?.(heroArticle)}
                    className="inline-flex items-center gap-1.5 h-9 px-3.5 rounded-md text-xs font-semibold bg-[var(--text)] text-[var(--bg)] hover:opacity-90 tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[var(--accent)]"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>Analyze in Copilot</span>
                  </button>
                </div>
              </article>
            )}

            <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
              {secondaryArticles.map((article) => (
                <article
                  key={article.id}
                  className="min-h-[162px] flex flex-col justify-between p-4 rounded-lg bg-[var(--surface)] border border-[var(--border)] shadow-surface-sm hover:border-[var(--accent)] transition-colors"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span className="text-[11px] font-medium text-[var(--text-muted)] truncate">
                        {article.source}
                      </span>
                      {getSentimentBadge(article.sentiment, article.sentiment_label?.split(' ')[0])}
                    </div>

                    <h4 className="text-sm font-medium text-[var(--text)] line-clamp-2 leading-snug mb-1.5">
                      <a
                        href={article.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="hover:text-[var(--accent)] transition-colors"
                      >
                        {article.title}
                      </a>
                    </h4>

                    <p className="text-xs text-[var(--text-dim)] line-clamp-2 leading-relaxed">
                      {article.summary}
                    </p>
                  </div>

                  <div className="flex items-center justify-between pt-3 mt-3 border-t border-[var(--border-subtle)] text-xs">
                    {article.primary_ticker ? (
                      <span className="font-mono font-medium text-[11px] text-[var(--text)] bg-[var(--panel)] px-1.5 py-0.5 rounded border border-[var(--border-subtle)]">
                        {article.primary_ticker}
                      </span>
                    ) : (
                      <span className="text-[11px] text-[var(--text-muted)]">Macro</span>
                    )}

                    <button
                      onClick={() => onAnalyzeStory?.(article)}
                      className="text-[var(--accent)] hover:underline font-medium inline-flex items-center gap-0.5"
                    >
                      <span>Analyze</span>
                      <ArrowUpRight className="w-3 h-3" />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
