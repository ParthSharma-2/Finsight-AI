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
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border border-emerald-500/25">
            <TrendingUp className="w-3 h-3" />
            <span>{label || 'Bullish'}</span>
          </span>
        );
      case 'bearish':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-rose-500/10 text-rose-700 dark:text-rose-300 border border-rose-500/25">
            <TrendingDown className="w-3 h-3" />
            <span>{label || 'Bearish'}</span>
          </span>
        );
      case 'volatile':
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-amber-500/10 text-amber-800 dark:text-amber-300 border border-amber-500/25">
            <Activity className="w-3 h-3" />
            <span>{label || 'Volatility'}</span>
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[11px] font-medium bg-zinc-500/10 text-zinc-700 dark:text-zinc-300 border border-zinc-500/25">
            <Globe2 className="w-3 h-3" />
            <span>{label || 'Neutral'}</span>
          </span>
        );
    }
  };

  const heroArticle = articles.length > 0 ? articles[0] : null;
  const secondaryArticles = articles.length > 1 ? articles.slice(1, 5) : [];

  return (
    <section className="border-t border-zinc-200 dark:border-zinc-800 bg-zinc-50 dark:bg-zinc-950">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 py-14">
        {/* Header bar (no eyebrow pill, clean hierarchy) */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
          <div>
            <h2 className="text-2xl font-semibold tracking-tight text-zinc-950 dark:text-white">
              Market news feed
            </h2>
            <p className="text-sm text-zinc-600 dark:text-zinc-400 mt-1">
              Cached for 30 minutes per category with keyword sentiment tags and one-click Copilot prompts.
            </p>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            {lastUpdated && (
              <span className="inline-flex items-center gap-1.5 text-xs text-zinc-500 dark:text-zinc-400 mono-num">
                <Clock className="w-3.5 h-3.5" />
                <span>{isFallbackSample ? 'Sample fallback' : `Synced ${lastUpdated}`}</span>
              </span>
            )}
            <button
              onClick={handleRefresh}
              disabled={refreshing || loading}
              className="inline-flex items-center gap-1.5 h-9 px-3 rounded-lg text-xs font-medium bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 hover:bg-zinc-100 dark:hover:bg-zinc-800 text-zinc-800 dark:text-zinc-200 tactile-btn disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
              <span>{refreshing ? 'Updating…' : 'Refresh'}</span>
            </button>
          </div>
        </div>

        {/* Category Tabs */}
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
                className={`inline-flex items-center gap-1.5 h-9 px-3.5 rounded-lg text-xs font-medium whitespace-nowrap tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                  isActive
                    ? 'bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950'
                    : 'bg-white dark:bg-zinc-900 text-zinc-600 dark:text-zinc-400 hover:text-zinc-950 dark:hover:text-zinc-100 border border-zinc-200 dark:border-zinc-800'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Loading Skeletons matched to exact final card heights (zero CLS) */}
        {loading && !refreshing ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4" aria-busy="true" aria-label="Loading market news">
            <div className="lg:col-span-7 min-h-[340px] rounded-xl bg-zinc-200/70 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 animate-pulse" />
            <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
              {[1, 2, 3, 4].map((i) => (
                <div
                  key={i}
                  className="min-h-[162px] rounded-xl bg-zinc-200/70 dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 animate-pulse"
                />
              ))}
            </div>
          </div>
        ) : error ? (
          <div className="p-8 text-center rounded-xl bg-white dark:bg-zinc-900/60 border border-zinc-200 dark:border-zinc-800">
            <AlertCircle className="w-6 h-6 mx-auto text-amber-600 dark:text-amber-400 mb-2" />
            <p className="text-sm text-zinc-600 dark:text-zinc-400">{error}</p>
            <button
              onClick={() => fetchNews(activeCategory, true)}
              className="mt-4 h-9 px-4 rounded-lg text-xs font-semibold bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950 hover:bg-zinc-800 dark:hover:bg-white tactile-btn"
            >
              Retry
            </button>
          </div>
        ) : articles.length === 0 ? (
          <div className="p-8 text-center rounded-xl bg-white dark:bg-zinc-900/60 border border-zinc-200 dark:border-zinc-800 text-sm text-zinc-500 dark:text-zinc-400">
            No articles returned for this category.
          </div>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            {/* Lead Story */}
            {heroArticle && (
              <article className="lg:col-span-7 min-h-[340px] flex flex-col justify-between p-6 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 shadow-surface-sm">
                <div>
                  <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                    <div className="flex items-center gap-2 text-xs">
                      <span className="font-semibold text-zinc-900 dark:text-zinc-100">
                        {heroArticle.source}
                      </span>
                      <span aria-hidden="true" className="text-zinc-300 dark:text-zinc-700">
                        ·
                      </span>
                      <span className="font-mono text-zinc-500 dark:text-zinc-400">
                        {heroArticle.published_at}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      {getSentimentBadge(heroArticle.sentiment, heroArticle.sentiment_label)}
                      {heroArticle.tickers?.map((t) => (
                        <span
                          key={t}
                          className="px-1.5 py-0.5 rounded text-[11px] font-mono font-medium bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700"
                        >
                          {t}
                        </span>
                      ))}
                    </div>
                  </div>

                  <h3 className="text-xl font-semibold text-zinc-950 dark:text-zinc-100 leading-snug mb-3">
                    <a
                      href={heroArticle.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="hover:text-indigo-600 dark:hover:text-indigo-400 transition-colors inline-flex items-start gap-1.5"
                    >
                      <span>{heroArticle.title}</span>
                      <ExternalLink className="w-3.5 h-3.5 mt-1.5 shrink-0 opacity-50" />
                    </a>
                  </h3>

                  <p className="text-sm text-zinc-600 dark:text-zinc-400 line-clamp-3 leading-relaxed mb-5">
                    {heroArticle.summary}
                  </p>

                  <div className="p-3.5 rounded-lg bg-zinc-50 dark:bg-zinc-950/70 border border-zinc-200 dark:border-zinc-800 mb-5">
                    <div className="text-[11px] font-semibold text-zinc-700 dark:text-zinc-300 mb-1">
                      Signal summary (heuristic tag)
                    </div>
                    <p className="text-xs text-zinc-600 dark:text-zinc-400 leading-relaxed">
                      {heroArticle.ai_takeaway}
                    </p>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-4 border-t border-zinc-200/80 dark:border-zinc-800/80">
                  <a
                    href={heroArticle.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-xs font-medium text-zinc-600 dark:text-zinc-400 hover:text-zinc-950 dark:hover:text-zinc-100 inline-flex items-center gap-1 transition-colors"
                  >
                    <span>Open on {heroArticle.source}</span>
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </a>

                  <button
                    onClick={() => onAnalyzeStory?.(heroArticle)}
                    className="inline-flex items-center gap-1.5 h-9 px-3.5 rounded-lg text-xs font-semibold bg-zinc-900 dark:bg-zinc-100 text-white dark:text-zinc-950 hover:bg-zinc-800 dark:hover:bg-white tactile-btn focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
                  >
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>Analyze in Copilot</span>
                  </button>
                </div>
              </article>
            )}

            {/* Secondary Stories */}
            <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
              {secondaryArticles.map((article) => (
                <article
                  key={article.id}
                  className="min-h-[162px] flex flex-col justify-between p-4 rounded-xl bg-white dark:bg-zinc-900 border border-zinc-200 dark:border-zinc-800 shadow-surface-sm hover:border-indigo-500/40 transition-colors"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-2">
                      <span className="text-[11px] font-medium text-zinc-500 dark:text-zinc-400 truncate">
                        {article.source}
                      </span>
                      {getSentimentBadge(article.sentiment, article.sentiment_label?.split(' ')[0])}
                    </div>

                    <h4 className="text-sm font-medium text-zinc-900 dark:text-zinc-100 line-clamp-2 leading-snug mb-1.5">
                      <a
                        href={article.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="hover:text-indigo-600 dark:hover:text-indigo-400 transition-colors"
                      >
                        {article.title}
                      </a>
                    </h4>

                    <p className="text-xs text-zinc-500 dark:text-zinc-400 line-clamp-2 leading-relaxed">
                      {article.summary}
                    </p>
                  </div>

                  <div className="flex items-center justify-between pt-3 mt-3 border-t border-zinc-200/70 dark:border-zinc-800/70 text-xs">
                    {article.primary_ticker ? (
                      <span className="font-mono font-medium text-[11px] text-zinc-700 dark:text-zinc-300 bg-zinc-100 dark:bg-zinc-800 px-1.5 py-0.5 rounded">
                        {article.primary_ticker}
                      </span>
                    ) : (
                      <span className="text-[11px] text-zinc-500 dark:text-zinc-400">Macro</span>
                    )}

                    <button
                      onClick={() => onAnalyzeStory?.(article)}
                      className="text-indigo-600 dark:text-indigo-400 hover:underline font-medium inline-flex items-center gap-0.5"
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
