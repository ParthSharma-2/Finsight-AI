import React, { useState, useEffect, useCallback } from 'react';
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
  BadgeAlert
} from 'lucide-react';
import { getMarketNews } from '../lib/api';

const CATEGORIES = [
  { id: 'all', label: 'All Markets', icon: Layers },
  { id: 'tech', label: 'Big Tech & AI', icon: Cpu },
  { id: 'macro', label: 'Macro & Fed', icon: Landmark },
  { id: 'india', label: 'Indian NSE', icon: Building2 },
  { id: 'earnings', label: 'Earnings & Guidance', icon: TrendingUp },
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
      if (res && res.articles) {
        setArticles(res.articles);
        setLastUpdated(res.last_updated || 'Just now');
      }
    } catch (err) {
      console.error('Failed to load market news:', err);
      setError('Unable to fetch live news at the moment. Please refresh.');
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

  const getSentimentPill = (sentiment, label) => {
    switch (sentiment) {
      case 'bullish':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-emerald-500/10 text-emerald-600 dark:text-emerald-400 border border-emerald-500/20">
            <TrendingUp className="w-3 h-3" />
            {label || 'Bullish'}
          </span>
        );
      case 'bearish':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-rose-500/10 text-rose-600 dark:text-rose-400 border border-rose-500/20">
            <TrendingDown className="w-3 h-3" />
            {label || 'Bearish'}
          </span>
        );
      case 'volatile':
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-amber-500/10 text-amber-600 dark:text-amber-400 border border-amber-500/20">
            <Activity className="w-3 h-3" />
            {label || 'Volatility'}
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-semibold bg-zinc-500/10 text-zinc-600 dark:text-zinc-400 border border-zinc-500/20">
            <Globe2 className="w-3 h-3" />
            {label || 'Neutral'}
          </span>
        );
    }
  };

  const heroArticle = articles.length > 0 ? articles[0] : null;
  const secondaryArticles = articles.length > 1 ? articles.slice(1, 5) : [];

  return (
    <section className="relative max-w-7xl mx-auto px-4 sm:px-6 py-12 border-t border-zinc-200/80 dark:border-zinc-800/80">
      {/* Background ambient gradient */}
      <div className="absolute top-1/2 left-1/4 -translate-y-1/2 w-[500px] h-[300px] bg-indigo-500/5 dark:bg-indigo-500/10 blur-[120px] rounded-full pointer-events-none -z-10" />

      {/* Header bar */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
        <div>
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-indigo-500/10 border border-indigo-500/20 text-indigo-600 dark:text-indigo-400 text-xs font-semibold uppercase tracking-wider mb-2">
            <Sparkles className="w-3.5 h-3.5" />
            Tavily Financial Radar
          </div>
          <h2 className="text-2xl sm:text-3xl font-bold tracking-tight text-zinc-900 dark:text-white">
            Market Intelligence & Real-time Flow
          </h2>
          <p className="text-sm text-zinc-500 dark:text-zinc-400 mt-1">
            Curated financial news enriched with algorithmic sentiment, ticker mapping, and 1-click Copilot analysis.
          </p>
        </div>

        {/* Refresh & status */}
        <div className="flex items-center gap-3 shrink-0">
          {lastUpdated && (
            <div className="flex items-center gap-1.5 text-xs text-zinc-400 dark:text-zinc-500 font-mono">
              <Clock className="w-3.5 h-3.5" />
              <span>Synced {lastUpdated}</span>
            </div>
          )}
          <button
            onClick={handleRefresh}
            disabled={refreshing || loading}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium bg-zinc-100 dark:bg-zinc-800 hover:bg-zinc-200 dark:hover:bg-zinc-700 text-zinc-700 dark:text-zinc-300 transition-colors disabled:opacity-50"
            title="Refresh latest news"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin' : ''}`} />
            <span>{refreshing ? 'Updating...' : 'Refresh'}</span>
          </button>
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="flex items-center gap-2 overflow-x-auto pb-2 mb-6 scrollbar-none">
        {CATEGORIES.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeCategory === tab.id;
          return (
            <button
              key={tab.id}
              onClick={() => setActiveCategory(tab.id)}
              className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all duration-200 ${
                isActive
                  ? 'bg-zinc-900 dark:bg-white text-white dark:text-zinc-950 shadow-sm shadow-indigo-500/10'
                  : 'bg-zinc-100 dark:bg-zinc-900/80 text-zinc-600 dark:text-zinc-400 hover:text-zinc-900 dark:hover:text-zinc-200 hover:bg-zinc-200/70 dark:hover:bg-zinc-800/80 border border-zinc-200/60 dark:border-zinc-800/60'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {/* Content State: Loading Skeleton */}
      {loading && !refreshing ? (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 animate-pulse">
          <div className="lg:col-span-7 bg-zinc-100 dark:bg-zinc-900/60 rounded-2xl h-80 border border-zinc-200 dark:border-zinc-800" />
          <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="bg-zinc-100 dark:bg-zinc-900/60 rounded-xl h-36 border border-zinc-200 dark:border-zinc-800" />
            ))}
          </div>
        </div>
      ) : error ? (
        <div className="p-8 text-center rounded-2xl bg-zinc-50 dark:bg-zinc-900/40 border border-dashed border-zinc-300 dark:border-zinc-800">
          <BadgeAlert className="w-8 h-8 mx-auto text-amber-500 mb-2" />
          <p className="text-sm text-zinc-600 dark:text-zinc-400">{error}</p>
          <button
            onClick={() => fetchNews(activeCategory, true)}
            className="mt-4 px-4 py-2 rounded-lg text-xs font-semibold bg-indigo-600 text-white hover:bg-indigo-500 transition-colors"
          >
            Retry Connection
          </button>
        </div>
      ) : articles.length === 0 ? (
        <div className="p-8 text-center rounded-2xl bg-zinc-50 dark:bg-zinc-900/40 border border-zinc-200 dark:border-zinc-800 text-sm text-zinc-500">
          No news articles found for this category.
        </div>
      ) : (
        /* Bento Grid: 1 Hero Story + 4 Secondary Cards */
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Main Hero News Card (Col span 7) */}
          {heroArticle && (
            <div className="lg:col-span-7 group relative flex flex-col justify-between p-6 sm:p-7 rounded-2xl bg-white dark:bg-zinc-900/90 border border-zinc-200/90 dark:border-zinc-800 shadow-sm hover:shadow-md hover:border-indigo-500/40 transition-all duration-300">
              <div>
                {/* Meta header */}
                <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-indigo-600 dark:text-indigo-400 uppercase tracking-wider">
                      {heroArticle.source}
                    </span>
                    <span className="w-1 h-1 rounded-full bg-zinc-300 dark:bg-zinc-700" />
                    <span className="text-xs text-zinc-400 font-mono">
                      {heroArticle.published_at}
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    {getSentimentPill(heroArticle.sentiment, heroArticle.sentiment_label)}
                    {heroArticle.tickers?.map((t) => (
                      <span
                        key={t}
                        className="px-2 py-0.5 rounded text-[11px] font-mono font-bold bg-zinc-100 dark:bg-zinc-800 text-zinc-800 dark:text-zinc-200 border border-zinc-200 dark:border-zinc-700"
                      >
                        {t}
                      </span>
                    ))}
                  </div>
                </div>

                {/* Headline */}
                <h3 className="text-xl sm:text-2xl font-bold text-zinc-900 dark:text-zinc-100 group-hover:text-indigo-600 dark:group-hover:text-indigo-400 transition-colors leading-snug mb-3">
                  <a href={heroArticle.url} target="_blank" rel="noopener noreferrer" className="inline-flex items-start gap-1">
                    <span>{heroArticle.title}</span>
                    <ExternalLink className="w-4 h-4 opacity-0 group-hover:opacity-70 transition-opacity shrink-0 mt-1" />
                  </a>
                </h3>

                {/* Summary */}
                <p className="text-sm text-zinc-600 dark:text-zinc-400 line-clamp-3 leading-relaxed mb-5">
                  {heroArticle.summary}
                </p>

                {/* AI Takeaway Box */}
                <div className="p-3.5 rounded-xl bg-indigo-50/70 dark:bg-indigo-950/30 border border-indigo-100 dark:border-indigo-900/50 mb-6">
                  <div className="flex items-center gap-1.5 text-xs font-bold text-indigo-700 dark:text-indigo-300 mb-1">
                    <Sparkles className="w-3.5 h-3.5" />
                    <span>FinSight AI Takeaway</span>
                  </div>
                  <p className="text-xs text-zinc-700 dark:text-zinc-300 leading-relaxed font-medium">
                    {heroArticle.ai_takeaway}
                  </p>
                </div>
              </div>

              {/* Action Bar */}
              <div className="flex items-center justify-between pt-4 border-t border-zinc-100 dark:border-zinc-800/80">
                <a
                  href={heroArticle.url}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-xs font-semibold text-zinc-500 hover:text-zinc-900 dark:hover:text-zinc-100 inline-flex items-center gap-1 transition-colors"
                >
                  <span>Read full story on {heroArticle.source}</span>
                  <ArrowUpRight className="w-3.5 h-3.5" />
                </a>

                <button
                  onClick={() => onAnalyzeStory && onAnalyzeStory(heroArticle)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-zinc-900 dark:bg-white text-white dark:text-zinc-950 hover:bg-indigo-600 dark:hover:bg-indigo-500 dark:hover:text-white transition-all shadow-sm"
                >
                  <Sparkles className="w-3.5 h-3.5" />
                  <span>Analyze in Copilot</span>
                </button>
              </div>
            </div>
          )}

          {/* Secondary Bento Grid (Col span 5 - 4 cards) */}
          <div className="lg:col-span-5 grid grid-cols-1 sm:grid-cols-2 gap-4">
            {secondaryArticles.map((article) => (
              <div
                key={article.id}
                className="group relative flex flex-col justify-between p-4 sm:p-5 rounded-xl bg-white dark:bg-zinc-900/90 border border-zinc-200/90 dark:border-zinc-800 shadow-sm hover:shadow-md hover:border-indigo-500/40 transition-all duration-200"
              >
                <div>
                  <div className="flex items-center justify-between gap-1 mb-2">
                    <span className="text-[11px] font-bold text-zinc-500 dark:text-zinc-400">
                      {article.source}
                    </span>
                    {getSentimentPill(article.sentiment, article.sentiment_label?.split(' ')[0])}
                  </div>

                  <h4 className="text-sm font-semibold text-zinc-900 dark:text-zinc-100 group-hover:text-indigo-600 dark:group-hover:text-indigo-400 transition-colors line-clamp-2 leading-snug mb-2">
                    <a href={article.url} target="_blank" rel="noopener noreferrer">
                      {article.title}
                    </a>
                  </h4>

                  <p className="text-xs text-zinc-500 dark:text-zinc-400 line-clamp-2 leading-relaxed mb-3">
                    {article.summary}
                  </p>
                </div>

                <div className="flex items-center justify-between pt-3 border-t border-zinc-100 dark:border-zinc-800/80 text-xs">
                  {article.primary_ticker ? (
                    <span className="font-mono font-bold text-[11px] text-zinc-700 dark:text-zinc-300 bg-zinc-100 dark:bg-zinc-800 px-1.5 py-0.5 rounded">
                      {article.primary_ticker}
                    </span>
                  ) : (
                    <span className="text-zinc-400 text-[11px]">Macro</span>
                  )}

                  <button
                    onClick={() => onAnalyzeStory && onAnalyzeStory(article)}
                    className="text-indigo-600 dark:text-indigo-400 hover:text-indigo-700 dark:hover:text-indigo-300 font-semibold inline-flex items-center gap-1 transition-colors"
                  >
                    <span>Analyze</span>
                    <ArrowUpRight className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
