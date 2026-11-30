import os
import time
import logging
from typing import List, Dict, Any
import httpx

logger = logging.getLogger(__name__)

CATEGORY_QUERIES = {
    "all": "top stock market news Wall Street S&P 500 Nifty corporate financial headlines",
    "tech": "Big Tech AI stocks Nvidia Apple Microsoft Google earnings revenue guidance",
    "macro": "Federal Reserve interest rate inflation treasury yields central bank economy",
    "india": "Indian stock market Nifty Sensex NSE BSE corporate earnings RBI",
    "earnings": "quarterly earnings results revenue profit beat miss financial guidance"
}

_news_cache: Dict[str, Dict[str, Any]] = {}
CACHE_TTL = 1800  # 30 mins


def _infer_sentiment_and_ticker(title: str, content: str) -> Dict[str, Any]:
    text = f"{title} {content}".lower()

    bullish_keywords = ["surges", "rallies", "jumps", "gains", "beats", "record high", "soars", "upbeat", "profit rises", "growth", "bullish", "upgrade", "outperforms", "record"]
    bearish_keywords = ["falls", "drops", "plunges", "slumps", "misses", "inflation rises", "recession", "downbeat", "losses", "bearish", "downgrade", "warning", "decline", "tumble", "crashes"]
    volatility_keywords = ["fed rate", "inflation data", "cpi", "volatility", "tariff", "election", "geopolitical", "yields spike", "uncertainty", "rate cut"]

    bull_hits = sum(1 for w in bullish_keywords if w in text)
    bear_hits = sum(1 for w in bearish_keywords if w in text)
    vol_hits = sum(1 for w in volatility_keywords if w in text)

    if bull_hits > bear_hits and bull_hits > 0:
        sentiment = "bullish"
        sentiment_label = "Bullish Outlook"
    elif bear_hits > bull_hits and bear_hits > 0:
        sentiment = "bearish"
        sentiment_label = "Bearish Pressure"
    elif vol_hits > 0:
        sentiment = "volatile"
        sentiment_label = "High Volatility"
    else:
        sentiment = "neutral"
        sentiment_label = "Market Neutral"

    known_entities = {
        "Nvidia": "$NVDA",
        "NVDA": "$NVDA",
        "Apple": "$AAPL",
        "AAPL": "$AAPL",
        "Microsoft": "$MSFT",
        "MSFT": "$MSFT",
        "Tesla": "$TSLA",
        "TSLA": "$TSLA",
        "Google": "$GOOGL",
        "Alphabet": "$GOOGL",
        "Amazon": "$AMZN",
        "Infosys": "$INFY.NS",
        "TCS": "$TCS.NS",
        "Reliance": "$RELIANCE.NS",
        "HDFC": "$HDFCBANK.NS",
        "Nifty": "^NSEI",
        "Sensex": "^BSESN",
        "Fed": "MACRO",
        "RBI": "MACRO",
        "S&P 500": "$SPY"
    }

    tickers = []
    for name, tag in known_entities.items():
        if name.lower() in text and tag not in tickers:
            tickers.append(tag)
            if len(tickers) >= 2:
                break

    primary_ticker = tickers[0] if tickers else None

    if sentiment == "bullish":
        ai_takeaway = "Positive momentum signal driven by strong operational performance and institutional inflows."
    elif sentiment == "bearish":
        ai_takeaway = "Downside pressure alert; monitor key support levels and forward guidance closely."
    elif sentiment == "volatile":
        ai_takeaway = "Macro sensitivity alert; expectations around central bank commentary and yield trajectories are driving volatility."
    else:
        ai_takeaway = "Consolidation phase; watching liquidity trends and upcoming economic releases."

    return {
        "sentiment": sentiment,
        "sentiment_label": sentiment_label,
        "tickers": tickers,
        "primary_ticker": primary_ticker,
        "ai_takeaway": ai_takeaway
    }


def fetch_tavily_news(category: str = "all", max_results: int = 8) -> List[Dict[str, Any]]:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return []

    query = CATEGORY_QUERIES.get(category, CATEGORY_QUERIES["all"])

    try:
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": api_key,
            "query": query,
            "search_depth": "basic",
            "max_results": max_results
        }
        with httpx.Client(timeout=8.0) as client:
            resp = client.post(url, json=payload)
            if resp.status_code != 200:
                logger.warning(f"Tavily status {resp.status_code}: {resp.text}")
                return []

            data = resp.json()
            results = data.get("results", [])
            articles = []

            for idx, r in enumerate(results):
                title = r.get("title", "")
                content = r.get("content", "")
                link = r.get("url", "")
                source = "Market Wire"
                try:
                    from urllib.parse import urlparse
                    domain = urlparse(link).netloc.replace("www.", "")
                    source = domain.split(".")[0].capitalize()
                except Exception:
                    pass

                heuristics = _infer_sentiment_and_ticker(title, content)

                articles.append({
                    "id": f"tavily-{category}-{idx}",
                    "title": title,
                    "summary": content[:220] + ("..." if len(content) > 220 else ""),
                    "url": link,
                    "source": source,
                    "published_at": "Today",
                    "category": category,
                    **heuristics
                })

            return articles
    except Exception as e:
        logger.error(f"Error calling Tavily: {e}")
        return []


def get_static_curated_fallback(category: str) -> List[Dict[str, Any]]:
    """Instant fallback if Tavily is unreachable or key is missing."""
    fallbacks = {
        "all": [
            {
                "id": "fallback-1",
                "title": "Global Equities Advance as Central Banks Signal Balanced Policy Stance",
                "summary": "Major equity indices held gains as treasury yields stabilized, supporting risk appetite across tech and financial sectors.",
                "url": "https://bloomberg.com",
                "source": "Bloomberg",
                "published_at": "Live",
                "category": "all",
                "sentiment": "bullish",
                "sentiment_label": "Bullish Outlook",
                "tickers": ["$SPY"],
                "primary_ticker": "$SPY",
                "ai_takeaway": "Constructive macro backdrop with rate volatility subsiding across major global benchmarks."
            },
            {
                "id": "fallback-2",
                "title": "Institutional Flow Divergence: Tech Rallies while Defensive Sectors Lag",
                "summary": "Hedge fund positioning shows elevated demand for semiconductor and enterprise cloud software infrastructure providers.",
                "url": "https://reuters.com",
                "source": "Reuters",
                "published_at": "Today",
                "category": "all",
                "sentiment": "bullish",
                "sentiment_label": "Bullish Outlook",
                "tickers": ["$NVDA", "$MSFT"],
                "primary_ticker": "$NVDA",
                "ai_takeaway": "Strong institutional rotation toward AI compute infrastructure leaders."
            }
        ],
        "tech": [
            {
                "id": "fallback-tech-1",
                "title": "AI Infrastructure Capex Reaches Record Highs Across Hyperscalers",
                "summary": "Capital expenditures on next-generation accelerator hardware and datacenter expansion remain resilient into the fiscal year.",
                "url": "https://reuters.com",
                "source": "Reuters",
                "published_at": "Live",
                "category": "tech",
                "sentiment": "bullish",
                "sentiment_label": "Bullish Outlook",
                "tickers": ["$NVDA", "$GOOGL"],
                "primary_ticker": "$NVDA",
                "ai_takeaway": "Sustained hardware demand underpins multi-year growth forecasts."
            }
        ],
        "india": [
            {
                "id": "fallback-india-1",
                "title": "Nifty Consolidates Near All-Time Highs on Domestic Institutional Buying",
                "summary": "Robust SIP inflows and capital goods demand offset foreign portfolio adjustments, keeping broader indices firmly supported.",
                "url": "https://economictimes.indiatimes.com",
                "source": "Economic Times",
                "published_at": "Today",
                "category": "india",
                "sentiment": "bullish",
                "sentiment_label": "Bullish Outlook",
                "tickers": ["^NSEI", "$INFY.NS"],
                "primary_ticker": "^NSEI",
                "ai_takeaway": "Domestic liquidity provides steady support against foreign equity outflows."
            }
        ]
    }
    return fallbacks.get(category, fallbacks["all"])


def get_financial_news(category: str = "all", force_refresh: bool = False) -> Dict[str, Any]:
    cat = category.lower() if category else "all"
    now = time.time()

    if not force_refresh and cat in _news_cache:
        cached = _news_cache[cat]
        if now - cached["timestamp"] < CACHE_TTL:
            return {
                "category": cat,
                "cached": True,
                "articles": cached["articles"],
                "last_updated": cached["last_updated"]
            }

    articles = fetch_tavily_news(cat, max_results=8)
    if not articles:
        articles = get_static_curated_fallback(cat)

    last_updated_str = time.strftime("%H:%M UTC", time.gmtime(now))

    _news_cache[cat] = {
        "articles": articles,
        "timestamp": now,
        "last_updated": last_updated_str
    }

    return {
        "category": cat,
        "cached": False,
        "articles": articles,
        "last_updated": last_updated_str
    }
