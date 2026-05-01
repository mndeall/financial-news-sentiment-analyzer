"""
aggregator.py
-------------
Aggregates per-article FinBERT scores into a ticker-level sentiment signal
and a final buy/hold/avoid recommendation.

Usage:
    from sentiment_analyzer.aggregator import aggregate_sentiment
    result = aggregate_sentiment(scored_articles)
"""

from collections import Counter
from datetime import datetime


# Sentiment → numeric mapping for weighted average
SENTIMENT_SCORE_MAP = {
    "positive": 1.0,
    "neutral": 0.0,
    "negative": -1.0,
}

# Thresholds for the final signal
BULLISH_THRESHOLD = 0.2   # weighted avg > 0.2  → Bullish
BEARISH_THRESHOLD = -0.2  # weighted avg < -0.2 → Bearish


def _weighted_average_score(articles: list[dict]) -> float:
    """
    Compute confidence-weighted sentiment score across all articles.

    Each article contributes: sentiment_value × confidence
    Final score is normalised by total confidence weight.

    Returns a float in [-1, 1].
    """
    total_weight = 0.0
    weighted_sum = 0.0

    for art in articles:
        sentiment_val = SENTIMENT_SCORE_MAP.get(art["sentiment"], 0.0)
        confidence = art.get("confidence", 1.0)
        weighted_sum += sentiment_val * confidence
        total_weight += confidence

    if total_weight == 0:
        return 0.0

    return round(weighted_sum / total_weight, 4)


def _signal_from_score(score: float) -> str:
    """Map a weighted average score to a human-readable signal."""
    if score > BULLISH_THRESHOLD:
        return "BULLISH 📈"
    elif score < BEARISH_THRESHOLD:
        return "BEARISH 📉"
    else:
        return "NEUTRAL ➡️"


def _sentiment_breakdown(articles: list[dict]) -> dict:
    """Count articles per sentiment label."""
    counts = Counter(art["sentiment"] for art in articles)
    return {
        "positive": counts.get("positive", 0),
        "neutral":  counts.get("neutral",  0),
        "negative": counts.get("negative", 0),
    }


def _top_articles(articles: list[dict], n: int = 3) -> list[dict]:
    """Return the n most confident articles (highest confidence score)."""
    sorted_arts = sorted(articles, key=lambda a: a.get("confidence", 0), reverse=True)
    return [
        {
            "title": a["title"],
            "source": a["source"],
            "published_at": a["published_at"],
            "sentiment": a["sentiment"],
            "confidence": a["confidence"],
            "url": a["url"],
        }
        for a in sorted_arts[:n]
    ]


def aggregate_sentiment(scored_articles: list[dict]) -> dict:
    """
    Aggregate per-article FinBERT scores into a ticker-level report.

    Args:
        scored_articles: Output from analyzer.analyze_articles()

    Returns:
        A report dict with:
            - ticker:           Stock ticker symbol
            - article_count:    Number of articles analyzed
            - date_range:       Earliest and latest article dates
            - weighted_score:   Float in [-1, 1]
            - signal:           'BULLISH' | 'NEUTRAL' | 'BEARISH'
            - breakdown:        Count per sentiment label
            - top_articles:     3 highest-confidence articles
            - generated_at:     ISO timestamp of this report
    """
    if not scored_articles:
        return {
            "ticker": "UNKNOWN",
            "article_count": 0,
            "signal": "NEUTRAL ➡️",
            "weighted_score": 0.0,
            "breakdown": {"positive": 0, "neutral": 0, "negative": 0},
            "top_articles": [],
            "date_range": {"earliest": None, "latest": None},
            "generated_at": datetime.utcnow().isoformat(),
        }

    ticker = scored_articles[0].get("ticker", "UNKNOWN")

    # Date range
    dates = [a["published_at"] for a in scored_articles if a.get("published_at")]
    dates_sorted = sorted(dates)

    weighted_score = _weighted_average_score(scored_articles)
    signal = _signal_from_score(weighted_score)

    return {
        "ticker": ticker,
        "article_count": len(scored_articles),
        "weighted_score": weighted_score,
        "signal": signal,
        "breakdown": _sentiment_breakdown(scored_articles),
        "top_articles": _top_articles(scored_articles, n=3),
        "date_range": {
            "earliest": dates_sorted[0] if dates_sorted else None,
            "latest": dates_sorted[-1] if dates_sorted else None,
        },
        "generated_at": datetime.utcnow().isoformat(),
    }
