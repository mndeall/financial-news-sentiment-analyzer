"""
fetcher.py
----------
Fetches recent news articles for a given stock ticker from Yahoo Finance RSS.
No API key required.

Usage:
    from sentiment_analyzer.fetcher import fetch_articles
    articles = fetch_articles("AAPL")
"""

import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Optional

import requests

# Yahoo Finance RSS feed URL template
YAHOO_RSS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline"


def _parse_pub_date(date_str: str) -> str:
    """Parse RSS pubDate (RFC 2822) to ISO 8601 string."""
    try:
        dt = parsedate_to_datetime(date_str)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:
        return date_str


def fetch_articles(
    ticker: str,
    api_key: Optional[str] = None,
    days_back: int = 7,
    max_articles: int = 20,
    language: str = "en",
) -> list[dict]:
    """
    Fetch recent news articles for a given stock ticker from Yahoo Finance RSS.

    Args:
        ticker:       Stock ticker symbol (e.g. "AAPL")
        api_key:      Ignored — kept for drop-in compatibility
        days_back:    How many days back to filter articles (default: 7)
        max_articles: Maximum number of articles to return (default: 20)
        language:     Ignored — Yahoo Finance RSS is English only

    Returns:
        List of article dicts with keys:
            - ticker, title, description, source, published_at, url
    """
    ticker = ticker.upper().strip()

    params = {"s": ticker, "region": "US", "lang": "en-US"}
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    response = requests.get(YAHOO_RSS_URL, params=params, headers=headers, timeout=10)

    if response.status_code != 200:
        raise RuntimeError(
            f"Yahoo Finance RSS request failed with status {response.status_code} "
            f"for ticker '{ticker}'."
        )

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError as e:
        raise RuntimeError(f"Failed to parse Yahoo Finance RSS feed: {e}")

    channel = root.find("channel")
    if channel is None:
        raise RuntimeError("Unexpected RSS structure: no <channel> element found.")

    items = channel.findall("item")

    if not items:
        print(f"[fetcher] No articles found for {ticker} on Yahoo Finance RSS.")
        return []

    cutoff = datetime.now(timezone.utc) - timedelta(days=days_back)

    articles = []
    for item in items:
        title = (item.findtext("title") or "").strip()
        description = (item.findtext("description") or "").strip()
        url = (item.findtext("link") or "").strip()
        pub_date_raw = (item.findtext("pubDate") or "").strip()
        pub_date = _parse_pub_date(pub_date_raw)

        if not title:
            continue

        # Apply date filter
        if pub_date:
            try:
                article_dt = datetime.strptime(pub_date, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=timezone.utc
                )
                if article_dt < cutoff:
                    continue
            except ValueError:
                pass

        articles.append({
            "ticker": ticker,
            "title": title,
            "description": description,
            "source": "Yahoo Finance",
            "published_at": pub_date,
            "url": url,
        })

        if len(articles) >= max_articles:
            break

    print(f"[fetcher] Found {len(articles)} articles for {ticker}.")
    return articles
