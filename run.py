"""
run.py
------
CLI entry point for the Financial News Sentiment Analyzer.

Usage:
    python run.py --ticker AAPL
    python run.py --tickers AAPL MSFT NVDA
    python run.py --ticker TSLA --days 14 --max 30
    python run.py --ticker AAPL --json
"""

import argparse
import json
import sys

from sentiment_analyzer.fetcher import fetch_articles
from sentiment_analyzer.analyzer import analyze_articles
from sentiment_analyzer.aggregator import aggregate_sentiment


def print_report(report: dict) -> None:
    sep = "─" * 52
    print(f"\n{sep}")
    print(f"  📰  SENTIMENT REPORT  ·  {report['ticker']}")
    print(sep)
    print(f"  Signal         : {report['signal']}")
    print(f"  Weighted Score : {report['weighted_score']:+.4f}  (range: -1 to +1)")
    print(f"  Articles       : {report['article_count']}")

    b = report["breakdown"]
    print(f"  Breakdown      : ✅ {b['positive']} positive  "
          f"➡️  {b['neutral']} neutral  "
          f"❌ {b['negative']} negative")

    dr = report["date_range"]
    if dr["earliest"]:
        print(f"  Date Range     : {dr['earliest'][:10]}  →  {dr['latest'][:10]}")

    print(f"\n  Top Articles:")
    icons = {"positive": "✅", "neutral": "➡️", "negative": "❌"}
    for i, art in enumerate(report["top_articles"], 1):
        icon = icons.get(art["sentiment"], "·")
        print(f"  {i}. [{icon} {art['sentiment'].upper()} {art['confidence']:.0%}]  "
              f"{art['source']}  ·  {art['published_at'][:10]}")
        title = art['title']
        print(f"     {title[:80]}{'...' if len(title) > 80 else ''}")
        print(f"     {art['url']}")

    print(f"\n  Generated: {report['generated_at']}")
    print(sep)


def run_analysis(
    ticker: str,
    days_back: int = 7,
    max_articles: int = 20,
    json_output: bool = False,
) -> dict:
    """Full pipeline: fetch → analyze → aggregate → return report."""
    print(f"\n[run] Fetching news for {ticker} (last {days_back} days)...")
    articles = fetch_articles(ticker=ticker, days_back=days_back, max_articles=max_articles)

    if not articles:
        print(f"[run] No articles found for {ticker}.")
        return {}

    scored = analyze_articles(articles)
    report = aggregate_sentiment(scored)

    if json_output:
        print(json.dumps(report, indent=2))
    else:
        print_report(report)

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Financial News Sentiment Analyzer — powered by FinBERT + Yahoo Finance"
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ticker",  type=str,       help="Single ticker e.g. AAPL")
    group.add_argument("--tickers", nargs="+", type=str, help="Multiple tickers e.g. AAPL MSFT NVDA")

    parser.add_argument("--days", type=int, default=7,  help="Days back to fetch (default: 7)")
    parser.add_argument("--max",  type=int, default=20, help="Max articles per ticker (default: 20)")
    parser.add_argument("--json", action="store_true",  help="Output raw JSON")

    args    = parser.parse_args()
    tickers = [args.ticker] if args.ticker else args.tickers

    reports = []
    for ticker in tickers:
        report = run_analysis(
            ticker=ticker.upper(),
            days_back=args.days,
            max_articles=args.max,
            json_output=args.json,
        )
        if report:
            reports.append(report)

    # Multi-ticker summary
    if len(reports) > 1 and not args.json:
        print("\n" + "═" * 52)
        print("  MULTI-TICKER SUMMARY")
        print("═" * 52)
        for r in sorted(reports, key=lambda x: x["weighted_score"], reverse=True):
            print(f"  {r['ticker']:<8} {r['signal']:<18} score: {r['weighted_score']:+.4f}")
        print("═" * 52)


if __name__ == "__main__":
    main()
