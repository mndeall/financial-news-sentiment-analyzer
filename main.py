"""
main.py
-------
Interactive terminal UI for the Financial News Sentiment Analyzer.

Run:
    python main.py
"""

import sys
import os

# ── Colour helpers (works on Windows 10+ and all Unix terminals) ──────────────
def _supports_color():
    if sys.platform == "win32":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
            return True
        except Exception:
            return False
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()

USE_COLOR = _supports_color()

class C:
    RESET   = "\033[0m"   if USE_COLOR else ""
    BOLD    = "\033[1m"   if USE_COLOR else ""
    DIM     = "\033[2m"   if USE_COLOR else ""
    GREEN   = "\033[92m"  if USE_COLOR else ""
    RED     = "\033[91m"  if USE_COLOR else ""
    YELLOW  = "\033[93m"  if USE_COLOR else ""
    CYAN    = "\033[96m"  if USE_COLOR else ""
    WHITE   = "\033[97m"  if USE_COLOR else ""
    MAGENTA = "\033[95m"  if USE_COLOR else ""


# ── Layout constants ──────────────────────────────────────────────────────────
WIDTH = 60
SEP   = "─" * WIDTH
DSEP  = "═" * WIDTH


# ── Helpers ───────────────────────────────────────────────────────────────────
def clear():
    os.system("cls" if sys.platform == "win32" else "clear")


def center(text: str, width: int = WIDTH) -> str:
    """Center plain text (strips ANSI for length calc)."""
    import re
    plain = re.sub(r"\033\[[0-9;]*m", "", text)
    pad   = max(0, (width - len(plain)) // 2)
    return " " * pad + text


def bar(value: float, width: int = 30) -> str:
    """
    Render a sentiment bar from -1 (bearish) to +1 (bullish).
    Negative fills left of centre, positive fills right.
    """
    half      = width // 2
    filled    = int(abs(value) * half)
    filled    = min(filled, half)

    if value >= 0:
        left_bar  = " " * half
        right_bar = "█" * filled + "░" * (half - filled)
        color     = C.GREEN
    else:
        left_bar  = "░" * (half - filled) + "█" * filled
        right_bar = " " * half
        color     = C.RED

    return (
        f"{C.DIM}[{C.RESET}"
        f"{C.DIM}{left_bar}{C.RESET}"
        f"{C.DIM}|{C.RESET}"
        f"{color}{right_bar}{C.RESET}"
        f"{C.DIM}]{C.RESET}"
    )


def signal_color(signal: str) -> str:
    if "BULLISH" in signal:
        return f"{C.GREEN}{C.BOLD}{signal}{C.RESET}"
    elif "BEARISH" in signal:
        return f"{C.RED}{C.BOLD}{signal}{C.RESET}"
    else:
        return f"{C.YELLOW}{C.BOLD}{signal}{C.RESET}"


def sentiment_label(sentiment: str, confidence: float) -> str:
    icons = {"positive": "▲", "neutral": "●", "negative": "▼"}
    colors = {"positive": C.GREEN, "negative": C.RED, "neutral": C.YELLOW}
    icon  = icons.get(sentiment, "●")
    color = colors.get(sentiment, C.WHITE)
    return f"{color}{icon} {sentiment.upper()} {confidence:.0%}{C.RESET}"


# ── Screens ───────────────────────────────────────────────────────────────────
def print_banner():
    print(f"\n{C.CYAN}{DSEP}{C.RESET}")
    print(center(f"{C.BOLD}{C.WHITE}📈  FINANCIAL SENTIMENT ANALYZER{C.RESET}"))
    print(center(f"{C.DIM}powered by FinBERT + Yahoo Finance{C.RESET}"))
    print(f"{C.CYAN}{DSEP}{C.RESET}\n")


def print_report(report: dict):
    ticker = report["ticker"]
    score  = report["weighted_score"]
    signal = report["signal"]

    print(f"\n{C.CYAN}{DSEP}{C.RESET}")
    print(center(f"{C.BOLD}{C.WHITE}REPORT  ·  {ticker}{C.RESET}"))
    print(f"{C.CYAN}{SEP}{C.RESET}")

    # Signal + bar
    print(f"\n  Signal   :  {signal_color(signal)}")
    print(f"  Score    :  {bar(score)}  {C.BOLD}{score:+.4f}{C.RESET}")

    # Breakdown
    b = report["breakdown"]
    total = report["article_count"] or 1
    print(f"\n  Articles :  {report['article_count']} total  "
          f"({C.DIM}last {report['date_range']['earliest'][:10] if report['date_range']['earliest'] else '?'}"
          f" → {report['date_range']['latest'][:10] if report['date_range']['latest'] else '?'}{C.RESET})")
    print(f"             {C.GREEN}▲ {b['positive']} positive{C.RESET}  "
          f"{C.YELLOW}● {b['neutral']} neutral{C.RESET}  "
          f"{C.RED}▼ {b['negative']} negative{C.RESET}")

    # Top articles
    print(f"\n  {C.BOLD}Top Articles:{C.RESET}")
    print(f"  {C.DIM}{SEP[2:]}{C.RESET}")
    for i, art in enumerate(report["top_articles"], 1):
        label = sentiment_label(art["sentiment"], art["confidence"])
        title = art["title"]
        if len(title) > 55:
            title = title[:52] + "..."
        date  = art["published_at"][:10] if art["published_at"] else "?"
        print(f"  {C.DIM}{i}.{C.RESET} {label}")
        print(f"     {C.WHITE}{title}{C.RESET}")
        print(f"     {C.DIM}{date}  ·  {art['source']}{C.RESET}")
        if i < len(report["top_articles"]):
            print()

    print(f"\n{C.CYAN}{DSEP}{C.RESET}\n")


def print_error(msg: str):
    print(f"\n  {C.RED}✖  {msg}{C.RESET}\n")


def print_info(msg: str):
    print(f"  {C.DIM}{msg}{C.RESET}")


# ── Main loop ─────────────────────────────────────────────────────────────────
def main():
    # Import here so errors surface clearly
    try:
        from sentiment_analyzer.fetcher import fetch_articles
        from sentiment_analyzer.analyzer import analyze_articles
        from sentiment_analyzer.aggregator import aggregate_sentiment
    except ImportError as e:
        print(f"\n[ERROR] Could not import sentiment_analyzer: {e}")
        print("Make sure the sentiment_analyzer/ folder is next to main.py.\n")
        sys.exit(1)

    clear()
    print_banner()

    print(f"  {C.DIM}Type a stock ticker to analyze (e.g. AAPL, TSLA, NVDA){C.RESET}")
    print(f"  {C.DIM}Type 'quit' or press Ctrl+C to exit{C.RESET}\n")

    while True:
        try:
            raw = input(f"  {C.CYAN}>{C.RESET} ").strip()
        except (KeyboardInterrupt, EOFError):
            print(f"\n\n  {C.DIM}Goodbye.{C.RESET}\n")
            break

        if not raw:
            continue

        if raw.lower() in ("quit", "exit", "q"):
            print(f"\n  {C.DIM}Goodbye.{C.RESET}\n")
            break

        ticker = raw.upper()

        # Validate — tickers are 1–5 letters
        if not ticker.isalpha() or len(ticker) > 5:
            print_error(f"'{ticker}' doesn't look like a valid ticker. Try AAPL, MSFT, NVDA...")
            continue

        print()
        print_info(f"Fetching news for {ticker}...")

        try:
            articles = fetch_articles(ticker=ticker, days_back=7, max_articles=20)
        except RuntimeError as e:
            print_error(str(e))
            continue

        if not articles:
            print_error(f"No recent articles found for {ticker}. Try a different ticker.")
            continue

        print_info(f"Running FinBERT on {len(articles)} articles...")

        try:
            scored = analyze_articles(articles)
        except Exception as e:
            print_error(f"Analysis failed: {e}")
            continue

        report = aggregate_sentiment(scored)
        print_report(report)

        print(f"  {C.DIM}Enter another ticker, or 'quit' to exit.{C.RESET}\n")


if __name__ == "__main__":
    main()
