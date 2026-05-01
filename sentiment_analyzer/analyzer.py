"""
analyzer.py
-----------
Runs FinBERT (ProsusAI/finbert) sentiment inference on a list of articles.
Scores each article's headline + description and returns enriched dicts.

Usage:
    from sentiment_analyzer.analyzer import analyze_articles
    scored = analyze_articles(articles)
"""

from typing import Optional
import torch

# Lazy-loaded to avoid slow import at module level
_pipeline = None


def _get_pipeline(model_name: str = "ProsusAI/finbert", device: Optional[str] = None):
    """
    Load and cache the FinBERT pipeline.
    Downloads the model on first call (~500MB), cached locally after that.
    """
    global _pipeline
    if _pipeline is not None:
        return _pipeline

    try:
        from transformers import pipeline as hf_pipeline
    except ImportError:
        raise ImportError(
            "transformers is not installed. Run: pip install transformers torch"
        )

    # Auto-select device: CUDA > MPS (Apple Silicon) > CPU
    if device is None:
        if torch.cuda.is_available():
            device = 0  # first CUDA device
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = -1  # CPU

    print(f"[analyzer] Loading FinBERT model ({model_name})...")
    _pipeline = hf_pipeline(
        "text-classification",
        model=model_name,
        tokenizer=model_name,
        device=device,
        top_k=None,       # return all 3 class scores
        truncation=True,
        max_length=512,
    )
    print("[analyzer] Model loaded.")
    return _pipeline


def _build_input_text(article: dict, max_chars: int = 400) -> str:
    """
    Combine title and description into a single input string for FinBERT.
    Truncates to max_chars to stay within token limits.
    """
    title = article.get("title", "")
    desc = article.get("description", "")
    combined = f"{title}. {desc}".strip() if desc else title
    return combined[:max_chars]


def _parse_scores(raw_output: list[dict]) -> dict:
    """
    Convert FinBERT's list of {label, score} dicts into a clean scores dict
    and determine the dominant label.

    FinBERT labels: 'positive', 'negative', 'neutral'
    """
    scores = {item["label"].lower(): round(item["score"], 4) for item in raw_output}

    # Dominant label = highest confidence
    dominant = max(scores, key=scores.get)
    confidence = scores[dominant]

    return {
        "sentiment": dominant,             # 'positive' | 'negative' | 'neutral'
        "confidence": confidence,
        "scores": {
            "positive": scores.get("positive", 0.0),
            "negative": scores.get("negative", 0.0),
            "neutral":  scores.get("neutral",  0.0),
        },
    }


def analyze_articles(
    articles: list[dict],
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 16,
    device: Optional[str] = None,
) -> list[dict]:
    """
    Run FinBERT sentiment inference on a list of articles.

    Args:
        articles:   Output from fetcher.fetch_articles()
        model_name: HuggingFace model ID (default: ProsusAI/finbert)
        batch_size: Inference batch size (reduce if OOM)
        device:     'cpu', 'cuda', 'mps', or None for auto-detect

    Returns:
        Same list of article dicts, each enriched with:
            - sentiment:   'positive' | 'negative' | 'neutral'
            - confidence:  float (0–1), confidence in dominant label
            - scores:      dict with all three class probabilities
            - input_text:  the text that was fed to FinBERT
    """
    if not articles:
        return []

    pipe = _get_pipeline(model_name=model_name, device=device)

    # Build input texts
    texts = [_build_input_text(art) for art in articles]

    print(f"[analyzer] Scoring {len(texts)} articles...")
    raw_results = pipe(texts, batch_size=batch_size)

    enriched = []
    for article, text, raw in zip(articles, texts, raw_results):
        parsed = _parse_scores(raw)
        enriched.append(
            {
                **article,
                "input_text": text,
                **parsed,
            }
        )

    return enriched
