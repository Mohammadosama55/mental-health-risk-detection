"""Text preprocessing pipelines for fair comparison and ablation studies."""

import re
from typing import Literal

PreprocessingMode = Literal["raw", "minimal", "full"]

# Minimal stopword list that preserves negation words (critical for stress/sentiment!)
BASIC_STOPWORDS = {
    "the", "a", "an", "and", "or", "if", "is", "are", "was", "were", "be", "been",
    "being", "of", "at", "by", "for", "with", "about", "as", "into", "through",
    "during", "before", "after", "above", "below", "to", "from", "up", "down",
    "in", "out", "on", "off", "over", "under", "then", "once", "here", "there",
    "when", "where", "why", "how", "all", "any", "both", "each", "few", "more",
    "most", "other", "some", "such", "than", "too", "very", "s", "t", "can", "will",
    "just", "should", "now", "this", "that", "these", "those", "it", "its",
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
USER_PATTERN = re.compile(r"u/[A-Za-z0-9_-]+|@[A-Za-z0-9_-]+")
SUBREDDIT_PATTERN = re.compile(r"r/[A-Za-z0-9_-]+")
HTML_ENTITY_PATTERN = re.compile(r"&(?:amp|lt|gt|quot|#39|nbsp);")
NON_ALPHA_PATTERN = re.compile(r"[^a-z0-9\s']")
MULTI_SPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str, mode: PreprocessingMode = "minimal") -> str:
    """Apply deterministic text preprocessing.

    Modes:
      - 'raw': strip outer whitespace only (preserves casing, punctuation, URLs).
      - 'minimal': remove URLs, HTML entities, user/subreddit handles (reduces shortcut
        leakage), normalize whitespace, lowercase. Keeps punctuation cues & negations.
      - 'full': minimal + strip non-alphanumeric punctuation + remove non-negation stopwords.
    """
    if not isinstance(text, str):
        return ""
    if mode == "raw":
        return MULTI_SPACE_PATTERN.sub(" ", text).strip()

    s = HTML_ENTITY_PATTERN.sub(" ", text)
    s = URL_PATTERN.sub(" ", s)
    s = USER_PATTERN.sub(" ", s)
    s = SUBREDDIT_PATTERN.sub(" ", s)
    s = s.lower()

    if mode == "minimal":
        return MULTI_SPACE_PATTERN.sub(" ", s).strip()

    if mode == "full":
        s = NON_ALPHA_PATTERN.sub(" ", s)
        tokens = [tok for tok in s.split() if tok not in BASIC_STOPWORDS and len(tok) > 1]
        return " ".join(tokens)

    raise ValueError(f"Unknown preprocessing mode: {mode}")


def normalize_for_dedup(text: str) -> str:
    """Aggressive normalization used strictly for duplicate/overlap detection."""
    if not isinstance(text, str):
        return ""
    s = text.lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s
