"""Wikipedia article haystack source.

Fetches random Wikipedia articles to use as haystack content.
Articles are cached locally to avoid repeated API calls.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_CACHE_DIR = Path(os.path.expanduser("~/.haystackbench/wikipedia_cache"))


def fetch_wikipedia_text(
    topic: Optional[str] = None,
    language: str = "en",
    num_articles: int = 10,
    seed: Optional[int] = None,
) -> str:
    """Fetch Wikipedia articles and concatenate into a haystack.

    Args:
        topic: Optional search topic. If None, uses random articles.
        language: Wikipedia language code (en, de, fr, etc.).
        num_articles: Number of articles to fetch and concatenate.
        seed: Random seed for reproducible article selection.

    Returns:
        Concatenated article text.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    cache_key = hashlib.sha256(
        f"{topic}:{language}:{num_articles}:{seed}".encode()
    ).hexdigest()[:16]
    cache_file = _CACHE_DIR / f"wiki_{cache_key}.txt"

    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8")

    try:
        text = _fetch_from_api(topic, language, num_articles)
        cache_file.write_text(text, encoding="utf-8")
        return text
    except Exception as e:
        logger.warning("Wikipedia fetch failed (%s), using synthetic fallback", e)
        return _synthetic_fallback(num_articles)


def _fetch_from_api(
    topic: Optional[str],
    language: str,
    num_articles: int,
) -> str:
    """Fetch articles from the Wikipedia API."""
    import urllib.request
    import urllib.parse

    base_url = f"https://{language}.wikipedia.org/w/api.php"
    articles: list[str] = []

    for _ in range(num_articles):
        if topic:
            # Search for topic-related articles
            params = {
                "action": "query",
                "format": "json",
                "list": "search",
                "srsearch": topic,
                "srlimit": 1,
            }
        else:
            # Random article
            params = {
                "action": "query",
                "format": "json",
                "list": "random",
                "rnnamespace": 0,
                "rnlimit": 1,
            }

        url = base_url + "?" + urllib.parse.urlencode(params)
        try:
            with urllib.request.urlopen(url, timeout=10) as resp:
                data = json.loads(resp.read())

            if topic:
                results = data.get("query", {}).get("search", [])
                if not results:
                    continue
                page_title = results[0]["title"]
            else:
                pages = data.get("query", {}).get("random", [])
                if not pages:
                    continue
                page_title = pages[0]["title"]

            # Fetch article content
            content_params = {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "exintro": False,
                "explaintext": True,
                "titles": page_title,
            }
            content_url = base_url + "?" + urllib.parse.urlencode(content_params)
            with urllib.request.urlopen(content_url, timeout=10) as resp:
                content_data = json.loads(resp.read())

            pages_content = content_data.get("query", {}).get("pages", {})
            for page in pages_content.values():
                extract = page.get("extract", "")
                if extract and len(extract) > 200:
                    articles.append(f"== {page_title} ==\n\n{extract}")
                    break
        except Exception as e:
            logger.debug("Failed to fetch article: %s", e)
            continue

    return "\n\n---\n\n".join(articles) if articles else _synthetic_fallback(num_articles)


def _synthetic_fallback(num_articles: int) -> str:
    """Generate synthetic Wikipedia-style text as a fallback."""
    sections = []
    topics = [
        "Computational complexity theory deals with the classification of computational problems "
        "according to their inherent difficulty, and the relationships between these classifications.",
        "Information theory is the mathematical study of the quantification, storage, and communication "
        "of information. The field was fundamentally established by the works of Harry Nyquist and "
        "Ralph Hartley in the 1920s, and Claude Shannon in the 1940s.",
        "Graph theory is the study of graphs, which are mathematical structures used to model pairwise "
        "relations between objects. A graph in this context is made up of vertices which are connected "
        "by edges.",
        "Machine learning is a method of data analysis that automates analytical model building. It is "
        "a branch of artificial intelligence based on the idea that systems can learn from data, "
        "identify patterns and make decisions with minimal human intervention.",
        "Quantum mechanics is a fundamental theory in physics that provides a description of the physical "
        "properties of nature at the scale of atoms and subatomic particles.",
    ]
    for i in range(num_articles):
        topic = topics[i % len(topics)]
        sections.append(f"== Article {i+1} ==\n\n{topic}\n\n" + " ".join([topic] * 10))
    return "\n\n---\n\n".join(sections)
