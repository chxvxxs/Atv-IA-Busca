"""
Web scraper module.
Fetches web pages and extracts meaningful paragraph text using BeautifulSoup.
Saves results as JSON files in data/raw/.
"""

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from src.utils.helpers import RAW_DIR, ensure_dir, save_json

logger = logging.getLogger(__name__)

# Default request headers to mimic a real browser
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


def scrape_page(url: str, timeout: int = 15) -> dict:
    """
    Fetch a URL and extract meaningful text from <p> tags.

    Scripts and styles are removed before extraction to ensure
    only visible paragraph content is captured.

    Args:
        url: The web page URL to scrape.
        timeout: Request timeout in seconds.

    Returns:
        Dict with keys: url, title, paragraphs (list[str]),
        full_text (str), char_count (int), scraped_at (ISO timestamp).

    Raises:
        requests.RequestException: If the HTTP request fails.
    """
    logger.info("Scraping: %s", url)

    response = requests.get(url, headers=_HEADERS, timeout=timeout)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # ── Remove scripts and styles entirely ──
    for tag in soup.find_all(["script", "style"]):
        tag.decompose()

    # ── Extract page title ──
    title = soup.title.string.strip() if soup.title and soup.title.string else ""

    # ── Extract only <p> tag content ──
    paragraphs = []
    for p_tag in soup.find_all("p"):
        text = p_tag.get_text(separator=" ", strip=True)
        # Keep only paragraphs with meaningful content (> 20 chars)
        if len(text) > 20:
            # Collapse multiple spaces
            text = re.sub(r"\s+", " ", text)
            paragraphs.append(text)

    full_text = "\n\n".join(paragraphs)

    return {
        "url": url,
        "title": title,
        "paragraphs": paragraphs,
        "full_text": full_text,
        "char_count": len(full_text),
        "scraped_at": datetime.now(timezone.utc).isoformat(),
    }


def _url_to_filename(url: str) -> str:
    """Convert a URL to a safe filename (without extension)."""
    parsed = urlparse(url)
    name = parsed.netloc + parsed.path
    safe = re.sub(r"[^a-zA-Z0-9]", "_", name)
    safe = re.sub(r"_+", "_", safe).strip("_")
    return safe[:120]


def scrape_multiple(urls: list[str], output_dir: Path | None = None) -> list[dict]:
    """
    Scrape a list of URLs and save each result as a JSON file in data/raw/.

    Args:
        urls: List of URLs to scrape.
        output_dir: Directory where JSON files will be saved.
                    Defaults to data/raw/.

    Returns:
        List of summary dicts with keys: url, filename, paragraphs_count,
        char_count, success.
    """
    output_dir = output_dir or RAW_DIR
    ensure_dir(output_dir)

    results = []
    for url in urls:
        try:
            page_data = scrape_page(url)
            filename = _url_to_filename(url) + ".json"
            save_json(page_data, output_dir / filename)

            results.append({
                "url": url,
                "filename": filename,
                "paragraphs_count": len(page_data["paragraphs"]),
                "char_count": page_data["char_count"],
                "success": True,
            })
            logger.info(
                "Saved %d paragraphs (%d chars) → %s",
                len(page_data["paragraphs"]),
                page_data["char_count"],
                filename,
            )

        except Exception as exc:
            logger.error("Failed to scrape %s: %s", url, exc)
            results.append({
                "url": url,
                "filename": "",
                "paragraphs_count": 0,
                "char_count": 0,
                "success": False,
            })

    return results


# ─── Simple test example ───
if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-8s │ %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load .env so helpers can find PROJECT_ROOT
    from src.utils.helpers import load_env
    load_env()

    # Test URLs — feel free to change these
    test_urls = [
        "https://en.wikipedia.org/wiki/Machine_learning",
        "https://en.wikipedia.org/wiki/Natural_language_processing",
        "https://en.wikipedia.org/wiki/Deep_learning",
    ]

    print("\n🔍 Testing scraper with %d URLs...\n" % len(test_urls))

    results = scrape_multiple(test_urls)

    print("\n" + "=" * 60)
    print("📊 Scraping Results")
    print("=" * 60)
    for r in results:
        status = "✅" if r["success"] else "❌"
        print(f"  {status} {r['url']}")
        if r["success"]:
            print(f"     Paragraphs: {r['paragraphs_count']}")
            print(f"     Characters: {r['char_count']:,}")
            print(f"     Saved to:   data/raw/{r['filename']}")
        print()

    succeeded = sum(1 for r in results if r["success"])
    print(f"Done: {succeeded}/{len(results)} pages scraped successfully.")
