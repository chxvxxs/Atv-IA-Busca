"""
Text processing module.
Loads scraped JSON files, cleans text, and splits it into semantically
coherent chunks using paragraph-aware, sentence-based grouping with overlap.

Key design decisions:
  - Paragraphs define natural topic boundaries and are respected.
  - Sentences (via nltk) are the atomic unit — never broken mid-sentence.
  - Chunks are built by accumulating sentences up to a character limit,
    preferring to break at paragraph boundaries.
  - Overlap is achieved by carrying the last N sentences into the next chunk.
  - The page title is prepended to every chunk so embeddings capture context.
"""

import hashlib
import logging
import re
import unicodedata
from pathlib import Path

import nltk
from nltk.tokenize import sent_tokenize

from src.utils.helpers import (
    PROCESSED_DIR,
    RAW_DIR,
    ensure_dir,
    load_json,
    save_json,
)

logger = logging.getLogger(__name__)

# ─── Ensure nltk punkt tokenizer is available ───
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

# ─── Defaults ───
DEFAULT_MAX_CHUNK_CHARS = 800   # Target max characters per chunk (~600–900)
DEFAULT_OVERLAP_SENTENCES = 2   # Sentences carried over between chunks
MIN_SENTENCE_LENGTH = 15        # Ignore fragments shorter than this
MIN_CHUNK_LENGTH = 100          # Discard chunks shorter than 100 chars


# ═══════════════════════════════════════════════════════════════════
#  1. Text Cleaning
# ═══════════════════════════════════════════════════════════════════

def clean_text(text: str) -> str:
    """
    Clean raw scraped text by normalising unicode, removing extra spaces,
    and standardising line breaks.

    Args:
        text: Raw text string.

    Returns:
        Cleaned text string with normalised whitespace.
    """
    # Normalise unicode (smart quotes, ligatures, etc.)
    text = unicodedata.normalize("NFKC", text)

    # Remove zero-width and non-breaking spaces
    text = text.replace("\u200b", "")
    text = text.replace("\xa0", " ")

    # Replace tabs with spaces
    text = text.replace("\t", " ")

    # Remove non-printable / control characters (keep newlines and spaces)
    text = re.sub(r"[^\S\n ]+", " ", text)

    # Collapse multiple spaces on the same line
    text = re.sub(r"[ ]+", " ", text)

    # Normalise line breaks: collapse 3+ newlines into 2 (paragraph boundary)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()


# ═══════════════════════════════════════════════════════════════════
#  2. Paragraph & Sentence Splitting
# ═══════════════════════════════════════════════════════════════════

def split_into_paragraphs(text: str) -> list[str]:
    """
    Split text into paragraphs using double newlines as boundaries.

    Args:
        text: Cleaned text string.

    Returns:
        List of non-empty paragraph strings.
    """
    raw_paragraphs = text.split("\n\n")
    paragraphs = []
    for para in raw_paragraphs:
        # Join any remaining single newlines within a paragraph
        para = para.replace("\n", " ").strip()
        if para:
            paragraphs.append(para)
    return paragraphs


def split_into_sentences(text: str) -> list[str]:
    """
    Split a text block into individual sentences using nltk's
    punkt tokenizer for accurate boundary detection.

    Filters out very short fragments (< MIN_SENTENCE_LENGTH chars)
    that are unlikely to be meaningful sentences.

    Args:
        text: A text block (typically one paragraph).

    Returns:
        List of sentence strings.
    """
    raw_sentences = sent_tokenize(text)

    sentences = []
    for sent in raw_sentences:
        sent = sent.strip()
        if len(sent) >= MIN_SENTENCE_LENGTH:
            sentences.append(sent)

    return sentences


# ═══════════════════════════════════════════════════════════════════
#  3. Paragraph-Aware, Sentence-Based Chunking
# ═══════════════════════════════════════════════════════════════════

def _current_chunk_length(sentences: list[str]) -> int:
    """Calculate the total character length of joined sentences."""
    if not sentences:
        return 0
    return sum(len(s) for s in sentences) + len(sentences) - 1


def chunk_paragraphs(
    paragraphs: list[str],
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[str]:
    """
    Group sentences into chunks, respecting paragraph boundaries.

    The algorithm:
      1. Iterate over paragraphs; within each, iterate over sentences.
      2. Accumulate sentences into the current chunk.
      3. When adding the next sentence would exceed max_chunk_chars,
         save the current chunk and start a new one with overlap
         (last N sentences from the previous chunk).
      4. When a new paragraph starts, prefer to begin a new chunk
         IF the current chunk already has meaningful content (>= 300 chars).
         This keeps paragraph topics together when possible.

    Args:
        paragraphs: List of paragraph strings.
        max_chunk_chars: Max characters per chunk (target ~800).
        overlap_sentences: Trailing sentences carried into the next chunk.

    Returns:
        List of chunk strings (600–900 chars, complete sentences only).
    """
    if not paragraphs:
        return []

    chunks: list[str] = []
    current_sentences: list[str] = []

    for para_idx, paragraph in enumerate(paragraphs):
        sentences = split_into_sentences(paragraph)
        if not sentences:
            continue

        # If we already have a substantial chunk and a new paragraph starts,
        # prefer to break here to respect the topic boundary
        if (
            current_sentences
            and para_idx > 0
            and _current_chunk_length(current_sentences) >= 300
        ):
            chunk_text = " ".join(current_sentences)
            if len(chunk_text) >= MIN_CHUNK_LENGTH:
                chunks.append(chunk_text)

            # Carry overlap sentences into the new chunk
            overlap = current_sentences[-overlap_sentences:]
            current_sentences = list(overlap)

        # Add sentences from this paragraph
        for sentence in sentences:
            projected_length = _current_chunk_length(current_sentences) + len(sentence) + 1

            # If adding this sentence exceeds the limit, save and start new chunk
            if current_sentences and projected_length > max_chunk_chars:
                chunk_text = " ".join(current_sentences)
                if len(chunk_text) >= MIN_CHUNK_LENGTH:
                    chunks.append(chunk_text)

                # Start new chunk with overlap
                overlap = current_sentences[-overlap_sentences:]
                current_sentences = list(overlap)

            current_sentences.append(sentence)

    # Save the final chunk
    if current_sentences:
        chunk_text = " ".join(current_sentences)
        if len(chunk_text) >= MIN_CHUNK_LENGTH:
            chunks.append(chunk_text)

    return chunks


# ═══════════════════════════════════════════════════════════════════
#  4. Title Prepending
# ═══════════════════════════════════════════════════════════════════

def prepend_title(chunk_text: str, title: str) -> str:
    """
    Prepend the page title to a chunk's text for contextual embeddings.

    This gives the embedding model context about what the chunk is about,
    which significantly improves retrieval quality for ambiguous text.

    Args:
        chunk_text: The raw chunk text.
        title: The source page title.

    Returns:
        Formatted string: "Title: {title}\n\n{chunk_text}"
    """
    if not title:
        return chunk_text
    return f"Title: {title}\n\n{chunk_text}"


# ═══════════════════════════════════════════════════════════════════
#  5. Chunk ID Generation
# ═══════════════════════════════════════════════════════════════════

def _generate_chunk_id(source: str, index: int, text: str) -> str:
    """
    Generate a unique ID for a chunk using source name, index,
    and a short content hash for deduplication.

    Args:
        source: Source file stem (e.g., page identifier).
        index: Chunk sequential index within the document.
        text: The chunk text content.

    Returns:
        Unique string ID like 'en_wikipedia_org_wiki_ML_0003_a1b2c3d4'.
    """
    text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()[:8]
    return f"{source}_{index:04d}_{text_hash}"


# ═══════════════════════════════════════════════════════════════════
#  6. Full Processing Pipeline
# ═══════════════════════════════════════════════════════════════════

def process_all(
    raw_dir: Path | None = None,
    output_dir: Path | None = None,
    max_chunk_chars: int = DEFAULT_MAX_CHUNK_CHARS,
    overlap_sentences: int = DEFAULT_OVERLAP_SENTENCES,
) -> list[dict]:
    """
    Load all JSON files from data/raw/, extract and clean text,
    split into paragraph-aware sentence-based chunks, prepend titles,
    and save to data/processed/chunks.json.

    Each chunk in the output contains:
        - id:          unique identifier (source + index + hash)
        - text:        the chunk content with title prefix
        - source_url:  original URL the text was scraped from
        - title:       page title from the original scraped data
        - chunk_index: position of this chunk within its source document

    Args:
        raw_dir: Directory containing raw .json files. Defaults to data/raw/.
        output_dir: Directory to save chunks.json. Defaults to data/processed/.
        max_chunk_chars: Max characters per chunk (default 800).
        overlap_sentences: Sentence overlap between chunks (default 2).

    Returns:
        List of summary dicts per source: source, source_url, num_chunks.
    """
    raw_dir = raw_dir or RAW_DIR
    output_dir = output_dir or PROCESSED_DIR
    ensure_dir(output_dir)

    results = []
    raw_files = sorted(raw_dir.glob("*.json"))

    if not raw_files:
        logger.warning("No raw JSON files found in %s", raw_dir)
        return results

    all_chunks: list[dict] = []

    for file_path in raw_files:
        logger.info("Processing: %s", file_path.name)

        page_data = load_json(file_path)
        full_text = page_data.get("full_text", "")
        source_url = page_data.get("url", "")
        title = page_data.get("title", "")
        source_name = file_path.stem

        # Clean → paragraphs → sentence-based chunks
        cleaned = clean_text(full_text)
        paragraphs = split_into_paragraphs(cleaned)
        chunks = chunk_paragraphs(paragraphs, max_chunk_chars, overlap_sentences)

        for idx, chunk in enumerate(chunks):
            # Prepend title for contextual embeddings
            chunk_with_title = prepend_title(chunk, title)

            all_chunks.append({
                "id": _generate_chunk_id(source_name, idx, chunk_with_title),
                "text": chunk_with_title,
                "source_url": source_url,
                "title": title,
                "chunk_index": idx,
            })

        results.append({
            "source": source_name,
            "source_url": source_url,
            "num_chunks": len(chunks),
            "num_paragraphs": len(paragraphs),
        })
        logger.info(
            "  → %d paragraphs → %d chunks from %s",
            len(paragraphs), len(chunks), source_name,
        )

    # Save all chunks to a single JSON file
    output_file = output_dir / "chunks.json"
    save_json(all_chunks, output_file)
    logger.info("Saved %d total chunks → %s", len(all_chunks), output_file)

    return results


# ═══════════════════════════════════════════════════════════════════
#  Test example
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s │ %(levelname)-8s │ %(message)s",
        datefmt="%H:%M:%S",
    )

    from src.utils.helpers import load_env
    load_env()

    print("\n📄 Processing raw files into paragraph-aware chunks...\n")

    results = process_all()

    print("\n" + "=" * 60)
    print("📊 Chunking Results")
    print("=" * 60)

    total_chunks = 0
    for r in results:
        print(f"  📁 {r['source']}")
        print(f"     URL:        {r['source_url']}")
        print(f"     Paragraphs: {r['num_paragraphs']}")
        print(f"     Chunks:     {r['num_chunks']}")
        total_chunks += r["num_chunks"]
        print()

    print(f"Total: {total_chunks} chunks saved to data/processed/chunks.json")

    # Show a sample chunk with size stats
    if total_chunks > 0:
        chunks = load_json(PROCESSED_DIR / "chunks.json")
        sizes = [len(c["text"]) for c in chunks]
        avg_size = sum(sizes) / len(sizes)
        min_size = min(sizes)
        max_size = max(sizes)

        print(f"\n📏 Chunk sizes: min={min_size}, avg={avg_size:.0f}, max={max_size}")

        sample = chunks[0]
        print("\n" + "=" * 60)
        print("🔍 Sample Chunk")
        print("=" * 60)
        print(f"  ID:          {sample['id']}")
        print(f"  Title:       {sample['title']}")
        print(f"  Source URL:  {sample['source_url']}")
        print(f"  Chunk Index: {sample['chunk_index']}")
        print(f"  Length:      {len(sample['text'])} chars")
        print(f"\n  Text:\n  {sample['text'][:400]}...")
