"""
Utility helpers for the semantic search application.
Provides configuration loading, file I/O, and directory management.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv


# ─── Project root (two levels up from this file) ───
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# ─── Data directories ───
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "index"


def load_env() -> None:
    """Load environment variables from the project .env file."""
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=env_path)


def get_env(key: str, default: str = "") -> str:
    """Get an environment variable with an optional default."""
    return os.getenv(key, default)


def get_env_int(key: str, default: int = 0) -> int:
    """Get an integer environment variable with an optional default."""
    value = os.getenv(key)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def get_env_list(key: str, separator: str = ",") -> list[str]:
    """Get an environment variable as a list, split by separator."""
    value = os.getenv(key, "")
    if not value:
        return []
    return [item.strip() for item in value.split(separator) if item.strip()]


def ensure_dir(path: Path) -> Path:
    """Create a directory (and parents) if it doesn't exist. Returns the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data: object, path: Path) -> None:
    """Save data as a JSON file."""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> object:
    """Load data from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_text(text: str, path: Path) -> None:
    """Save a string to a text file."""
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def load_text(path: Path) -> str:
    """Load text from a file."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
