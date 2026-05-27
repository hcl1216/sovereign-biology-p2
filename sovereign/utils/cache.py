"""
Disk-based caching for API responses.
Stores JSON-serialisable responses keyed by a deterministic hash.
"""

import json
import hashlib
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache"


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def cache_get(namespace: str, key: str):
    """Retrieve a cached value. Returns None if not found."""
    path = CACHE_DIR / namespace / f"{_hash_key(key)}.json"
    if path.exists():
        with open(path, "r") as f:
            return json.load(f)
    return None


def cache_set(namespace: str, key: str, value):
    """Store a value in the cache."""
    ns_dir = CACHE_DIR / namespace
    ns_dir.mkdir(parents=True, exist_ok=True)
    path = ns_dir / f"{_hash_key(key)}.json"
    with open(path, "w") as f:
        json.dump(value, f)


def cache_has(namespace: str, key: str) -> bool:
    """Check if a key exists in the cache."""
    path = CACHE_DIR / namespace / f"{_hash_key(key)}.json"
    return path.exists()
