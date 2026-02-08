"""
Cache key computation and disk-based caching.

Cache keys form a Merkle chain: each step's key depends on its own config
AND the previous step's key. Changing any step invalidates all downstream.

    step1_key = hash(source_fingerprint)
    step2_key = hash(step1_key + op_name + op_version + params + seed)
    step3_key = hash(step2_key + op_name + op_version + params + seed)
"""

from __future__ import annotations
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def compute_cache_key(
    parent_key: str,
    op_name: str,
    op_version: str,
    params: Dict[str, Any],
    seed: Optional[int],
) -> str:
    """
    Compute a deterministic cache key for one pipeline step.

    The key is a SHA-256 hash of (parent_key, op_name, op_version, params, seed).
    Changing ANY of these invalidates this step and all downstream steps.
    """
    payload = json.dumps(
        {
            "parent": parent_key,
            "op": op_name,
            "version": op_version,
            "params": params,
            "seed": seed,
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def derive_seed(global_seed: int, step_name: str, step_index: int) -> int:
    """
    Derive a per-step seed from the global seed.

    Each step gets a unique but deterministic seed so that
    adding/removing other steps doesn't change this step's randomness.
    """
    payload = f"{global_seed}:{step_name}:{step_index}"
    hash_bytes = hashlib.sha256(payload.encode()).digest()
    return int.from_bytes(hash_bytes[:4], "big")


class DiskCache:
    """
    Disk-based cache using parquet files.

    Structure:
        cache_dir/
            {cache_key}/
                data.parquet      — cached dataset
                metadata.json     — step metadata
    """

    def __init__(self, cache_dir: str = ".cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _step_dir(self, cache_key: str) -> Path:
        return self.cache_dir / cache_key

    def exists(self, cache_key: str) -> bool:
        return (self._step_dir(cache_key) / "data.parquet").exists()

    def load(self, cache_key: str):
        from datasets import Dataset
        path = self._step_dir(cache_key) / "data.parquet"
        logger.info(f"Cache hit: loading {cache_key}")
        return Dataset.from_parquet(str(path))

    def save(self, cache_key: str, dataset, metadata: Optional[Dict] = None):
        step_dir = self._step_dir(cache_key)
        step_dir.mkdir(parents=True, exist_ok=True)

        dataset.to_parquet(str(step_dir / "data.parquet"))

        if metadata:
            with open(step_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2, default=str)

        logger.info(f"Cached {cache_key}")

    def clear(self, cache_key: Optional[str] = None):
        import shutil
        if cache_key:
            shutil.rmtree(self._step_dir(cache_key), ignore_errors=True)
        else:
            shutil.rmtree(self.cache_dir, ignore_errors=True)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
